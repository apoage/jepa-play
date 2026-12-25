"""Formulate retrieval operations from two untyped names (Rung 5).

Replaces supplied source and target role integers in harvest with a query name
and one unrelated example of the requested answer kind. Generates an ordered
list of (opaque operation, key) reads, taking the second key from the actual
first return.

No tuning, no role IDs or action meanings exposed to the learner, no test
frequency or vocabulary fit, and no adjective spelling rule.
"""
import argparse
from collections import defaultdict
from itertools import product
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from jepa_play import navigator as nav
from tools.ro02_probe.probe import PAIRS
from tools.ro02_probe.rows import DEMONYMS

ROOT = Path(__file__).resolve().parents[1]
SEED = 23
WIDTH = 16
RIDGE = 1e-4
THRESHOLD = 0.1
PAIRS_6 = [(0, 1), (0, 2), (1, 0), (1, 2), (2, 0), (2, 1)]
TWO_HOP = {(1, 2), (2, 1)}


def load_context_vectors(path):
    with np.load(path, allow_pickle=False) as f:
        names = [str(n) for n in f["names"]]
        vectors = np.asarray(f["vectors"], dtype=np.float32)
    if len(names) != len(set(names)):
        raise ValueError("duplicate names in context file")
    if vectors.ndim != 2 or vectors.shape[0] != len(names):
        raise ValueError(f"bad context shape: {vectors.shape}")
    if not np.isfinite(vectors).all():
        raise ValueError("non-finite context vectors")
    return dict(zip(names, vectors, strict=True))


def unit_np(v):
    norm = float(np.linalg.norm(v))
    if norm <= 1e-12:
        raise ValueError("zero-norm vector")
    return v / norm


def center_on_names(context_map, train_names):
    """Unit-normalize, subtract mean of train_names only, unit-normalize again."""
    train_sorted = sorted(set(train_names))
    unit_map = {n: unit_np(np.asarray(v, dtype=np.float64)) for n, v in context_map.items()}
    mean_vec = np.stack([unit_map[n] for n in train_sorted]).mean(axis=0)
    return {
        n: unit_np(v - mean_vec).astype(np.float32)
        for n, v in unit_map.items()
    }


def make_opaque_env(memory, perm):
    """Environment holding the operation permutation; returns opaque lookup(action, key)."""
    scrambled_to_orig = {int(perm[orig]): int(orig) for orig in range(len(perm))}

    def lookup(action, entity):
        orig = scrambled_to_orig.get(int(action))
        if orig is None:
            return None
        return memory.lookup(orig, entity)

    return lookup


def build_training_observations(training, perm, seed=SEED):
    """Build complete shuffled one-hop (name, scrambled_action, returned_or_None) obs."""
    mem = nav.Memory(training)
    env_lookup = make_opaque_env(mem, perm)
    train_names = sorted({w for row in training for w in row})
    obs = []
    for name in train_names:
        for action in range(len(perm)):
            obs.append((name, action, env_lookup(action, name)))
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(obs))
    return [obs[i] for i in order]


def infer_anonymous_states(observations):
    """Assign anonymous state IDs from lexicographically sorted success signatures."""
    success_ops = defaultdict(set)
    all_names = set()
    all_actions = set()
    for name, action, returned in observations:
        all_names.add(name)
        all_actions.add(int(action))
        if returned is not None:
            success_ops[name].add(int(action))

    sig_by_name = {name: tuple(sorted(success_ops[name])) for name in sorted(all_names)}
    unique_sigs = sorted(set(sig_by_name.values()))
    sig_to_state = {sig: idx for idx, sig in enumerate(unique_sigs)}
    name_to_state = {name: sig_to_state[sig] for name, sig in sig_by_name.items()}
    missing_state = len(unique_sigs)
    return name_to_state, unique_sigs, sorted(all_actions), missing_state


def fit_anonymous_navigator(observations, seed=SEED, width=WIDTH, ridge=RIDGE):
    """Infer anonymous states and fit one linear map per opaque action in JAX."""
    name_to_state, unique_sigs, actions, missing_state = infer_anonymous_states(observations)
    n_states = missing_state + 1

    transitions = set()
    for name, action, returned in observations:
        src = name_to_state[name]
        dst = missing_state if returned is None else name_to_state[returned]
        transitions.add((src, int(action), dst))
    for action in actions:
        transitions.add((missing_state, int(action), missing_state))

    codes = np.random.default_rng(seed).standard_normal((n_states, width)).astype(np.float32)
    codes /= np.linalg.norm(codes, axis=1, keepdims=True)
    maps = []
    for action in actions:
        pairs = sorted((r, t) for r, a, t in transitions if a == action)
        if len(pairs) != n_states or len({r for r, _ in pairs}) != n_states:
            raise ValueError(f"incomplete transitions for action {action}: {pairs}")
        src, dst = zip(*pairs)
        x = jnp.asarray(codes[list(src)])
        y = jnp.asarray(codes[list(dst)])
        w = x.T @ jnp.linalg.solve(x @ x.T + ridge * jnp.eye(len(x), dtype=jnp.float32), y)
        maps.append(np.asarray(w))

    navigator = nav.Navigator(codes, np.stack(maps))
    return navigator, name_to_state, unique_sigs, actions, missing_state


def build_state_centroids(centered_vectors, name_to_state, n_states):
    """Unit class centroid per anonymous state from training names only."""
    buckets = defaultdict(list)
    for name, state in name_to_state.items():
        if name not in centered_vectors:
            raise ValueError(f"missing vector for training name: {name}")
        buckets[state].append(centered_vectors[name])
    centroids = []
    for state in range(n_states):
        mat = jnp.asarray(np.stack(buckets[state]), dtype=jnp.float32)
        mean = jnp.mean(mat, axis=0)
        mean = mean / jnp.linalg.norm(mean)
        centroids.append(mean)
    return jnp.stack(centroids)


def estimate_state(name, centered_vectors, centroids):
    """Nearest unit class centroid using JAX dot product; ties/unknowns abstain."""
    vec = centered_vectors.get(name)
    if vec is None:
        return None
    scores = np.asarray(centroids @ jnp.asarray(vec, dtype=jnp.float32))
    best = float(np.max(scores))
    hits = np.flatnonzero(np.abs(scores - best) <= 1e-12)
    return int(hits[0]) if len(hits) == 1 else None


def plan_sequence(navigator, start_state, goal_state, missing_state, depth=2, threshold=THRESHOLD):
    """Shortest non-empty plan within threshold and max depth; empty/unknown abstains."""
    if start_state is None or goal_state is None:
        return None
    if start_state == missing_state or goal_state == missing_state:
        return None
    if start_state == goal_state:
        return None
    n_actions = len(navigator.maps)
    for n in range(1, depth + 1):
        for seq in product(range(n_actions), repeat=n):
            pred = navigator.predict(start_state, seq)
            if float(np.linalg.norm(pred - navigator.codes[goal_state])) < threshold:
                return tuple(int(a) for a in seq)
    return None


def execute_plan(lookup, source_name, plan):
    """Execute opaque lookup(action, key) calls, max 2 calls, stop on missing."""
    if not plan:
        return None, []
    calls = []
    current = source_name
    for action in plan[:2]:
        returned = lookup(action, current)
        calls.append([int(action), current, returned])
        if returned is None:
            return None, calls
        current = returned
    return current, calls


def oracle_scrambled_plan(src, dst, perm):
    """Independently derived oracle action sequence in scrambled IDs."""
    orig_plans = {
        (0, 1): (0,),
        (0, 2): (2,),
        (1, 0): (1,),
        (2, 0): (3,),
        (1, 2): (1, 2),
        (2, 1): (3, 0),
    }
    return tuple(int(perm[a]) for a in orig_plans[(src, dst)])


def verify_trace(plan, calls, source_name):
    """Verify no off-plan reads: every call follows plan and previous answer."""
    if not plan:
        return len(calls) == 0
    if len(calls) > min(2, len(plan)):
        return False
    expected_key = source_name
    for i, (action, key, returned) in enumerate(calls):
        if int(action) != int(plan[i]) or key != expected_key:
            return False
        if returned is None:
            return i == len(calls) - 1
        expected_key = returned
    return len(calls) == len(plan)


def run_arm(
    navigator,
    missing_state,
    centered_vectors,
    centroids,
    lookup,
    training,
    test_rows,
    perm,
    depth=2,
    wrong_exemplar=False,
):
    rows = []
    folded = strict = missing = exact_plan = two_hop_total = two_hop_folded = 0
    all_traces_valid = True
    for triple_idx, triple in enumerate(test_rows):
        for src, dst in PAIRS_6:
            source_name = triple[src]
            ex_col = (3 - src - dst) if wrong_exemplar else dst
            exemplar_name = training[0][ex_col]
            s_hat = estimate_state(source_name, centered_vectors, centroids)
            g_hat = estimate_state(exemplar_name, centered_vectors, centroids)
            plan = plan_sequence(navigator, s_hat, g_hat, missing_state, depth=depth)
            answer, calls = execute_plan(lookup, source_name, plan)

            ok_trace = verify_trace(plan, calls, source_name)
            all_traces_valid = all_traces_valid and ok_trace

            expected = triple[dst]
            is_strict = answer == expected
            is_folded = answer is not None and nav.key(answer) == nav.key(expected)
            is_missing = answer is None
            o_plan = oracle_scrambled_plan(src, dst, perm)
            is_plan_match = plan == o_plan

            strict += int(is_strict)
            folded += int(is_folded)
            missing += int(is_missing)
            exact_plan += int(is_plan_match)
            if (src, dst) in TWO_HOP:
                two_hop_total += 1
                two_hop_folded += int(is_folded)

            rows.append([
                triple_idx, src, dst, source_name, exemplar_name,
                s_hat, g_hat, list(plan) if plan is not None else None,
                calls, answer, expected, int(is_folded), int(is_plan_match),
            ])

    return dict(
        total=len(rows),
        folded=folded,
        strict=strict,
        missing=missing,
        exact_plan_matches=exact_plan,
        two_hop_total=two_hop_total,
        two_hop_folded=two_hop_folded,
        no_off_plan_reads=all_traces_valid,
        rows=rows,
    )


def run_typed_oracle(training, facts, test_rows):
    answers = []
    model = nav.fit(training)
    mem = nav.Memory(facts)
    folded = strict = missing = two_hop_folded = 0
    for triple in test_rows:
        for src, dst in PAIRS_6:
            answer = model.query(mem, triple[src], src, dst, depth=2)
            answers.append(answer)
            expected = triple[dst]
            strict += int(answer == expected)
            is_folded = answer is not None and nav.key(answer) == nav.key(expected)
            folded += int(is_folded)
            missing += int(answer is None)
            if (src, dst) in TWO_HOP:
                two_hop_folded += int(is_folded)
    return dict(
        total=len(test_rows) * len(PAIRS_6),
        answers=answers,
        folded=folded,
        strict=strict,
        missing=missing,
        two_hop_total=len(test_rows) * len(TWO_HOP),
        two_hop_folded=two_hop_folded,
    )


def check_gates(arms):
    main = arms["main"]
    disc = arms["disconnected"]
    d1 = arms["depth1"]
    wrong = arms["wrong_exemplar"]
    oracle = arms["typed_oracle"]
    checks = dict(
        main_folded_ge_280=main["folded"] >= 280,
        main_two_hop_ge_90=main["two_hop_folded"] >= 90,
        main_exact_plans_ge_280=main["exact_plan_matches"] >= 280,
        wrong_exemplar_le_10=wrong["folded"] <= 10,
        depth1_two_hop_zero=d1["two_hop_folded"] == 0,
        disconnected_all_abstain=disc["missing"] == disc["total"],
        no_off_plan_reads=all(
            arms[k]["no_off_plan_reads"]
            for k in ("main", "disconnected", "depth1", "wrong_exemplar")
        ),
        typed_oracle_330=oracle["folded"] == 330,
    )
    return dict(passed=all(checks.values()), checks=checks)


def compact_json_dumps(report):
    lines = ["{"]
    items = list(report.items())
    for i, (k, v) in enumerate(items):
        comma = "," if i < len(items) - 1 else ""
        if k.endswith("predictions"):
            lines.append(f'  "{k}": [')
            for j, row in enumerate(v):
                rcomma = "," if j < len(v) - 1 else ""
                lines.append(f"    {json.dumps(row, ensure_ascii=False)}{rcomma}")
            lines.append(f"  ]{comma}")
        else:
            lines.append(f'  "{k}": {json.dumps(v, ensure_ascii=False)}{comma}')
    lines.append("}")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path(".data"))
    args = parser.parse_args()

    training = [[*pair.split(), adj] for pair, adj in zip(PAIRS, DEMONYMS, strict=True)]
    facts = json.loads((ROOT / "notes/results/atlas-facts.json").read_text())
    from tools.ro02_probe.fresh import FRESH

    test_rows = [row.split()[:3] for row in FRESH]

    train_names = sorted({w for row in training for w in row})
    eval_names = sorted({w for row in test_rows for w in row})
    assert len(training) == 40
    assert len(facts) == 55
    assert len(test_rows) == 55
    assert len(train_names) == 120
    assert not (set(train_names) & set(eval_names)), "train and eval names must be disjoint"

    context_raw = load_context_vectors(args.data_root / "name-context" / "names.npz")
    centered_vectors = center_on_names(context_raw, train_names)

    perm = np.random.default_rng(SEED).permutation(4)
    observations = build_training_observations(training, perm, seed=SEED)
    navigator, name_to_state, unique_sigs, actions, missing_state = fit_anonymous_navigator(
        observations, seed=SEED, width=WIDTH, ridge=RIDGE
    )
    centroids = build_state_centroids(centered_vectors, name_to_state, missing_state)

    eval_lookup = make_opaque_env(nav.Memory(facts), perm)
    disc_lookup = lambda action, key: None

    main_arm = run_arm(
        navigator, missing_state, centered_vectors, centroids,
        eval_lookup, training, test_rows, perm, depth=2, wrong_exemplar=False,
    )
    disc_arm = run_arm(
        navigator, missing_state, centered_vectors, centroids,
        disc_lookup, training, test_rows, perm, depth=2, wrong_exemplar=False,
    )
    depth1_arm = run_arm(
        navigator, missing_state, centered_vectors, centroids,
        eval_lookup, training, test_rows, perm, depth=1, wrong_exemplar=False,
    )
    wrong_arm = run_arm(
        navigator, missing_state, centered_vectors, centroids,
        eval_lookup, training, test_rows, perm, depth=2, wrong_exemplar=True,
    )
    oracle_arm = run_typed_oracle(training, facts, test_rows)

    oracle_answers = oracle_arm.pop("answers")
    arms = {
        "main": {k: v for k, v in main_arm.items() if k != "rows"},
        "disconnected": {k: v for k, v in disc_arm.items() if k != "rows"},
        "depth1": {k: v for k, v in depth1_arm.items() if k != "rows"},
        "wrong_exemplar": {k: v for k, v in wrong_arm.items() if k != "rows"},
        "typed_oracle": oracle_arm,
    }
    gates = check_gates(arms)

    report = dict(
        seed=SEED,
        width=WIDTH,
        ridge=RIDGE,
        threshold=THRESHOLD,
        device=jax.devices()[0].device_kind,
        train_triples=len(training),
        train_unique_names=len(train_names),
        eval_triples=len(test_rows),
        tasks=len(test_rows) * len(PAIRS_6),
        perm_scrambled_ids=[int(x) for x in perm],
        anonymous_signatures=[list(s) for s in unique_sigs],
        goal="shortest non-empty predicted path to inferred exemplar state within 0.1, depth <= 2",
        gates=gates,
        arms=arms,
        predictions_schema=[
            "triple_idx", "src", "dst", "source_name", "exemplar_name",
            "s_hat", "g_hat", "plan", "calls", "answer", "expected",
            "folded_ok", "plan_match",
        ],
        predictions=main_arm["rows"],
        disconnected_predictions=disc_arm["rows"],
        depth1_predictions=depth1_arm["rows"],
        wrong_exemplar_predictions=wrong_arm["rows"],
        typed_answers=oracle_answers,
    )

    out_path = ROOT / "notes/results/own-reads.json"
    out_path.write_text(compact_json_dumps(report))

    print(f"device={report['device']} passed={gates['passed']} perm={report['perm_scrambled_ids']}")
    print("gates:", gates["checks"])
    for name, stats in arms.items():
        print(name, stats)


if __name__ == "__main__":
    main()
