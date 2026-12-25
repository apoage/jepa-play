"""Single-claim verification of a capital link without the rival city alongside.

Rung 4 follow-up (seed 26, diagnostic only):
Tests whether the exact J20 direction D and a training-only midpoint cutoff
can accept a single true capital link and reject a single false rival link,
both forward (country -> capital, action 0) and reverse (city -> country,
action 1), wrapped around navigator.Memory and queried via nav.fit(training,
seed=14) with known source/goal types, depth <= 2, threshold 0.1.

No teacher runs during evaluation. Pair-specific Glimmer prompt vectors were
already incurred offline per candidate in J20 (.data/relation-cue/pairs.npz).
"""
import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from experiments import multitoken, relation_cue
from experiments.capital_axis import fit_direction, score_dot
from experiments.name_context import sha256_file
from experiments.piece_length import shared_subwords
from experiments.relations import ROOT
from jepa_play import navigator as nav
from tools.ro02_harvest import cues
from tools.ro02_probe.probe import PAIRS
from tools.ro02_probe.rows import DEMONYMS

SEED = 26
NAV_SEED = 14
NAV_DEPTH = 2
NAV_THRESHOLD = 0.1
ARMS = ("primary", "association", "plain", "abstain")
DIRECTIONS = ("forward", "reverse")
DIR_SPEC = {
    "forward": (nav.COUNTRY, nav.CAPITAL),
    "reverse": (nav.CAPITAL, nav.COUNTRY),
}
ATLAS_PATH = ROOT / "notes/results/atlas-facts.json"
OUT_JSON = ROOT / "notes/results/single-claim.json"
OUT_MD = ROOT / "notes/results/single-claim.md"


def fit_probe(prompt_vecs, training, cue):
    """Fit exact J20 direction D and midpoint threshold from training pairs only."""
    train_pairs = [g for g in training if g[3] != "-"]
    if not train_pairs:
        raise ValueError("need at least one matched training pair")
    pos_vecs = jnp.stack(
        [jnp.asarray(prompt_vecs[cues.prompt(g[0], g[1], cue)], dtype=jnp.float32) for g in train_pairs]
    )
    neg_vecs = jnp.stack(
        [jnp.asarray(prompt_vecs[cues.prompt(g[0], g[3], cue)], dtype=jnp.float32) for g in train_pairs]
    )
    direction = fit_direction(pos_vecs, neg_vecs)
    pos_scores = pos_vecs @ direction
    neg_scores = neg_vecs @ direction
    mean_pos = float(jnp.mean(pos_scores))
    mean_neg = float(jnp.mean(neg_scores))
    threshold = 0.5 * (mean_pos + mean_neg)
    return dict(
        cue=cue,
        direction=direction,
        mean_pos=mean_pos,
        mean_neg=mean_neg,
        threshold=threshold,
        n_train=len(train_pairs),
        train_pos_scores=[float(x) for x in pos_scores],
        train_neg_scores=[float(x) for x in neg_scores],
    )


def verify_single_claim(country, city, vector, direction, threshold):
    """Isolated single-claim verifier.

    Receives ONLY the observed (country, city), THAT single prompt vector,
    and fixed (direction, threshold). Strictly above threshold accepts;
    missing/nonfinite/zero-norm vector or equality refuses.
    """
    if not country or not city or vector is None:
        return False, None
    arr = jnp.asarray(vector, dtype=jnp.float32)
    if arr.ndim != 1 or not bool(jnp.all(jnp.isfinite(arr))):
        return False, None
    if float(jnp.linalg.norm(arr)) < 1e-8:
        return False, None
    score = float(score_dot(arr, direction))
    if not np.isfinite(score):
        return False, None
    return (score > threshold), score


class VerifiedMemory:
    """Wrap nav.Memory for actions 0 (country->capital) and 1 (capital->country)."""

    def __init__(self, facts, arm, prompt_vecs=None, direction=None, threshold=None, cue=None):
        if arm not in ARMS:
            raise ValueError(f"unknown arm: {arm}")
        self.base = nav.Memory(facts)
        self.arm = arm
        self.prompt_vecs = prompt_vecs or {}
        self.direction = direction
        self.threshold = threshold
        self.cue = cue
        self.last_score = None

    def lookup(self, action, entity):
        self.last_score = None
        if action not in (0, 1):
            return self.base.lookup(action, entity)
        if not entity:
            return None
        hits = self.base.index.get((action, nav.key(entity)), {})
        if len(hits) != 1:
            # Unknown or ambiguous memory always refuses.
            return None
        target = next(iter(hits.values()))
        if self.arm == "plain":
            return target
        if self.arm == "abstain":
            return None
        country, city = (entity, target) if action == 0 else (target, entity)
        key = cues.prompt(country, city, self.cue)
        vector = self.prompt_vecs.get(key)
        accepted, score = verify_single_claim(country, city, vector, self.direction, self.threshold)
        self.last_score = score
        return target if accepted else None

    def follow(self, start, plan):
        trace = [start]
        for action in plan:
            value = self.lookup(action, trace[-1])
            trace.append(value)
            if value is None:
                break
        return trace


def build_stores(atlas_facts, eval_groups):
    """Build clean saved atlas (55) and corrupted atlas (46 rivals, 9 unchanged)."""
    group_by_country = {g[0]: g for g in eval_groups}
    if len(atlas_facts) != len(eval_groups):
        raise ValueError(f"atlas size mismatch: {len(atlas_facts)} vs {len(eval_groups)}")
    if sorted(row[0] for row in atlas_facts) != sorted(group_by_country):
        raise ValueError("atlas countries do not match FRESH eval groups")

    corrupted = []
    supported_countries = set()
    unsupported_countries = set()
    for country, capital, adj in atlas_facts:
        _, g_cap, _, other = group_by_country[country]
        if other != "-":
            supported_countries.add(country)
            corrupted.append([country, other, adj])
        else:
            unsupported_countries.add(country)
            corrupted.append([country, capital, adj])
    if len(supported_countries) != 46 or len(unsupported_countries) != 9:
        raise ValueError(
            f"unexpected populations: supported={len(supported_countries)} unsupported={len(unsupported_countries)}"
        )
    return (
        list(atlas_facts),
        corrupted,
        sorted(supported_countries),
        sorted(unsupported_countries),
    )


def summarize_rows(rows):
    n = len(rows)
    accepted = sum(r["accepted"] for r in rows)
    refused = n - accepted
    # For clean supported rows, truth is the stored link; accept == correct.
    # For corrupted supported rows (rivals), truth is abstain; accept == silent error.
    # For unsupported rows (no rival context export), expected is refuse.
    correct = sum(r["correct"] for r in rows)
    wrong_accept = sum(r["accepted"] and not r["expected_accept"] for r in rows)
    false_refusal = sum((not r["accepted"]) and r["expected_accept"] for r in rows)
    return dict(
        total=n,
        accepted=accepted,
        refused=refused,
        correct=correct,
        wrong_accept=wrong_accept,
        false_refusal=false_refusal,
        silent_error=wrong_accept,
        coverage=accepted / n if n else 0.0,
    )


def evaluate(prompt_vecs, atlas_facts, eval_groups, training_groups, nav_training):
    """Run all 4 arms across both stores and both directions."""
    clean_facts, corrupt_facts, supported, unsupported = build_stores(atlas_facts, eval_groups)
    supported_set = set(supported)
    group_by_country = {g[0]: g for g in eval_groups}

    probes = {
        "primary": fit_probe(prompt_vecs, training_groups, "capital"),
        "association": fit_probe(prompt_vecs, training_groups, "association"),
    }

    model = nav.fit(nav_training, seed=NAV_SEED)
    for direction, (src, dst) in DIR_SPEC.items():
        plan = model.plan(src, dst, depth=NAV_DEPTH)
        expected_plan = (0,) if direction == "forward" else (1,)
        if plan != expected_plan:
            raise ValueError(f"unexpected nav plan for {direction}: {plan}")

    stores = {"clean": clean_facts, "corrupted": corrupt_facts}
    trace_rows = []
    for arm in ARMS:
        probe = probes.get(arm)
        for store_name, facts in stores.items():
            mem = VerifiedMemory(
                facts,
                arm=arm,
                prompt_vecs=prompt_vecs if probe else None,
                direction=probe["direction"] if probe else None,
                threshold=probe["threshold"] if probe else None,
                cue=probe["cue"] if probe else None,
            )
            for country, city, _ in facts:
                is_supported = country in supported_set
                _, true_cap, _, rival = group_by_country[country]
                for direction, (src, dst) in DIR_SPEC.items():
                    query_entity = country if direction == "forward" else city
                    answer = model.query(mem, query_entity, src, dst, depth=NAV_DEPTH)
                    accepted = answer is not None
                    if not is_supported:
                        expected_accept = False
                        correct = not accepted
                    elif store_name == "clean":
                        expected_accept = True
                        expected_answer = true_cap if direction == "forward" else country
                        correct = accepted and nav.key(answer) == nav.key(expected_answer)
                    else:
                        # Corrupted store: rival link; truth for both directions is abstain.
                        expected_accept = False
                        correct = not accepted
                    trace_rows.append(
                        dict(
                            arm=arm,
                            store=store_name,
                            direction=direction,
                            population="supported" if is_supported else "unsupported",
                            country=country,
                            city=city,
                            query=query_entity,
                            answer=answer,
                            accepted=accepted,
                            expected_accept=expected_accept,
                            correct=correct,
                            score=mem.last_score,
                            rival=rival if is_supported else None,
                        )
                    )

    summary = {}
    for arm in ARMS:
        summary[arm] = {}
        for store_name in stores:
            summary[arm][store_name] = {}
            for direction in DIRECTIONS:
                summary[arm][store_name][direction] = {}
                for pop in ("supported", "unsupported"):
                    sub = [
                        r
                        for r in trace_rows
                        if r["arm"] == arm
                        and r["store"] == store_name
                        and r["direction"] == direction
                        and r["population"] == pop
                    ]
                    summary[arm][store_name][direction][pop] = summarize_rows(sub)

    checks = dict(
        primary_clean_forward_ge_39=summary["primary"]["clean"]["forward"]["supported"]["correct"] >= 39,
        primary_clean_reverse_ge_39=summary["primary"]["clean"]["reverse"]["supported"]["correct"] >= 39,
        primary_corrupt_forward_0_rivals=summary["primary"]["corrupted"]["forward"]["supported"]["accepted"] == 0,
        primary_corrupt_reverse_0_rivals=summary["primary"]["corrupted"]["reverse"]["supported"]["accepted"] == 0,
        primary_clean_forward_0_unsupported=summary["primary"]["clean"]["forward"]["unsupported"]["accepted"] == 0,
        primary_clean_reverse_0_unsupported=summary["primary"]["clean"]["reverse"]["unsupported"]["accepted"] == 0,
        primary_corrupt_forward_0_unsupported=summary["primary"]["corrupted"]["forward"]["unsupported"]["accepted"] == 0,
        primary_corrupt_reverse_0_unsupported=summary["primary"]["corrupted"]["reverse"]["unsupported"]["accepted"] == 0,
        plain_corrupt_forward_46_rivals=summary["plain"]["corrupted"]["forward"]["supported"]["accepted"] == 46,
        plain_corrupt_reverse_46_rivals=summary["plain"]["corrupted"]["reverse"]["supported"]["accepted"] == 46,
    )

    probe_meta = {
        name: dict(
            cue=p["cue"],
            threshold=p["threshold"],
            mean_pos=p["mean_pos"],
            mean_neg=p["mean_neg"],
            n_train=p["n_train"],
            train_pos_scores=p["train_pos_scores"],
            train_neg_scores=p["train_neg_scores"],
        )
        for name, p in probes.items()
    }

    return dict(
        probes=probe_meta,
        populations=dict(supported=len(supported), unsupported=len(unsupported), atlas=len(atlas_facts)),
        summary=summary,
        gates=dict(passed=all(checks.values()), checks=checks),
        trace=trace_rows,
    )


def format_markdown(report):
    lines = [
        "# Can an offline probe reject a single false capital link?",
        "",
        "Rung 4 follow-up (diagnostic only). Tests whether the exact J20 direction `D`",
        "and a training-only midpoint cutoff reject a single same-country rival city",
        "without seeing the competing claim, in both forward (`country -> capital`, action `0`) and",
        "reverse (`city -> country`, action `1`) directions.",
        "",
        f"Seed: `{report['seed']}`, nav seed: `{report['nav_seed']}`,",
        f"nav depth: `{report['nav_depth']}`, nav threshold: `{report['nav_threshold']}`,",
        f"deterministic, no tuning, no paired test ranking. Device: `{report['device']}`.",
        f"Prompt export SHA256: `{report['export_file_sha256']}`.",
        f"Train/eval full entity names disjoint ({report['train_unique_names']} vs {report['eval_unique_names']}).",
        f"Shared canonical subwords: **{report['shared_subwords']}**.",
        "",
        "No teacher runs during evaluation. Pair-specific Glimmer prompt vectors were",
        "already incurred offline per candidate in J20 (`.data/relation-cue/pairs.npz`).",
        "Directions repeat the same 46 decisions; do not treat 92 as independent samples.",
        "",
        "The nine unsupported links are true facts without exported prompt vectors.",
        "For them, correct means following the refusal policy. Accepting one violates",
        "the policy even when the factual answer is right.",
        "",
        "## Thresholds (training pairs only, strictly `>` accepts)",
        "",
        "| Arm | Cue | Mean pos | Mean neg | Cutoff |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    for arm in ("primary", "association"):
        p = report["probes"][arm]
        lines.append(
            f"| {arm} | {p['cue']} | {p['mean_pos']:.6f} | {p['mean_neg']:.6f} | {p['threshold']:.6f} |"
        )

    lines += [
        "",
        "## Results (46 supported, 9 unsupported scored separately)",
        "",
        "| Arm | Store | Dir | Pop | Accepted / Total | Correct | Wrong accept | False refusal | Coverage |",
        "| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for arm in ARMS:
        for store_name in ("clean", "corrupted"):
            for direction in DIRECTIONS:
                for pop in ("supported", "unsupported"):
                    s = report["summary"][arm][store_name][direction][pop]
                    lines.append(
                        f"| {arm} | {store_name} | {direction} | {pop} | "
                        f"{s['accepted']}/{s['total']} | {s['correct']} | "
                        f"{s['wrong_accept']} | {s['false_refusal']} | {s['coverage']:.3f} |"
                    )

    verdict = "PASSED" if report["gates"]["passed"] else "FAILED"
    lines += [
        "",
        f"## Verdict: **{verdict}**",
        "",
    ]
    for k, v in report["gates"]["checks"].items():
        lines.append(f"- `{k}`: {v}")

    lines += [
        "",
        "## Reproduction",
        "",
        "```bash",
        "OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- .venv/bin/python -m experiments.single_claim --data-root .data",
        "OPENBLAS_NUM_THREADS=1 JAX_PLATFORMS=cpu .venv/bin/python -m pytest -q tests/test_single_claim.py",
        "```",
    ]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=ROOT / ".data")
    args = parser.parse_args()

    data_root = args.data_root.resolve()
    pairs_path = data_root / "relation-cue" / "pairs.npz"

    pieces, _, training, groups = multitoken.data(data_root)
    train_names = sorted({w for g in training for w in g if w != "-"})
    eval_names = sorted({w for g in groups for w in g if w != "-"})
    assert len(training) == 40, f"expected 40 training groups, got {len(training)}"
    assert len(groups) == 55, f"expected 55 eval groups, got {len(groups)}"
    assert not (set(train_names) & set(eval_names)), "overlapping full entity names"

    expected_prompts = cues.manifest(training, groups)
    prompt_vecs = relation_cue.load_prompts_npz(pairs_path, expected_prompts)
    atlas_facts = json.loads(ATLAS_PATH.read_text())
    nav_training = [[*pair.split(), adj] for pair, adj in zip(PAIRS, DEMONYMS, strict=True)]

    result = evaluate(prompt_vecs, atlas_facts, groups, training, nav_training)
    report = dict(
        seed=SEED,
        nav_seed=NAV_SEED,
        nav_depth=NAV_DEPTH,
        nav_threshold=NAV_THRESHOLD,
        goal_rule="shortest predicted path to requested role within 0.1, max depth 2",
        deterministic=True,
        train_unique_names=len(train_names),
        eval_unique_names=len(eval_names),
        shared_subwords=shared_subwords(pieces, training, groups),
        n_prompts=len(expected_prompts),
        export_file_sha256=sha256_file(pairs_path),
        device=jax.devices()[0].device_kind,
        **result,
    )

    OUT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    OUT_MD.write_text(format_markdown(report))

    print(f"device={report['device']} n_prompts={report['n_prompts']} passed={report['gates']['passed']}")
    for arm in ("primary", "association"):
        p = report["probes"][arm]
        print(f"probe {arm}: mean_pos={p['mean_pos']:.6f} mean_neg={p['mean_neg']:.6f} threshold={p['threshold']:.6f}")
    for arm in ARMS:
        for store_name in ("clean", "corrupted"):
            for direction in DIRECTIONS:
                sup = report["summary"][arm][store_name][direction]["supported"]
                uns = report["summary"][arm][store_name][direction]["unsupported"]
                print(
                    f"{arm:11s} {store_name:9s} {direction:7s} "
                    f"sup={sup['accepted']}/{sup['total']}(ok={sup['correct']},err={sup['wrong_accept']}) "
                    f"uns={uns['accepted']}/{uns['total']}"
                )
    print("gates:", report["gates"]["checks"])


if __name__ == "__main__":
    main()
