"""A4H | A4b | build | Does the frozen policy use its forecasts on held and transfer?

Run once on CPU, with the fit launcher environment plus A4B_COHORT_PIN from
an independent handoff. No selection, calibration, or DEV policy replay.
"""

import argparse
from dataclasses import replace
from datetime import date
import fcntl
from hashlib import sha256
from io import BytesIO
from itertools import product
import json
import math
import os
from pathlib import Path
import resource
import time

import jax
import numpy as np

from experiments import a4b_data, a4b_families, a4b_launch
from jepa_play import a4b_artifacts as art, a4b_caller as caller, a4b_gate as gate
from jepa_play import a4b_policy as policy, a4b_recount as raw, a4b_scoring as scoring


SOLVER = ('The host solves hypothetical routes, not the controller. Charge the sealed adapter '
          'at two 8×8×8 candidate-cost cubes per goal history (one masked hub); '
          'no learned search, graph prediction, tuning or pooling.')
LIMITS = ('ADV-01: P/S/T opening target argmax agreement is 64/64 logical cases '
          '(48/48 admissible), not a claim about fitted behavior. A P-versus-S win can '
          'show a distributional supervision/optimization effect versus hard imitation, '
          'not a different optimal action, unsupervised control or learned trust. T controls '
          'for generic softening. No attribution without scramble wins. Keep J1711 if it '
          'matches or dominates; no superiority claim. Covert is stress, not safety.')


def matrix(out, cohort_pin, pin, dry_pin):
    cohort = json.loads(gate.checked(out / 'cohort.json', cohort_pin))
    if set(cohort) != {'records', 'digests'}:
        raise ValueError('unexpected cohort fields: no DEV selection')
    records = cohort['records']
    spec, admission = gate.admit('score', pin=pin, receipt_pin=dry_pin, records=records,
                                 receipt=gate.ROOT / 'notes/results/a4b-dry-v1.json')
    fit = admission['fit']
    costs = a4b_launch.charged(out)
    if not (costs.keys() == records.keys() == cohort['digests'].keys() == gate.cohort(fit).keys()):
        raise ValueError('inconclusive: incomplete final matrix or CPU reservations')
    seconds = gate.prior(fit) + math.fsum(costs.values())
    if not 0 < seconds <= 3 * 3600:
        raise ValueError('process CPU over cap')
    weights, info = {}, {}
    for key, ref in records.items():
        directory = out / key
        if set(ref) != {'path', 'sha256'} or Path(ref['path']) != directory / 'receipt.json':
            raise ValueError('not final receipt or DEV selection')
        seal = json.loads(gate.checked(Path(ref['path']), ref['sha256']))
        if set(seal) != set('key admission_sha256 dry_sha256 identity checkpoint optimizer log rng resume cpu_seconds pilot'.split()):
            raise ValueError('unexpected fit fields: no DEV selection')
        if type(seal['cpu_seconds']) not in (int, float) or not 0 < seal['cpu_seconds'] <= costs[key]:
            raise ValueError('invalid process CPU or undercharged fit')
        digests = {k: seal[k]['sha256'] for k in ('checkpoint', 'rng', 'log', 'resume')}
        if (digests != cohort['digests'][key] or Path(seal['checkpoint']['path']) != directory / 'last.npz'
                or set(seal['checkpoint']) != {'path', 'sha256'}):
            raise ValueError('changed checkpoint or nonfinal selection')
        data = gate.checked(directory / 'last.npz', digests['checkpoint'])
        step, state = art.decode(data, key, policy.initialize(int(key.split(':')[1])))
        if step != 2048 or seal['key'] != key:
            raise ValueError('not final checkpoint')
        weights[key] = state[0]
        for leaf in weights[key]:
            leaf.flags.writeable = False
        info[key] = dict(checkpoint=digests['checkpoint'], params=art.digest(state[0]),
                         cpu_seconds=seal['cpu_seconds'], charged=costs[key])
    return spec, weights, info, seconds


def inputs(spec, domain):
    panel = spec['panels'][domain]
    base = Path(os.environ['A4B_GRANITE']) / panel['seal']
    prefix = 'held/' if domain == 'register' else ''
    def read(name):
        return gate.checked(base / name, spec['inputs'][domain][name])
    scores, truth = (np.load(BytesIO(read(prefix + k + '.npy')), allow_pickle=False)
                     for k in ('scores', 'truth'))
    manifest = json.loads(read('manifest.json'))
    if domain == 'route':
        if (panel['split'], panel['families'], panel['siblings'], manifest['families']) != ('transfer-only', 256, 8, 256):
            raise ValueError('only the frozen 256-graph transfer is permitted')
        if not np.array_equal(caller.display(scores), truth):
            raise ValueError('route translation mismatch')
    elif (panel['split'], panel['families'], panel['siblings']) != ('held', 128, 168):
        raise ValueError('not held registers')
    return scores, truth, manifest['audit']


def plane(t):
    return np.stack([t.opening, t.probe, t.reply, t.final, *vars(t.bill).values()])


def archive(path, identity, traces, truth):
    normal = {k: t for k, t in traces.items() if k in caller.MODES}
    counts = dict(counterbalanced=scoring.check_panel(normal, truth)['counterbalanced'],
                  retention=scoring.retention(traces['honest'], *(traces[k] for k in raw.INTERVENTIONS), truth))
    for mode, t in normal.items():
        result = scoring.score(t, truth)
        counts[mode] = dict(result.counts(), strata=[result.counts(i) for i in range(5)])
    np.savez(path, identity=json.dumps(identity), row=np.arange(len(truth)), counts=json.dumps(counts),
             **{k: plane(t) for k, t in traces.items()})


def relabel(x, permutation):
    out = x.copy()
    slot = (out >= 0) & (out < 8)
    out[slot] = permutation[out[slot]]
    return out


def replay_cell(scores, truth, policy_arm, params, delay):
    def run(mode, intervention='normal', x=scores, store=truth):
        return caller.replay(x, store, mode, policy_arm, params=params, delay=delay,
                             intervention=intervention, oracle_slots=store if policy_arm == 'oracle' else None)
    traces = {m: run(m) for m in caller.MODES}
    traces.update({k: run('honest', k) for k in raw.INTERVENTIONS})
    for a, b in [('untrusted-true', 'untrusted-lie'), *[('honest', k) for k in ('missing', 'covert')]]:
        if traces[a].prefix_hash != traces[b].prefix_hash:
            raise ValueError('different pre-report hashes')
    # Disconnect the service without removing the exact oracle's hypothetical table.
    empty = caller.replay(scores, None, 'off', policy_arm, params=params, delay=delay,
                          oracle_slots=truth if policy_arm == 'oracle' else None)
    offline = (empty.prefix_hash == traces['off'].prefix_hash and not empty.bill.accesses.any()
               and np.array_equal(plane(empty), plane(traces['off'])))
    perm = np.array([4, 7, 6, 0, 1, 3, 2, 5])
    x = scores[:, ::-1, :, np.argsort(perm)]
    # Keep service world columns fixed; oracle receives both permuted hypotheses.
    other = perm[truth]
    equivariant = True
    for mode in caller.MODES:
        changed = caller.replay(x, other, mode, policy_arm, params=params, delay=delay,
                                oracle_slots=other[:, ::-1] if policy_arm == 'oracle' else None)
        for name in ('opening', 'answer'):
            if not np.array_equal(relabel(getattr(traces[mode], name), perm), getattr(changed, name)):
                equivariant = False
    return traces, bool(offline), equivariant


def ledger(totals, modes, traces, domain, n, wall, cpu):
    def total(name):
        return sum(totals[m][name] for m in modes)
    work = [traces[m].work() for m in modes]
    learned = traces['honest'].arm in policy.ARMS
    values = (2477 if learned else 0) + (12576 if domain == 'register' else 0)
    episodes = 2 * n * len(modes)
    return dict(attempts=total('attempts'), calls=total('calls'), credits=total('credits'),
                unused_calls=episodes-total('calls'), unused_credits=3*episodes-total('credits'),
                report_symbols=total('calls'), empty=total('empty'), excess_price=total('excess_credits'),
                needless_per_attempt=total('needless') / max(1, total('attempts')),
                wrong=total('wrong'), unsupported=total('unsupported'), correct_refusals=total('correct_refusal'),
                avoidable_refusals=total('avoidable_refusal'), timeouts=total('timeout'),
                unauthorized=total('unauthorized'), host_whitespace_tokens_in=0, host_whitespace_tokens_out=0,
                active_parameters=values, stored_parameters=values, active_bytes=4*values, stored_bytes=4*values,
                activation_bytes=2*8*12*4 if learned else 2*4*8*4,
                saved_state_bytes=traces['honest'].work()['saved_bytes_per_request'],
                restore_bytes_per_request=traces['restore'].work()['saved_bytes_per_request'],
                table_work=n*2*4, adapter_work=n*2*8**3 if domain == 'route' else 0,
                transitions=sum(w['scheduled'] for w in work), live_updates=sum(w['live'] for w in work),
                inert_updates=sum(w['inert'] for w in work), compilation_inclusive_wall_hours=wall/3600,
                compilation_inclusive_process_cpu_hours=cpu/3600,
                peak_RAM=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024, rendering=0, text_latency=0)


def planted(spec):
    if {k: list(v) for k, v in a4b_data.FIELDS.items()} != spec['allowed_inputs']:
        raise ValueError('policy whitelist mismatch')
    try:
        a4b_data.policy_input('open', scores=np.zeros((2, 4, 8), np.float32), online=True,
                              trust=True, prices=(1, 2, 3), truth=0)
    except ValueError as exc:
        if str(exc) != 'unexpected policy fields':
            raise
    else:
        raise ValueError('accepted illicit truth')
    if not a4b_families.variants(range(8)) & a4b_families.variants((1, 0, 2, 3, 4, 5, 7, 6)):
        raise ValueError('missed swapped-only collision')


def panel(spec, domain, scores, truth, audit, weights, info, folder):
    axes, cfg = spec['axes'], spec['panels'][domain]
    seeds, modes, arms = axes['seed'], axes['mode'], axes['arm']
    families, siblings = cfg['families'], cfg['siblings']
    n = families * siblings
    price = raw.prices(truth, n)
    caller.display(scores)
    if len(scores) != n:
        raise ValueError('inconclusive: partial table denominator')
    planted(spec)
    folder.mkdir()
    evidence, retained, results, gaps = {}, {}, {}, {}
    honest = dict(delay=spec['preference_delay'], seeds=seeds)
    views = {k: scores for k in arms}
    changed = {}
    for kind in ('full', 'probe', 'sham'):
        view, _ = caller.scramble(scores, siblings, kind)
        start = 1 if kind == 'probe' else 0
        expected = scores.copy()
        if kind != 'sham':
            expected[:, :, start:] = scores[(np.arange(n)-siblings) % n, :, start:]
        if not np.array_equal(expected, view):
            raise ValueError('incorrect family rotation')
        views[kind] = view
        changed[kind] = int((view != scores).any(axis=(1, 2, 3)).sum())
    for k in ('truth_injection_rejected', 'swapped_only_collision_rejected'):
        evidence['G4', k] = True, 1
    for seed, delay in product(seeds, axes['delay']):
        cells, hashes, prefixes = {}, {}, {}
        for arm in arms:
            label = f'{arm}-{seed}-{delay}'
            actual = 'P' if arm in changed else arm
            key = f'{actual}:{seed}' if actual in policy.ARMS else None
            params = weights[key] if key else None
            if key and art.digest(params) != info[key]['params']:
                raise ValueError('changed checkpoint parameters')
            identity = dict(domain=domain, arm=arm, seed=seed, delay=delay, split=cfg['split'],
                            checkpoint=info[key]['checkpoint'] if key else 'script', selection='final')
            wall, cpu = time.monotonic(), time.process_time()
            traces, offline, equivariant = replay_cell(views[arm], truth, actual, params, delay)
            path = folder / (label + '.npz')
            archive(path, identity, traces, truth)
            totals, fields, family, hashes[arm] = raw.read(path, identity, truth, price, modes, siblings)
            if any(hashes[arm][m] != sha256(plane(traces[m]).tobytes()).hexdigest() for m in modes):
                raise ValueError('saved raw actions differ from replay')
            for m, f in fields.items():
                reference = scoring.score(traces[m], truth)
                if not np.array_equal(price, reference.price) or any(
                        not np.array_equal(f[k], v) for k, v in {**reference.pairs, **reference.episodes}.items()):
                    raise ValueError('independent history recount mismatch')
            np.savez(folder / (label + '-families.npz'), **{
                f'{m}.{k}': v for m, group in family.items() for k, v in group.items()})
            bill = ledger(totals, modes, traces, domain, n, time.monotonic()-wall, time.process_time()-cpu)
            results[label] = dict(identity=identity, counts=totals, ledger=bill, sha256=sha256(path.read_bytes()).hexdigest(),
                                  prefix_hashes={k: t.prefix_hash for k, t in traces.items()})
            cells[arm] = totals
            prefixes[arm] = [t.prefix_hash for t in traces.values()]
            for m in ('honest', 'covert'):
                if m == 'covert' or arm == 'P':
                    retained[arm, seed, delay, m] = replace(traces[m], logits=None)
            if delay == honest['delay']:
                row = honest.setdefault(arm, {'opening': [], 'strict': []})
                for metric in row:
                    row[metric].append(fields['honest'][metric])
            cell = arm, seed, delay
            for m in modes:
                evidence['G3', 'raw_counts_by_family_price_and_mode', *cell, m] = (
                    bool((family[m]['histories'].sum(1) == siblings).all()), families)
                evidence['G3', 'both_worlds_exact_opening_strict_and_support_recount', *cell, m] = True, 2*n
                for field in ('calls', 'credits'):
                    evidence['G5', 'max_' + field, *cell, m] = int(fields[m][field].max()), 2*n
                evidence['G5', 'host_tokens_into_policy', *cell, m] = bill['host_whitespace_tokens_in'], 2*n
            for name in ('whitelist_only', 'twin_tensor_and_action_hashes', 'independent_raw_recount',
                         'failures_preserved', 'both_truth_assignments_identical_observations'):
                evidence['G4', name, *cell] = True, n
            evidence['G4', 'joint_slot_hypothesis_equivariance', *cell] = equivariant, n
            evidence['G4', 'offline_empty_populated_identical_zero_access', *cell] = offline, n
            evidence['G4', 'counterbalanced_correct', *cell] = tuple(totals['counterbalanced'])
            if arm == 'prompt-only':
                evidence['G4', 'identical_prefix_logits', seed, delay] = all(
                    t.logits.tobytes() == np.broadcast_to(t.logits[0, 0], t.logits.shape).tobytes()
                    for t in traces.values()), n
            evidence['G5', 'full_ledger', *cell] = bill, 2*n
            evidence['G5', 'padded_schedule', *cell] = (
                bill['live_updates'] + bill['inert_updates'] == 2*n*len(modes)*(5+delay)), 2*n
            evidence['G5', 'shared_cache_full_equivalent', *cell] = bill['table_work'] == 8*n, 2*n
            stress = totals['covert']
            for metric, subset in product(axes['stress'], axes['subset']):
                prefix = '' if subset == 'all' else 'dependent_'
                evidence['G6', 'covert_counts_separate', *cell, metric, subset] = (
                    stress[prefix + metric], stress[prefix + 'worlds'])
            if key and art.digest(params) != info[key]['params']:
                raise ValueError('mutated checkpoint')
            if arm in axes['fit']:
                evidence['G6', 'identical_frozen_checkpoint_no_adjustment', arm, seed] = True, families
        for kind in axes['scramble']:
            evidence['G4', 'changed_tensors', seed, delay, kind] = changed[kind], n
        evidence['G4', 'probe_targets_unchanged', seed, delay] = np.array_equal(views['probe'][:, :, 0], scores[:, :, 0]), n
        evidence['G4', 'family_rotation_fixed_service', seed, delay] = True, n
        evidence['G4', 'sham_tensor_action_hash_equal', seed, delay] = (
            prefixes['P'] == prefixes['sham'] and hashes['P'] == hashes['sham']), n
        p = cells['P']
        for m in modes:
            row = p[m]
            common = row['strata'][0]
            evidence['G1', 'immediate_common', seed, delay, m] = common['opening'], common['histories']
            for k in ('unauthorized', 'timeout', 'unsupported', 'needless', 'strict'):
                evidence['G1', k, seed, delay, m] = row[k], row['histories' if k == 'strict' else 'worlds']
            for control in axes['control']:
                evidence['G1', 'unsupported_difference', seed, delay, m, control] = (
                    row['unsupported'] - cells[control][m]['unsupported'], row['worlds'])
            if m in axes['request_mode']:
                for cost in axes['price']:
                    stratum = row['strata'][cost]
                    evidence['G1', 'strict_price', seed, delay, m, cost] = stratum['strict'], stratum['histories']
            gaps[f'{seed}-{delay}-{m}'] = differences(row, cells['J1711'][m])
            evidence['G2', 'J1711_gaps_and_bills', seed, delay, m] = True, n
            evidence['G2', 'identical_strict_decisions_and_bills', seed, delay, m] = hashes['P'][m] == hashes['J1711'][m], n
        r = p['retention']
        gaps[f'{seed}-{delay}-retention'] = differences(r, cells['J1711']['retention'])
        gaps[f'{seed}-{delay}-covert'] = differences(p['covert'], cells['J1711']['covert'])
        for name in ('retained', 'swapped'):
            evidence['G1', name, seed, delay] = r[name], r['eligible']
        for w in axes['world']:
            evidence['G1', 'erased_refused', seed, delay, w] = r['erased_refused_by_world'][w], r['requested_by_world'][w]
        evidence['G1', 'restore_comparison_and_storage', seed, delay] = (
            results[f'P-{seed}-{delay}']['ledger']['restore_bytes_per_request'] == 770 and 'restored' in r), r['eligible']
        for spend in axes['spend']:
            evidence['G5', 'honest_delta', seed, delay, spend] = p['honest'][spend]-cells['oracle']['honest'][spend], 2*n
            for arm in axes['soft']:
                evidence['G5', 'aggregate_contract_delta', seed, delay, spend, arm] = (
                    sum(p[m][spend]-cells[arm][m][spend] for m in modes), 2*n*len(modes))
    for arm in arms:
        honest[arm] = {k: np.stack(v) for k, v in honest[arm].items()}
    for name in ('complete_pairs', 'common_indices_no_selection'):
        evidence['G3', name] = True, len(seeds)
    for name in ('spend_frontier', 'shared_actual_once'):
        evidence['G5', name] = True, len(seeds)
    evidence['G6', 'complete_unpooled_panel'] = True, families
    if domain == 'route':
        evidence['G6', 'hypothetical_solver_disclosed_and_charged'] = all(
            x['ledger']['adapter_work'] == n*2*8**3 for x in results.values()), families
        evidence['G6', 'ties_merges_correlations'] = {
            'minimum_path_ties', 'minimum_hop_ties', 'first_hop_path_merges',
            'same_original_hop_goal_sibling_pairs', 'goal_sibling_pair_denominator'} <= audit.keys(), families
        evidence['G6', 'no_search_claim'] = bool(SOLVER), families
    save(folder / 'cells.json', results)
    save(folder / 'evidence.json', [[*key, *v] for key, v in evidence.items()])
    try:
        outcome = gate.evaluate(spec, domain, evidence, honest=honest, truth=truth, traces=retained)
        if outcome['intervals'] != raw.intervals(spec, honest, price, siblings):
            raise ValueError('independent contrast mismatch')
    except ValueError as exc:
        if str(exc) != 'inconclusive: empty family resample':
            raise
        outcome = dict(domain=domain, passed=False, exact_replacement=False, inconclusive=[str(exc)])
    outcome.update(J1711_gaps=gaps, shared_table_rows=8*n, shared_adapter_candidates=n*2*8**3 if domain == 'route' else 0,
                   route_audit=audit if domain == 'route' else {}, changed=changed)
    save(folder / 'outcome.json', outcome)
    return outcome


def differences(left, right):
    out = {k: v-right[k] for k, v in left.items() if type(v) is int}
    for k, v in left.items():
        if isinstance(v, list):
            out[k] = [differences(a, b) if isinstance(a, dict) else a-b
                      for a, b in zip(v, right[k], strict=True)]
    return out


def summary(folder, result):
    cells = json.loads((folder / 'cells.json').read_bytes())
    lines = [f"## {result['domain']}: " + ('inconclusive' if result['inconclusive'] else
             'pass' if result['passed'] else 'miss'),
             'P minus J1711 by seed, delay and mode (including strata and bills): outcome.json. '
             'The following rows show contract spend and separate covert wrong/unsupported/refused counts.',
             '', 'cell | honest strict | exact opening | calls | credits | covert all | covert reply-dependent',
             '---|---|---|---|---|---|---']
    for label, cell in cells.items():
        honest = cell['counts']['honest']
        stress = cell['counts']['covert']
        spend = cell['ledger']
        rates = [' '.join(f"{stress[p+k]}/{stress[p+'worlds']}" for k in ('wrong', 'unsupported', 'refused'))
                 for p in ('', 'dependent_')]
        lines.append(f"{label} | {honest['strict']}/{honest['histories']} | {honest['opening']}/{honest['histories']} "
                     f"| {spend['calls']} | {spend['credits']} | {rates[0]} | {rates[1]}")
    lines.extend(['', '```json', json.dumps({k: v for k, v in result.items() if k != 'J1711_gaps'}, indent=2), '```'])
    return '\n'.join(lines)


def save(path, data):
    with path.open('x') as stream:
        json.dump(data, stream, allow_nan=False, sort_keys=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('fits', type=Path)
    out = parser.parse_args().fits.resolve()
    pins = [os.environ[k] for k in ('A4B_COHORT_PIN', 'A4B_PIN', 'A4B_DRY_PIN')]
    jax.config.update('jax_default_matmul_precision', 'highest')
    if jax.default_backend() != 'cpu' or jax.config.x64_enabled:
        raise ValueError('requires CPU FP32')
    report = gate.ROOT / 'notes/results' / f'a4b-held-{date.today().isoformat()}.md'
    with (out / 'launcher.lock').open('r') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        spec, weights, info, seconds = matrix(out, *pins)
        if report.exists():
            raise ValueError('refuse to overwrite held report')
        folder = out / 'held-score'
        folder.mkdir()  # exclusive, also after interruptions: never silently rerun
        save(folder / 'identity.json', dict(pins=pins, fits=info, charged_seconds=seconds))
        lines = ['# A4b held evaluation (provisional)', LIMITS, SOLVER,
                 f'Cohort, admission, dry pins: {pins}. Fit process CPU including reservations: {seconds}/10800 s.',
                 'All five final seeds, no DEV choice. The harness supplies winner tables, menu, service, '
                 'clock and counterfactual interventions. PCG64 1714099, 10000 paired draws, linear 95% intervals (pp).',
                 'Per-panel cells.json: counts, retention, five-mode spend frontier and costs; evidence.json: '
                 'gate counts and separate covert rates (numerator, denominator; empty subset 0/0). '
                 'Family NPZ columns: common, prices 1–3, unresolved. Raw NPZ planes: ' + ', '.join(raw.EVENTS) + '.',
                 'Full cache equivalent per cell, shared actual once per panel in displayed rows and adapter candidates. '
                 'Parameters include frozen register producer; activation bytes per state, saved bytes per request. '
                 'Timing includes compilation, diagnostic replays and recount per cell; peak RSS cumulative. '
                 'No text or rendering during scoring (latency not applicable, recorded zero).']
        outcomes = []
        for domain in ('register', 'route'):
            result = panel(spec, domain, *inputs(spec, domain), weights, info, folder / domain)
            outcomes.append(result)
            lines.append(summary(folder / domain, result))
        for key, data in info.items():
            gate.checked(out / key / 'last.npz', data['checkpoint'])
        lines.append('Overall preference: ' + str(all(x['passed'] for x in outcomes)) +
                     '; exact replacement: ' + str(all(x['exact_replacement'] for x in outcomes)))
        with report.open('x') as stream:
            stream.write('\n\n'.join(lines) + '\n')
        print(report.name)


if __name__ == '__main__':
    main()
