"""A3G | A3 | build | Does J clear every paired graph and transfer gate?

Run once on the pinned A3F directory with both original split JSONs beside
freeze.json. A valid negative is a completed measurement (exit 0), not a
refusal (exit 1). Keep held/ even on interruption; never retry an opening.
"""

import argparse
from datetime import date
import json
from pathlib import Path
import re
import sys
from tempfile import NamedTemporaryFile
from time import monotonic, process_time

import numpy as np

from experiments.a3_replay import emit
from jepa_play.expression import LatentVisualRenderer
from jepa_play.expression_live import ExpressionStream


RESULTS = Path(__file__).resolve().parents[1] / 'notes/results'
STAGES = ('protocol', 'admission', 'replay', 'intersection', 'publication')


def save(path, data):
    with path.open('x') as out:
        json.dump(data, out, sort_keys=True, allow_nan=False)


def measure(output, states, panels, majority):
    from jepa_play import a3_models as models, a3_scorer as scorer

    reports, index = {}, {}
    for world, lengths in panels.items():
        reports[world] = {}
        for length, panel in lengths.items():
            fits = reports[world][length] = {}

            def record(name, table):
                path = output / f'{world}-{length}-{name}.json'
                digest = scorer.identity(table)
                save(path, table)
                result = scorer.replay_file(panel, path, digest=digest)
                index[path.name] = dict(identity=digest, prediction=table.get('sha256'),
                                        restored=table.get('restored'))
                return result

            fixed = scorer.controls(panel, majority)
            fixed.update(scorer.evaluate(panel, None, 'C'))
            controls = {name: record(name, t) for name, t in fixed.items()}
            for seed in scorer.RULE['seeds']:
                fits[seed] = controls.copy()
                for arm in models.ARMS:
                    tables = scorer.evaluate(panel, states[f'{arm}{seed}'], arm)
                    for name, table in tables.items():
                        fits[seed][name] = record(f'{seed}-{name}', table)
    return reports, index


def numbers(values):
    return ', '.join(f'{v:.8g}' for v in values)


def blocks(data):
    """One host decision snapshot per section; no invented model trajectory."""
    gate, rule, pin = data['gate'], data['rule'], data['commitment']
    summary = np.zeros(64, np.float32)
    summary[:5] = [1, gate['passed'], gate['raw_practical_tie'],
                   *[w['passed'] for w in gate['worlds'].values()]]
    yield '\n'.join([
        '# A3 held comparison (provisional)', '',
        f"Joint pass: {gate['passed']}. Raw practical tie: {gate['raw_practical_tie']}. "
        'A missed gate alone is not equivalence. No promotion.', '',
        f"Manifest `{pin['manifest']}`; cohort `{pin['cohort']}`; ledger `{data['ledger_id']}`.",
        f"Seeds {rule['seeds']} in order; {rule['families']} families per length. "
        'Program requires every original query; revision additionally requires every edit.',
        f"J ≥ {rule['floor']} each seed. J minus each rival: mean ≥ {rule['delta']}, "
        f"lower > 0 (marginal 95%, mean ± {rule['critical']} × sample SD / √{len(rule['seeds'])}, "
        'conditional on these families). R interventions descriptive. All J/R restorations checked.',
        'Same final digests in both worlds. S is the shuffled control; all final prediction and book '
        'floors mandatory, including S. Host supplies starts, alternatives, edits, horizon, goals, '
        'comparison, stopping and truth. No teacher, retrieval or simulator in prediction.',
        'J/S use EMA goals and prefix supervision; R raw goals, D supervised slots with online goals. '
        '13,632 online parameters plus 1,344 EMA stored per fit, not equal active inference.',
        f"Admission through replay and gate: {data['cpu_seconds']:.3f} CPU s, {data['wall_seconds']:.3f} wall s.",
        '', *[f'- {key}: `{digest}`' for key, digest in pin['checkpoints'].items()]
    ]), summary
    for world, result in gate['worlds'].items():
        for endpoint, cell in result['cells'].items():
            lines = [f"## {world} {endpoint} · pass {cell['passed']} (world {result['passed']})", '',
                     '| Arm | Family fractions | J minus arm | Mean | Lower | Upper | Contrast pass |',
                     '|---|---|---|---|---|---|---|']
            latent = [cell['passed'], *cell['rates']['J']]
            for name, rates in cell['rates'].items():
                row = f'| {name} | {numbers(rates)} |'
                c = cell['contrasts'].get(name)
                if c:
                    latent.extend(c['differences'])
                    row += (f" {numbers(c['differences'])} | {c['mean']:.8g} | {c['lower']:.8g} "
                            f"| {c['upper']:.8g} | {c['passed']} |")
                else:
                    row += ' — | — | — | — | — |'
                lines.append(row)
            yield '\n'.join(lines), np.pad(np.asarray(latent, np.float32), (0, 64-len(latent)))
        for length, fits in data['reports'][world].items():
            for seed, row in fits.items():
                lines = [f'### {world} L{length} seed {seed} · row diagnostics', '',
                         '| Arm | Ties | Terminal | Rate (n) |', '|---|---|---|---|']
                latent = []
                for name, report in sorted(row.items()):
                    stats = report['rates']
                    latent.extend([stats['all']['rate'], report['ties']/stats['all']['n'],
                                   report['terminal'] or 0])
                    rates = '; '.join(f"{k}: {v['rate']:.6g} ({v['n']})" for k, v in sorted(stats.items()))
                    lines.append(f"| {name} | {report['ties']} | {report['terminal']} | {rates} |")
                yield '\n'.join(lines), np.pad(np.asarray(latent, np.float32), (0, 64-len(latent)))


def respond(directory, stream, write):
    stage = 'protocol'
    cpu, wall = process_time(), monotonic()
    try:
        from jepa_play import a3_scorer as scorer, a3_seal as seal

        rule = scorer.protocol()
        report = RESULTS / f'a3-held-{date.today().isoformat()}.md'
        if report.exists():
            raise ValueError('report already exists')
        stage = 'admission'
        output, commitment, states, panels, majority = seal.authorize_score(directory)
        stage = 'replay'
        reports, index = measure(output, states, panels, majority)
        stage = 'intersection'
        gate = scorer.intersection(**reports)
        data = dict(commitment=commitment, rule=rule, reports=reports, tables=index, gate=gate,
                    cpu_seconds=process_time()-cpu, wall_seconds=monotonic()-wall)
        stage = 'publication'
        save(output / 'ledger.json', data)
        items = list(blocks(dict(data, ledger_id=scorer.identity(data))))
        with NamedTemporaryFile(dir=RESULTS, mode='w') as tmp:
            tmp.write('\n\n'.join(text for text, _ in items) + '\n')
            tmp.flush()
            report.hardlink_to(tmp.name)  # atomic, never replace an earlier report
    except Exception as exc:
        # Never echo paths, arbitrary held data or partial scores on a refusal.
        reason = type(exc).__name__
        if isinstance(exc, ValueError) and re.fullmatch(
                r'collapsed [JRSD]\d+/(?:goal|\d+)|train choice [JRSD]\d+/\d+|'
                r'[a-zA-Z0-9 -]{1,80}', str(exc)):
            reason = str(exc)
        latent = np.zeros(64, np.float32)
        latent[STAGES.index(stage)] = -1
        items = [(f'A3 refused at {stage}: {reason}', latent)]
        emit(0, items, stream, write)
        return 1
    emit(0, items, stream, write)
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, required=True)
    args = parser.parse_args()
    with ExpressionStream(LatentVisualRenderer(64).render) as stream:
        status = respond(args.directory, stream, lambda line: print(line, flush=True))
    for tile in stream.results():
        print(json.dumps(dict(response=tile.query_id, segment=tile.segment_index,
                              digest=tile.digest, rgb=tile.rgb.tolist())), file=sys.stderr)
    return status


if __name__ == '__main__':
    sys.exit(main())
