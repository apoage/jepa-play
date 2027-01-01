"""Train-only top-1 veto. No table construction, controls, dev, tune, eval or questions.json."""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments import battery, tiny_core, train_core_scale as trainer, world_battery
from jepa_play import corpus, readiness as R


def asks(data, kind):
    # Recover the ask from training tokens, not the combined train/eval questions file.
    rows = data['splits']['train']
    objects = set(data['meta']['objects'])
    for level, tokens in zip(rows['level'], rows['tokens']):
        if kind == 'ladder' and level in (1, 3):
            yield 'goes with' if level == 1 else 'where'
            continue
        text = ' '.join(data['vocab'][i] for i in tokens if i >= 4)
        question = re.split(r'[.!?] ', text)[-1]
        yield corpus.read_question(question, objects)[1][0]


def check(directory, root, manifest):
    kind = manifest['kind']
    receipt = R.verified_receipt(directory, manifest, kind)
    cfg = receipt['config']
    # Both corpora call the only training split 'train'. load_corpus opens exactly that npz.
    data = trainer.load_corpus(root, cfg['vocab'], splits=('train',))
    R.require(data['fingerprint'] == cfg['fingerprint'], 'wrong train corpus')
    train = data['splits']['train']
    model, config, _ = battery.load_scale(directory / receipt['checkpoint'], cfg['seed'])
    # Both battery forward paths call encode without a key (dropout off).
    if kind == 'world':
        outputs = world_battery.forward(model, train['tokens'], train['input_vec'], train['input_kind'] == 1, (4,))[4]
    else:
        outputs = battery.scale_outputs(model, train['tokens'], (4,))[4]
    targets = None if config.arm == tiny_core.CONTROL else trainer.answer_targets(data)[0]
    R.require(np.isfinite(outputs).all() and (targets is None or np.isfinite(targets).all()), 'non-finite top-1 inputs')
    right = tiny_core.pick(outputs, targets, config.arm) == train['answer_id']

    def counts(values):
        return {'rows': len(values), 'correct': int(values.sum()), 'top1': float(values.mean())}

    def groups(keys):
        return {str(key): counts(right[keys == key]) for key in np.unique(keys)}

    report = dict(receipt=R.identity(receipt), config=cfg, splits=['train'], k=4, overall=counts(right),
                  level=groups(train['level']), label=groups(train['label_kind']),
                  ask=groups(np.array(list(asks(data, kind)))), picture=groups(train['input_kind']))
    report['verdict'] = 'pass' if R.train_pass(report, kind, receipt['train_rows']) else 'fail'
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('fit-dir', 'corpus', 'manifest'):
        parser.add_argument('--' + key, type=Path, required=True)
    args = parser.parse_args(argv)
    report = check(args.fit_dir, args.corpus, R.read(args.manifest))
    (args.fit_dir / 'train_check.json').write_text(json.dumps(report, indent=2, sort_keys=True) + '\n')
    return int(report['verdict'] == 'fail')


if __name__ == '__main__':
    sys.exit(main())
