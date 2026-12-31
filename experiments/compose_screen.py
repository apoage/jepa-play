"""Screen two-link decisions without intermediate generation."""
import argparse
import functools
import json
from pathlib import Path

import numpy as np

from experiments import compose_pairs, qwen_decide


def run(model, root, manifest, output):
    source = root / model
    qwen_decide.verify_model_root(model, source, manifest)
    tokenizer = qwen_decide.load_tokenizer(source)
    jax, forward, reader, reference = qwen_decide.load_runtime()
    if jax.default_backend() != 'gpu' or len(jax.devices()) != 1:
        raise RuntimeError('one leased device required')
    weights = reader(source)
    get = functools.lru_cache(None)(weights)
    output.mkdir(parents=True, exist_ok=False)
    report = {}
    seen = set()
    with jax.default_matmul_precision('highest'):
        for split in ('dev', 'short', 'long'):
            ids, options, labels = compose_pairs.tokenize(split, tokenizer)
            if seen.intersection(map(tuple, ids)):
                raise ValueError('split overlap')
            seen.update(map(tuple, ids))
            scores, top = [], []
            for i, seq in enumerate(ids):
                logits = np.asarray(forward(weights.config, get, seq))
                if logits.ndim != 1 or not np.isfinite(logits).all():
                    raise ValueError('logits')
                if split == 'dev' and i == 0:
                    ref = np.asarray(reference(weights.config, get, seq))
                    if ref.shape != logits.shape:
                        raise ValueError('reference shape')
                    error = float(np.max(np.abs(logits - ref)))
                    if not error <= qwen_decide.REF_MAX_ABS_TOL:
                        raise ValueError(f'full vocabulary error {error}')
                    np.testing.assert_array_equal(np.asarray(forward(weights.config,get,seq)), logits)
                    report['parity'] = error
                    print(model, 'parity', error, flush=True)
                top.append(logits.argmax())
                scores.append(logits[options[i]])
                if (i + 1) % 64 == 0:
                    print(model, split, i + 1, flush=True)
            scores, top = np.asarray(scores), np.asarray(top)
            report[split] = compose_pairs.grade(split, scores, top, options, labels)
            np.savez(output / (split + '.npz'), ids=ids, options=options, top=top, scores=scores)
            print(model, split, report[split], flush=True)
            if split == 'dev' and not report[split]['passed']:
                break
            (output / 'scores.json').write_text(json.dumps(report, indent=2))
    (output / 'scores.json').write_text(json.dumps(report, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True, choices=qwen_decide.ALLOWED_MODELS)
    for name in ('root', 'manifest', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    run(**vars(parser.parse_args()))
