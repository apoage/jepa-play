"""Score exact native binding continuations and capture development residual boundaries."""
import argparse
import functools
import json
from pathlib import Path

import numpy as np

from experiments import cue_pairs, qwen_decide


def observe(forward, config, get, seq, capture):
    """Observe query-key and colon positions. This never sees options or labels."""
    taps = []

    def store(index, residual):
        if index != len(taps):
            raise ValueError('out-of-order boundary')
        taps.append(residual[-2:])

    logits = np.asarray(forward(config, get, seq, tap=store if capture else None))
    if logits.ndim != 1 or not np.isfinite(logits).all():
        raise ValueError('bad full vocabulary logits')
    states = None
    if capture:
        import jax.numpy as jnp
        states = np.asarray(jnp.stack(taps))
        expected = (config['num_hidden_layers'] + 1, 2, config['hidden_size'])
        if states.shape != expected or not np.isfinite(states).all():
            raise ValueError('bad residual boundaries')
    return logits, states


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
            ids, options, labels = cue_pairs.tokenize(split, tokenizer)
            if seen.intersection(map(tuple, ids)):
                raise ValueError('split overlap')
            seen.update(map(tuple, ids))
            scores, top, traces = [], [], []
            for i, seq in enumerate(ids):
                logits, states = observe(forward, weights.config, get, seq, split == 'dev')
                if split == 'dev' and i == 0:
                    ref = np.asarray(reference(weights.config, get, seq))
                    if ref.shape != logits.shape:
                        raise ValueError('reference shape')
                    error = float(np.max(np.abs(logits - ref)))
                    if not error <= qwen_decide.REF_MAX_ABS_TOL:
                        raise ValueError(f'full vocabulary error {error}')
                    again, repeat = observe(forward, weights.config, get, seq, True)
                    np.testing.assert_array_equal(again, logits)
                    np.testing.assert_array_equal(repeat, states)
                    plain, _ = observe(forward, weights.config, get, seq, False)
                    np.testing.assert_array_equal(plain, logits)
                    report['parity'] = error
                    print(model, 'parity', error, flush=True)
                if states is not None:
                    traces.append(states)
                top.append(logits.argmax())
                scores.append(logits[options[i]])
                if (i + 1) % 64 == 0:
                    print(model, split, i + 1, flush=True)
            scores, top = np.asarray(scores), np.asarray(top)
            report[split] = cue_pairs.grade(split, scores, top, options, labels)
            np.savez(output / (split + '.npz'), ids=ids, options=options, top=top, scores=scores)
            print(model, split, report[split], flush=True)
            if split == 'dev':
                if not report[split]['passed']:
                    break
                np.save(output / 'boundaries.npy', np.stack(traces), allow_pickle=False)
            (output / 'scores.json').write_text(json.dumps(report, indent=2))
    (output / 'scores.json').write_text(json.dumps(report, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True, choices=qwen_decide.ALLOWED_MODELS)
    for name in ('root', 'manifest', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    run(**vars(parser.parse_args()))
