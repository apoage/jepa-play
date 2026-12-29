"""Private offline comparison of complete candidate outcomes, without labels."""
import argparse
import functools
import json
from pathlib import Path

import numpy as np

from experiments import qwen_decide as base


def prepare(tok, model, case):
    if set(case) != {'prompt', 'candidates'}:
        raise ValueError('only the prompt and candidates are allowed')
    prompt = base.format_prompt(model, case['prompt'])
    prefix = base.encode_text(tok, prompt)
    candidates = case['candidates']
    if (not isinstance(candidates, list) or len(candidates) != 6
            or not all(isinstance(s, str) and s and '<|' not in s for s in candidates)
            or len(set(candidates)) != 6):
        raise ValueError('six distinct continuations required')
    pieces = []
    for c in candidates:
        ids = base.encode_text(tok, c)
        if (tok.decode(ids, skip_special_tokens=False) != c
                or base.encode_text(tok, prompt + c) != prefix + ids):
            raise ValueError('noncompositional continuation')
        pieces.append(ids)
    if len(set(map(len, pieces))) != 1 or len(prefix) + len(pieces[0]) >= base.MAX_SEQ_LEN:
        raise ValueError('require equal lengths within the context budget')
    return np.asarray(prefix, np.int32), np.asarray(pieces, np.int32)


def choose(scores):
    scores = np.asarray(scores)
    if scores.shape != (6,) or not np.isfinite(scores).all():
        raise ValueError('invalid continuation comparison')
    winners = np.flatnonzero(scores == scores.max())
    return int(winners[0]) if winners.size == 1 else None


def run(model, root, manifest, items, prompts, output, serial=False):
    import jax
    from experiments import qwen_reader, qwen_sequence

    if jax.default_backend() != 'gpu' or len(jax.devices()) != 1:
        raise RuntimeError('select a leased GPU')
    source = root / model
    base.verify_model_root(model, source, manifest)
    tok = base.load_tokenizer(source)
    base.validate_items_and_labels(tok, json.loads(items.read_text()), exchange=True)
    cases = json.loads(prompts.read_text())
    if len(cases) != 192 or len({c['prompt'] for c in cases}) != len(cases):
        raise ValueError('expected 192 distinct prompts')
    rows = [prepare(tok, model, c) for c in cases]
    print(model, 'lexical and length checks passed', flush=True)
    weights = qwen_reader.reader(source)
    get = functools.lru_cache(None)(weights)
    results = []
    with jax.default_matmul_precision('highest'):
        for i, (prefix, pieces) in enumerate(rows):
            if serial:
                scores = qwen_sequence.serial_scores(weights.config, get, prefix, pieces, check=i == 0)
            else:
                scores = [qwen_sequence.score(weights.config, get, prefix, line, check=i == 0)
                          for line in pieces]
            results.append(dict(prompt=base.prompt_digest(cases[i]['prompt']),
                                tokens=base.tokens_digest(np.concatenate((prefix, pieces.ravel()))),
                                choice=choose(scores)))
            if (i + 1) % 16 == 0:
                print(model, i + 1, flush=True)
    with output.open('x') as stream:
        json.dump(results, stream)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--serial', action='store_true')
    parser.add_argument('--model', required=True, choices=base.ALLOWED_MODELS)
    for name in ('root', 'manifest', 'items', 'prompts', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    run(**vars(parser.parse_args()))
