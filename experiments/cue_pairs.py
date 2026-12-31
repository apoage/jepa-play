"""Counterfactual binding prompts. Native tokenization, no model inference."""
from dataclasses import dataclass
import string

import numpy as np


@dataclass(frozen=True)
class Group:
    prompts: tuple[str, ...]
    answers: tuple[str, ...]
    choices: tuple[str, ...]
    positions: tuple[int, ...]


def groups(split):
    seed, count, noise = {'pulse': (971001, 64, 4), 'dev': (944001, 32, 4), 'short': (944002, 64, 4),
                          'long': (944003, 64, 12)}[split]
    keys = list(string.ascii_uppercase if split == 'dev' else string.ascii_lowercase)
    values = ('red blue green black brown orange purple white yellow pink gray silver gold'
              if split == 'dev' else 'apple bear tree horse moon bird road sun cat lake car box glass stone leaf')
    rng = np.random.default_rng(seed)
    result = []
    for _ in range(count):
        names = rng.choice(keys, noise + 2, replace=False)
        objects = rng.choice(values.split(), noise + 2, replace=False)
        a = int(rng.integers(1, 3))
        b = a + 1
        choices = tuple(sorted((objects[a], objects[b])))
        prompts, answers = [], []
        for flip in range(2):
            if flip:
                objects[a], objects[b] = objects[b], objects[a]
            body = ''.join(f'{k}: {v}\n' for k, v in zip(names, objects, strict=True))
            for q in (a, b):
                prompts.append(body + names[q] + ':')
                answers.append(objects[q])
        result.append(Group(tuple(prompts), tuple(answers), choices, (a, b)))
    return result


def tokenize(split, tokenizer):
    """Build the input and two answer ids separately from evaluator-only truth."""
    def encode(s):
        ids = tokenizer.encode(s, add_special_tokens=False).ids
        if not ids or tokenizer.decode(ids, skip_special_tokens=False) != s:
            raise ValueError('tokenization roundtrip')
        return ids

    inputs, candidates, labels = [], [], []
    for g in groups(split):
        ids = [encode(' ' + item) for item in g.choices]
        if any(len(x) != 1 for x in ids) or ids[0] == ids[1]:
            raise ValueError('distinct single-token answers required')
        for prompt, answer in zip(g.prompts, g.answers, strict=True):
            seq = encode(prompt)
            if any(encode(prompt + ' ' + item) != seq + tok
                   for item, tok in zip(g.choices, ids, strict=True)):
                raise ValueError('noncompositional prefix')
            if len(seq) != 4 * prompt.count('\n') + 2:
                raise ValueError('inconsistent binding token positions')
            inputs.append(seq)
            candidates.append([v[0] for v in ids])
            labels.append(g.choices.index(answer))
    if len(set(map(tuple, inputs))) != len(inputs):
        raise ValueError('duplicate prompt')
    return tuple(np.asarray(x, np.int32) for x in (inputs, candidates, labels))


def grade(split, scores, top, choices, labels):
    n = 32 if split == 'dev' else 64
    if scores.shape != (4*n, 2) or not np.isfinite(scores).all():
        raise ValueError('invalid scores')
    if choices.shape != scores.shape or top.shape != labels.shape or labels.shape != (4*n,):
        raise ValueError('invalid choices')
    row = np.arange(len(labels))
    margins = scores[row, labels] - scores[row, 1-labels]
    good = margins > 0
    complete = int(good.reshape(n, 4).all(1).sum())
    return dict(groups=n, complete=complete, correct=int(good.sum()), total=len(labels),
                ties=int((margins == 0).sum()), top1=int((top == choices[row, labels]).sum()),
                mean_margin=float(margins.mean()),
                passed=bool(complete * 4 >= 3*n and 10*good.sum() >= 9*len(labels)))
