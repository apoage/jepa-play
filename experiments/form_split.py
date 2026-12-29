"""Token-disjoint spelling pairs for transfer to the frozen name panel."""
from pathlib import Path

import numpy as np

from experiments import multitoken, name_world


def split(pieces, training, retained, seed=743):
    """Keep whole relation rows together and exclude tokens shared by either form."""
    used = {token for word in retained for form in pieces[word][:2] for token in form}
    selected = {"dev": [], "fit": []}
    rng = np.random.default_rng(seed)
    for i in rng.permutation(len(training)):
        destination = "dev" if len(selected["dev"]) < 16 else "fit"
        for col in rng.permutation(4):
            word = training[i][col]
            if word == "-" or len(pieces[word]) < 2:
                continue
            a, b = map(set, pieces[word][:2])
            if not a or not b or a & b or (a | b) & used:
                continue
            selected[destination].append(word)
            used.update(a | b)
            if len(selected[destination]) == (16 if destination == "dev" else 64):
                break
        if len(selected["fit"]) == 64:
            return dict(selected, test=list(retained))
    raise ValueError("Insufficient independent spelling pairs")


def prepare(data_root: Path, out: Path) -> None:
    pieces, vectors, training, groups = multitoken.data(data_root)
    test = name_world._select_retained_countries(pieces, training, groups)
    partition = split(pieces, training, test)
    out.mkdir(parents=True, exist_ok=False)
    for name, words in partition.items():
        a, b = (
            np.stack([name_world._pool_form(pieces[w][i], vectors) for w in words]).astype(np.float32)
            for i in (0, 1)
        )
        np.savez(out / f"{name}.npz", a=a, b=b)
