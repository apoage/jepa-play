"""Prepare the token IDs requested from RO02. No labels leave this machine."""
import hashlib
import json
from pathlib import Path
import unicodedata

import numpy as np
from tokenizers import Tokenizer

DATA = Path(__file__).resolve().parents[1] / ".data"
DIGEST = "c9dbee66967b58f31a7c27f723c3760da3526ccd0427578e8905b0abb0031c4d"


def forms(word):
    plain = ''.join(c for c in unicodedata.normalize("NFD", word) if not unicodedata.combining(c))
    return list(dict.fromkeys(prefix + w for w in (word, word.lower(), plain, plain.lower())
                              for prefix in (" ", "")))


def main():
    directory = DATA / "glimmer-tokens"
    path = directory / "tokenizer.json"
    if hashlib.sha256(path.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("Unexpected tokenizer revision")
    tok = Tokenizer.from_file(str(path)).compile()
    groups = []
    for folder in ("relations", "relations-fresh"):
        with np.load(DATA / folder / "rows.npz") as f:
            groups.extend(f["groups"].tolist())
    names = sorted({w for row in groups for w in row if w != "-"})
    pieces = {}
    for w in names:
        pieces[w] = []
        for text in forms(w):
            ids = tok.encode(text, add_special_tokens=False).ids
            if tok.decode(ids) != text:
                raise ValueError(f"Tokenizer changed {text!r}")
            pieces[w].append(ids)
    tokens = {i: tok.id_to_token(i) for i in sorted({i for seqs in pieces.values() for seq in seqs for i in seq})}
    (directory / "pieces.json").write_text(json.dumps(pieces))
    (directory / "requested.json").write_text(json.dumps(tokens))
    print(len(names), "names,", len(tokens), "rows")


if __name__ == "__main__":
    main()
