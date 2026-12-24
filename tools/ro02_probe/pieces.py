"""Check the tokenizer against GGUF, then return only requested rows."""
import json
from pathlib import Path
import sys

import numpy as np
from gguf.gguf_reader import GGUFReader
from gguf.quants import dequantize


def extract(model):
    tokens = json.loads(Path("requested.json").read_text())
    ids = np.array([int(i) for i in tokens])
    reader = GGUFReader(model)
    vocab = reader.fields["tokenizer.ggml.tokens"].contents()
    if any(vocab[int(i)] != text for i, text in tokens.items()):
        raise ValueError("GGUF and tokenizer disagree")
    table = next(t for t in reader.tensors if t.name == "token_embd.weight")
    rows = dequantize(table.data[ids], table.tensor_type).astype(np.float32)
    print("verified", rows.shape, table.tensor_type.name)
    np.savez("out/pieces.npz", ids=ids, vectors=rows)


if __name__ == "__main__":
    extract(sys.argv[1])
