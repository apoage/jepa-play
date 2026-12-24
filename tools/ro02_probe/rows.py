"""Export selected input rows into ignored local storage for relation tests."""
import sys

import numpy as np

DEMONYMS = """
French German Italian Spanish Portuguese English Irish Austrian Greek Polish
Hungarian Danish Swedish Norwegian Finnish Belgian Dutch Russian Ukrainian Japanese
Chinese Thai Egyptian Canadian Australian Brazilian Uruguayan Cuban Turkish Iranian
Iraqi Pakistani Kenyan Indonesian Vietnamese Chilean Peruvian Colombian Romanian Serbian
""".split()


def extract(model):
    from gguf.gguf_reader import GGUFReader
    from gguf.quants import dequantize

    from challenge import ALTERNATIVES
    from probe import PAIRS

    reader = GGUFReader(model)
    tensor = next(t for t in reader.tensors if t.name == "token_embd.weight")
    vocab = {s: i for i, s in enumerate(reader.fields["tokenizer.ggml.tokens"].contents())}
    groups = [[*pair.split(), adj, alt] for pair, adj, alt in zip(PAIRS, DEMONYMS, ALTERNATIVES, strict=True)]
    if len(sys.argv) > 2 and sys.argv[2] == "fresh":
        from fresh import FRESH
        groups = [line.split() for line in FRESH]
    names = sorted({w for row in groups for w in row if w != "-" and "Ġ"+w in vocab})
    ids = [vocab["Ġ"+name] for name in names]
    rows = dequantize(tensor.data[ids], tensor.tensor_type).astype(np.float32)
    print(tensor.name, tensor.tensor_type, rows.shape)
    np.savez("out/rows.npz", names=names, vectors=rows, groups=groups)


if __name__ == "__main__":
    extract(sys.argv[1])
