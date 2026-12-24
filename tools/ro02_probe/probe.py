"""Static token-table test. Before scoring, require at least 12 eligible pairs,
>=30% correct and a label permutation p-value below .01. No fitting.
All single-token capitals compete for each country. The supplied candidate
list itself discloses the relation type. No multi-token pooling or case tuning.
"""
import json
import sys

import numpy as np

PAIRS = """
France Paris
Germany Berlin
Italy Rome
Spain Madrid
Portugal Lisbon
England London
Ireland Dublin
Austria Vienna
Greece Athens
Poland Warsaw
Hungary Budapest
Denmark Copenhagen
Sweden Stockholm
Norway Oslo
Finland Helsinki
Belgium Brussels
Netherlands Amsterdam
Russia Moscow
Ukraine Kyiv
Japan Tokyo
China Beijing
Thailand Bangkok
Egypt Cairo
Canada Ottawa
Australia Canberra
Brazil Brasília
Uruguay Montevideo
Cuba Havana
Turkey Ankara
Iran Tehran
Iraq Baghdad
Pakistan Islamabad
Kenya Nairobi
Indonesia Jakarta
Vietnam Hanoi
Chile Santiago
Peru Lima
Colombia Bogotá
Romania Bucharest
Serbia Belgrade
""".strip().splitlines()


def rank(country, city):
    def unit(x):
        return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)

    similarity = unit(country) @ unit(city).T
    tied = (similarity == similarity.max(axis=1, keepdims=True)).sum(axis=1) > 1
    return np.where(tied, -1, similarity.argmax(axis=1))


def evaluate(tokens, table):
    # Choose one shared space marker by vocabulary coverage alone.
    pairs = [row.split() for row in PAIRS]
    vocab = {token: i for i, token in enumerate(tokens)}
    def covered(prefix):
        return [(a, b) for a, b in pairs if prefix+a in vocab and prefix+b in vocab]

    prefix = max(['Ġ', '▁', ''], key=lambda p: len(covered(p)))
    kept = covered(prefix)
    n = len(kept)
    result = dict(prefix=prefix, eligible=n, total=len(pairs), seed=14,
                  skipped=[a for a, b in pairs if (a, b) not in kept])
    if n < 2:
        return dict(result, passed=False)
    countries, cities = zip(*kept)
    query, options = [table([vocab[prefix+w] for w in words]) for words in (countries, cities)]
    picked = rank(query, options)
    correct = int((picked == np.arange(n)).sum())
    rng = np.random.default_rng(14)
    # Shuffle answer labels with predictions held fixed.
    null = (picked == rng.permuted(np.tile(np.arange(n), (10000, 1)), axis=1)).sum(axis=1)
    p = float((1 + (null >= correct).sum()) / (1 + len(null)))
    return dict(result, correct=correct, chance=1/n, p=p, passed=n >= 12 and correct/n >= .3 and p < .01,
                answers={a: dict(expected=b, predicted=cities[i] if i >= 0 else None)
                         for (a, b), i in zip(kept, picked)})


if __name__ == '__main__':
    from gguf.gguf_reader import GGUFReader
    from gguf.quants import dequantize

    reader = GGUFReader(sys.argv[1])
    tensor = next(t for t in reader.tensors if t.name == "token_embd.weight")
    tokens = reader.fields["tokenizer.ggml.tokens"].contents()
    assert len(tokens) <= tensor.data.shape[0]
    result = evaluate(tokens, lambda ids: dequantize(tensor.data[ids], tensor.tensor_type).astype(float))
    result.update(model=sys.argv[1].split('/')[-1], tensor=tensor.name, quant=tensor.tensor_type.name)
    print(json.dumps(result, indent=2))
