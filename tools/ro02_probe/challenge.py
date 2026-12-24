"""Exploratory follow-up. Distractors are selected before reading their scores.
Rank the capital against another city in its country, plus a separate test
against every other token row except the query itself. Return no raw weights.
"""
import json
import sys

import numpy as np
from gguf.gguf_reader import GGUFReader
from gguf.quants import dequantize

from probe import PAIRS

ALTERNATIVES = """
Lyon Munich Milan Barcelona Porto Manchester Cork Salzburg Thessaloniki Krakow
Debrecen Aarhus Gothenburg Bergen Tampere Antwerp Rotterdam Sochi Odessa Osaka
Shanghai Phuket Alexandria Toronto Sydney Salvador Salto Camagüey Istanbul Shiraz
Basra Karachi Mombasa Surabaya Saigon Valparaiso Cusco Medellin Cluj Niš
""".split()
# Use whole city names. Omit alternatives that are not single tokens.


def challenge(reader):
    tensor = next(t for t in reader.tensors if t.name == "token_embd.weight")
    tokens = reader.fields["tokenizer.ggml.tokens"].contents()
    vocab = {s: i for i, s in enumerate(tokens)}
    def unit(indices):
        x = dequantize(tensor.data[indices], tensor.tensor_type).astype(np.float32)
        return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)

    rows = []
    for pair, other in zip(PAIRS, ALTERNATIVES, strict=True):
        country, city = pair.split()
        ids = [vocab.get('Ġ'+word) for word in (country, city, other)]
        if None not in ids[:2]:
            rows.append((country, city, other, *ids))
    src = np.array([r[3] for r in rows])
    dst = np.array([r[4] for r in rows])
    q = unit(src)
    # Use the same matrix product shape in both passes for exact tie comparisons.
    def blocks():
        for start in range(0, len(tokens), 2048):
            stop = min(start+2048, len(tokens))
            sims = q @ unit(slice(start, stop)).T
            sims[src[:, None] == np.arange(start, stop)] = -np.inf
            yield start, stop, sims
    target = np.empty(len(rows))
    near = np.full(len(rows), -np.inf)
    best = np.zeros(len(rows), dtype=int)
    for start, stop, sims in blocks():
        keep = (dst >= start) & (dst < stop)
        target[keep] = sims[keep, dst[keep]-start]
        mask = sims.max(1) > near
        best[mask] = start + sims.argmax(1)[mask]
        near[mask] = sims.max(1)[mask]
    rank = np.zeros(len(rows), dtype=int)
    for start, stop, sims in blocks():
        rank += (sims >= target[:, None]).sum(axis=1)
    results = {}
    for i, (country, city, other, _, _, alt) in enumerate(rows):
        results[country] = dict(capital=city, rank=int(rank[i]), nearest=tokens[best[i]],
                                alternate=other, capital_score=float(target[i]),
                                other_score=None if alt is None else float(q[i] @ unit([alt])[0]))
    eligible = [r for r in results.values() if r['other_score'] is not None]
    return dict(vocabulary=len(tokens), queries=len(rows), same_country_pairs=len(eligible),
                wins=sum(r['capital_score'] > r['other_score'] for r in eligible),
                top={k:int((rank<=k).sum()) for k in (1, 5, 10, 100)}, median_rank=float(np.median(rank)), results=results)


if __name__ == '__main__':
    print(json.dumps(challenge(GGUFReader(sys.argv[1])), indent=2))
