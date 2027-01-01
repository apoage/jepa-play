"""Independent A4D checks: no imports from the builder or model."""

import numpy as np


def families():
    seen = set()
    for tag, n, seed, order in [('prior', 128, 1654001, None), ('train', 256, 1711001, 1711011),
                                ('reserved', 64, 1711002, 1711012), ('held', 128, 1711003, 1711013)]:
        rng = np.random.default_rng(np.random.PCG64(seed))
        rows = []
        for _ in range(10000):
            x = np.arange(8)
            rng.shuffle(x)
            ops = rng.integers(0, 12, 8)
            group = {bytes(ops.tolist())}
            for k in range(7):
                alt = ops.copy()
                alt[[k, k+1]] = ops[[k+1, k]]
                group.add(bytes(alt.tolist()))
            if order and not seen.isdisjoint(group):
                continue
            seen |= group
            rows.append(np.r_[x, ops])
            if len(rows) == n:
                break
        if len(rows) != n:
            raise ValueError('oracle exhausted')
        layouts = np.empty((n * 168 if order else 0, 10), 'u1')
        if order:
            rng = np.random.default_rng(np.random.PCG64(order))
            layouts[:] = [0, 1, *range(8)]
            for row in layouts:
                rng.shuffle(row[:2])
                rng.shuffle(row[2:])
        yield tag, np.array(rows, 'u1'), layouts


def forecast64(params, rows):
    def norm(x):
        return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-5)

    e, bank, weight = (np.asarray(p, np.float64) for p in params)
    code = norm(e + np.eye(8, 32))
    tape = [code[rows[:, :8]]]
    ops = rows[:, 8:].T
    for op in ops:
        tape.append(norm(tape[-1] @ bank[op]))
    base = (code * weight) @ tape[-1].transpose(0, 2, 1)
    corrected = []
    for k in range(7):
        z = norm(norm(tape[k] @ bank[ops[k+1]]) @ bank[ops[k]])
        all_pairs = (tape[k+2] * weight) @ z.transpose(0, 2, 1)
        corrected.append(all_pairs[np.arange(len(rows))[:, None], base.argmax(-1)])
    return base, np.stack(corrected, axis=1)


def display(rows, layouts, fixed64):
    # Scalar interpreter, then map original candidate indices to displayed slots.
    truth, winners = [], []
    for f, row in enumerate(rows.tolist()):
        inverse = []
        for k in range(7):
            ops = row[8:]
            ops[k], ops[k+1] = ops[k+1], ops[k]
            ends = []
            for x in row[:8]:
                for op in ops:
                    if op < 6:
                        x = (x+1, x+2, x+3, 7-x, 3*x+1, 5*x+2)[op] % 8
                    elif op < 10:
                        x ^= int(x // 2 == op-6)
                    elif op == 10:
                        x = (x*2 % 8) + x//4
                    else:
                        x = x//2 + 4*(x % 2)
                ends.append(x)
            inverse.append([ends.index(g) for g in range(8)])
        predicted = fixed64[f].argmax(-1).tolist()
        for a in range(6):
            for b in range(a+1, 7):
                for g in range(8):
                    layout = layouts[len(truth)].tolist()
                    slots = layout[2:]
                    edits = [(a, b)[i] for i in layout[:2]]
                    for source, dest in ((inverse, truth), (predicted, winners)):
                        dest.append([[slots.index(source[k][(g+j) % 8]) for j in range(4)]
                                     for k in edits])
    return np.array(truth, 'u1'), np.eye(8, dtype='<f4')[winners]
