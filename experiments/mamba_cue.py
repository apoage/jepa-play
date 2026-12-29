"""Frozen first-generation Mamba cue reader in JAX. No model-supplied code."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from experiments import cue_pairs


def load(root, pin):
    from safetensors import safe_open
    from tokenizers import Tokenizer

    meta = json.loads(pin.read_text())
    for name in ('config.json', 'tokenizer.json', 'model.safetensors'):
        spec = meta['files'][name]
        file = root / name
        if file.is_symlink() or file.stat().st_size != spec['size']:
            raise ValueError('unexpected model file')
        h = sha256()
        with file.open('rb') as f:
            while chunk := f.read(1 << 20):
                h.update(chunk)
        if 'lfs' in spec:
            if h.hexdigest() != spec['lfs']['sha256']:
                raise ValueError('model digest mismatch')
        else:
            from hashlib import sha1
            header = ('blob %d\0' % spec['size']).encode()
            if sha1(header + file.read_bytes()).hexdigest() != spec['blobId']:
                raise ValueError('metadata digest mismatch')
    cfg = json.loads((root / 'config.json').read_text())
    if (cfg['model_type'], cfg['conv_kernel'], cfg['state_size'], cfg['hidden_act'],
            cfg['use_bias'], cfg['use_conv_bias'], cfg['layer_norm_epsilon']) != (
                'mamba', 4, 16, 'silu', False, True, 1e-5):
        raise ValueError('unsupported Mamba variant')
    d, inner, length, rank = (cfg[k] for k in ('hidden_size', 'intermediate_size',
                                               'num_hidden_layers', 'time_step_rank'))
    shapes = {'norm.weight': (d,), 'mixer.in_proj.weight': (2*inner, d),
              'mixer.conv1d.weight': (inner, 1, 4), 'mixer.conv1d.bias': (inner,),
              'mixer.x_proj.weight': (rank+32, inner), 'mixer.dt_proj.weight': (inner, rank),
              'mixer.dt_proj.bias': (inner,), 'mixer.A_log': (inner, 16), 'mixer.D': (inner,),
              'mixer.out_proj.weight': (d, inner)}
    with safe_open(str(root / 'model.safetensors'), framework='np') as f:
        names = set(f.keys())

        def read(name, shape):
            names.remove(name)
            a = f.get_tensor(name)
            if a.shape != shape or a.dtype != np.float32 or not np.isfinite(a).all():
                raise ValueError('unexpected parameter ' + name)
            return a

        emb = read('backbone.embeddings.weight', (cfg['vocab_size'], d))
        norm = read('backbone.norm_f.weight', (d,))
        layers = {k: np.stack([read(f'backbone.layers.{i}.{k}', shape)
                                for i in range(length)]) for k, shape in shapes.items()}
        if names:
            raise ValueError('unexpected untied tensors')
    return (emb, layers, norm), Tokenizer.from_file(str(root / 'tokenizer.json'))


def forward(weights, ids):
    """Scan layers, using a fresh diagonal state per layer and independent sequence."""
    emb, layers, norm = weights

    def rms(x, weight):
        return x * jax.lax.rsqrt(jnp.mean(x*x, axis=-1, keepdims=True) + 1e-5) * weight

    def block(hidden, p):
        u = rms(hidden, p['norm.weight']) @ p['mixer.in_proj.weight'].T
        x, gate = jnp.split(u, 2, axis=-1)
        padded = jnp.pad(x, ((0, 0), (3, 0), (0, 0)))
        conv = p['mixer.conv1d.weight'][:, 0]
        x = jax.nn.silu(p['mixer.conv1d.bias'] + sum(
            padded[:, k:k+x.shape[1]] * conv[:, k] for k in range(4)))
        dt, b, c = jnp.split(x @ p['mixer.x_proj.weight'].T, (-32, -16), axis=-1)
        dt = jax.nn.softplus(dt @ p['mixer.dt_proj.weight'].T + p['mixer.dt_proj.bias'])
        rate = -jnp.exp(p['mixer.A_log'])

        def step(state, values):
            signal, scale, write, read = values
            decay = jnp.exp(rate * scale[..., None])
            state = state * decay + (scale * signal)[..., None] * write[:, None]
            return state, jnp.sum(state * read[:, None], axis=-1)

        start = jnp.zeros((x.shape[0], x.shape[-1], 16), dtype=x.dtype)
        _, y = jax.lax.scan(step, start, tuple(v.swapaxes(0, 1) for v in (x, dt, b, c)))
        y = (y.swapaxes(0, 1) + x * p['mixer.D']) * jax.nn.silu(gate)
        return hidden + y @ p['mixer.out_proj.weight'].T, None

    z, _ = jax.lax.scan(block, emb[ids], layers)
    last = rms(z[:, -1], norm)
    return last, last @ emb.T


def reference(weights, ids):
    """Independent NumPy time-major streaming cache, including per-token FIR history."""
    emb, layers, norm = weights
    length, channels, states = layers['mixer.A_log'].shape
    cache = np.zeros((length, len(ids), channels, 4), np.float32)
    memory = np.zeros((length, len(ids), channels, states), np.float32)
    rates = np.exp(layers['mixer.A_log'])
    for token in ids.T:
        h = emb[token]
        for i in range(length):
            p = {k.removeprefix('mixer.'): v[i] for k, v in layers.items()}
            clean = h / np.sqrt((h**2).mean(1, keepdims=True) + 1e-5) * p['norm.weight']
            u = np.matmul(clean, p['in_proj.weight'].T)
            cache[i] = np.roll(cache[i], -1, axis=-1)
            cache[i, :, :, -1] = u[:, :channels]
            a = (cache[i] * p['conv1d.weight'][:, 0]).sum(2) + p['conv1d.bias']
            x = a * np.exp(-np.logaddexp(0., -a))
            z = x @ p['x_proj.weight'].T
            rank = p['dt_proj.weight'].shape[1]
            dt = np.logaddexp(0., z[:, :rank] @ p['dt_proj.weight'].T + p['dt_proj.bias'])
            memory[i] *= np.exp(-dt[:, :, None] * rates[i])
            memory[i] += np.einsum('bc,bs,bc->bcs', dt, z[:, rank:rank+states], x)
            y = np.einsum('bcs,bs->bc', memory[i], z[:, rank+states:]) + x * p['D']
            g = u[:, channels:]
            h = h + (y*g*np.exp(-np.logaddexp(0., -g))) @ p['out_proj.weight'].T
    last = h / np.sqrt((h**2).mean(1, keepdims=True) + 1e-5) * norm
    return last, last @ emb.T


def run(root, pin, out):
    if jax.default_backend() != 'gpu' or len(jax.devices()) != 1:
        raise RuntimeError('select one leased GPU')
    out.mkdir(exist_ok=False, parents=True)
    host, tokenizer = load(root, pin)
    params = jax.device_put(host)
    print('loaded', sum(v.size for v in jax.tree.leaves(host)), flush=True)
    infer = jax.jit(forward)
    report = {}
    for split in ('dev', 'short', 'long'):
        ids, options, labels = cue_pairs.tokenize(split, tokenizer)
        top, scores = [], []
        for j in range(0, len(ids), 16):
            batch = ids[j:j+16]
            state, logits = map(np.asarray, infer(params, batch))
            if not np.isfinite(logits).all() or not np.isfinite(state).all():
                raise ValueError('nonfinite output')
            candidates = np.take_along_axis(logits, options[j:j+16], 1)
            if split == 'dev' and j == 0:
                again = infer(params, batch)
                np.testing.assert_array_equal(state, np.asarray(again[0]))
                np.testing.assert_array_equal(logits, np.asarray(again[1]))
                ref, raw = reference(host, ids[:2])
                err = np.linalg.norm(state[:2]-ref, axis=1) / np.linalg.norm(ref, axis=1)
                diff = np.abs(np.take_along_axis(raw, options[:2], 1) - candidates[:2])
                print('reference', float(err.max()), float(diff.max()), flush=True)
                if not (err.max() < .001 and diff.max() < .005):
                    raise ValueError('numerical parity')
            top.append(logits.argmax(1))
            scores.append(candidates)
        scores, top = np.concatenate(scores), np.concatenate(top)
        report[split] = cue_pairs.grade(split, scores, top, options, labels)
        np.savez(out / (split + '.npz'), scores=scores, top=top, ids=ids, options=options)
        print(split, report[split], flush=True)
        if split == 'dev' and not report[split]['passed']:
            break
    (out / 'scores.json').write_text(json.dumps(report, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('root', 'pin', 'out'):
        parser.add_argument(key, type=Path)
    with jax.default_matmul_precision('highest'):
        run(**vars(parser.parse_args()))
