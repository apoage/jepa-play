import numpy as np
import jax
from experiments import cue_pairs, mamba_cue


def test_independent_streaming_and_batched_causal_mamba():
    rng = np.random.default_rng(945)
    def x(*shape):
        return rng.normal(0, .35, shape).astype('f4')
    p = {'norm.weight': x(2, 8), 'mixer.in_proj.weight': x(2, 32, 8),
         'mixer.conv1d.weight': x(2, 16, 1, 4), 'mixer.conv1d.bias': x(2, 16),
         'mixer.x_proj.weight': x(2, 34, 16), 'mixer.dt_proj.weight': x(2, 16, 2),
         'mixer.dt_proj.bias': x(2, 16), 'mixer.A_log': x(2, 16, 16), 'mixer.D': x(2, 16),
         'mixer.out_proj.weight': x(2, 8, 16)}
    params = x(16, 8), p, x(8)
    ids = rng.integers(16, size=(3, 10))
    ref = mamba_cue.reference(params, ids)
    out = jax.jit(mamba_cue.forward)(params, ids)
    for a, b in zip(ref, out, strict=True):
        np.testing.assert_allclose(a, b, atol=1e-5, rtol=1e-5)


def test_swapped_groups_block_position_and_key_shortcuts():
    seen = set()
    for split in ('dev', 'short', 'long'):
        for g in cue_pairs.groups(split):
            assert len(g.prompts) == 4 and len(set(g.answers)) == 2
            assert g.answers[0] == g.answers[3] != g.answers[1] == g.answers[2]
            for i, text in enumerate(g.prompts):
                assert text not in seen
                seen.add(text)
                *facts, query = text.splitlines()
                assert int(split == 'long') == int(len(facts) == 14)
                d = dict(line.split(': ') for line in facts)
                assert len(d) == len(facts) and d[query[0]] == g.answers[i]
                assert query == g.prompts[i ^ 2].splitlines()[-1]
                assert sorted(text.split()) == sorted(g.prompts[i ^ 2].split())
                assert g.prompts[i ^ 1].splitlines()[:-1] == facts


def test_ties_and_partial_groups_do_not_pass():
    scores = np.ones((128, 2))
    choices = np.tile([5, 6], (128, 1))
    top = np.full(128, 5)
    labels = np.zeros(128, int)
    scores[:, 0] = 2.
    scores[::4, 0] = 1.
    result = cue_pairs.grade('dev', scores, top, choices, labels)
    assert not result['passed'] and result['ties'] == 32 and result['complete'] == 0
