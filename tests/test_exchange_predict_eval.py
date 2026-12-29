import jax.numpy as jnp
from experiments import exchange_control, exchange_predict_eval as ev


def test_authored_scorer_prefers_an_exchange_and_stops_at_goal():
    z = jnp.eye(3, dtype=jnp.float32)[None, ...]
    shifted = z[:, [0, 2, 1]]
    head = ev.authored()
    assert sum(x.size for x in head.values()) == 98
    assert exchange_control.select(head, z, z).item() == 0
    assert exchange_control.select(head, z, shifted).item() == 1 + 1 * 3 + 2


def test_multi_threshold_and_reference_noninferiority():
    h = dict(multi_shortest=100, multi=100, shortest=507, wrong_stop=0, timeout=0)
    baseline = dict(h, multi_shortest=75)
    c = dict(hard=h, random=baseline, freeze=baseline, stop=baseline)
    row = dict(gain=c, unit=c, shuffled=dict(hard=baseline), permuted=dict(hard=baseline),
               ref=dict(hard=dict(h, shortest=512)))
    assert ev.decide(row, 'gain', 5)
    assert ev.decide(row, 'unit', 5)
    row['shuffled'] = dict(hard=dict(h, multi_shortest=76))
    assert not ev.decide(row, 'gain', 5)
    assert ev.decide(row, 'unit', 5)
    assert ev.decide(row, 'gain', 3)
    h['shortest'] = 506
    assert not ev.decide(row, 'unit', 5)
