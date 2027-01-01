import pytest
from experiments.d3_exposure import disjoint, fingerprints


def test_planted_exposure_and_rewiring_rejected():
    row = {'domain': 'chains', 'prompt': '- a leads to b\n- b leads to c\n- d leads to e\nTrace the chain that starts at a.'}
    problem, family = fingerprints(row)
    inventory = {'domains': {'chains': {'problems': [problem], 'families': list(family)}}}
    assert not disjoint([row], inventory)
    rewired = {'domain': 'chains', 'prompt': row['prompt'].replace('b leads to c', 'b leads to d')}
    assert not disjoint([rewired], inventory)
    with pytest.raises(ValueError):
        disjoint([{'domain': 'chains', 'prompt': 'unknown'}], inventory)


def test_sum_family_and_new_table():
    row = {'domain': 'sums', 'prompt': 'a=2\nb=3\nc=4\nWork out the value of the word "ab"'}
    key, family = fingerprints(row)
    inv = {'domains': {'sums': {'problems': [key], 'families': list(family)}}}
    assert not disjoint([dict(row, prompt=row['prompt'].replace('"ab"', '"ac"'))], inv)
    assert disjoint([dict(row, prompt=row['prompt'].replace('a=2', 'a=9'))], inv)
