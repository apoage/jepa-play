"""Private operational inputs are optional for checkout-only test runs."""
import os
from pathlib import Path

import pytest


def require_private(root, relative):
    if not (Path(root) / relative).exists():
        pytest.skip(f'private operational file not in this checkout: {relative}')


@pytest.fixture
def stage_runner(request):
    require_private(request.module.MAIN, 'orch/ro02-job.sh')


@pytest.fixture
def stage_call_a(stage_runner, request):
    for name in ('meta.json', 'vocab.json', 'answers.json', 'train.npz'):
        require_private(request.module.CORPUS, name)


def pytest_runtest_setup(item):
    if (item.path.name == 'test_p1_score.py' and
            item.originalname == 'test_director_constants' and 'JEPA_PLAY_MAIN' in os.environ):
        require_private(os.environ['JEPA_PLAY_MAIN'], 'orch/handbacks/OR1-director-plan.md')
    # test_jx_gate.py is itself a hash-bound input. Do not edit or reseal it.
    if item.path.name != 'test_jx_gate.py' or 'locked' not in item.fixturenames:
        return
    gate = item.module.gate
    params = getattr(getattr(item, 'callspec', None), 'params', {})
    # These refusals precede review verification and must still run publicly.
    if (item.originalname == 'test_missing_or_unbound' or
            params.get('name') in (gate.ADMISSION, gate.GATE) or
            params.get('plant') == 'duplicate'):
        return
    main = os.environ.get('JEPA_PLAY_MAIN', gate.ROOT)
    for name in [*sorted(gate.REVIEWS), 'OR3-saturated-plan']:
        require_private(main, f'orch/handbacks/{name}.md')
