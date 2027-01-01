"""MV1C | G8 | build | Do live edits preserve the frozen register sources?"""

from hashlib import sha256
import os
from pathlib import Path
import re

import pytest

ROOT = Path(__file__).resolve().parents[1]
MAIN = Path(os.environ.get('JEPA_PLAY_MAIN', ROOT))
PLAN = 'notes/results/a4b-ask-plan.md'
SEAL = '.data/j1716/wt/close.seal'


def check(root, name, digest, seal):
    path = root / name
    assert path.is_file(), f'{seal}: missing {name}'
    assert sha256(path.read_bytes()).hexdigest() == digest, f'{seal}: mismatch {name}'


def members(path):
    return {name: digest for digest, name in re.findall(
        r'^([0-9a-f]{64})  (\S+)$', path.read_text(), re.M)}


def test_a4d_tree_sources():
    # The A4D manifest's archive is the plan lock plus the plan itself.
    # Keep this check active even in a checkout with no external data.
    check(ROOT, PLAN, '61755c1ad058bdc1cdd537f4fc09a31e2432b2f84d4aeb2d761b782dd43eeb6a',
          'A4D manifest.json')
    for name, digest in members(ROOT / PLAN).items():
        if not name.startswith('.data/'):
            check(ROOT, name, digest, 'A4D manifest.json')


@pytest.mark.skipif(not (MAIN / SEAL).exists(), reason='needs frozen archive')
def test_a4d_and_j1716_archive_sources():
    archive = members(ROOT / PLAN)
    check(MAIN, SEAL, archive[SEAL], 'A4D manifest.json')
    for name, digest in archive.items():
        if name.startswith('.data/') and name.endswith('.py'):
            check(MAIN, name, digest, 'A4D manifest.json')
    for name, digest in members(MAIN / SEAL).items():
        if name.endswith('.py'):
            check(MAIN if name.startswith('.data/') else ROOT, name, digest, 'J1716 ' + SEAL)
