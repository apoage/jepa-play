"""Deterministic case selector for J511 stream replay.

Selects archived J500 action traces from plain or gzipped JSONL files under
``<root>/{connected,offline,memory}.jsonl[.gz]`` and pairs them with fresh
world instances from ``revisit_world.cases`` and ``memory_world.make_world``.

Pure selection and validation only: no rollouts, no scoring, no model code.
"""

from __future__ import annotations

from dataclasses import replace
import gzip
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from experiments import memory_world, revisit_world
from jepa_play.read_action import NUM_ACTIONS

OFFLINE_SOURCE: str = "new_offline"
REVISIT_DELAYS: Tuple[int, ...] = (1, 2)
MEMORY_DELAYS: Tuple[int, ...] = (1, 2, 3)
DEFAULT_POLICIES: Tuple[str, ...] = (
    "rotated_2901",
    "rotated_2902",
    "rotated_2903",
)
DEFAULT_SEED: int = 500000
DEFAULT_N: int = 32
DEFAULT_MEMORY_SEED: int = 501000

RevisitKey = Tuple[int, int, int, str]
MemoryKey = Tuple[int, int, int, int, str]
CaseKey = Tuple[Any, ...]
SelectedCase = Tuple[str, str, CaseKey, Any, Tuple[int, ...]]


def _is_exact_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _open_jsonl(root: Path, stem: str):
    plain = root / f"{stem}.jsonl"
    gz = root / f"{stem}.jsonl.gz"
    if plain.is_file():
        return plain.open("rt", encoding="utf-8"), plain
    if gz.is_file():
        return gzip.open(gz, "rt", encoding="utf-8"), gz
    raise FileNotFoundError(
        f"Missing archive file for {stem!r}: expected {plain} or {gz}"
    )


def _validate_actions(actions: Any, ctx: str) -> Tuple[int, ...]:
    if not isinstance(actions, list) or len(actions) == 0:
        raise ValueError(f"{ctx}: actions must be a non-empty list, got {actions!r}")
    out: List[int] = []
    for a in actions:
        if not _is_exact_int(a) or not (0 <= a < NUM_ACTIONS):
            raise ValueError(f"{ctx}: invalid action {a!r}")
        out.append(int(a))
    return tuple(out)


def _check_variant(obj: Mapping[str, Any], expected: Optional[str], ctx: str) -> None:
    if obj.get("variant") != expected:
        raise ValueError(f"{ctx}: mismatched variant, expected {expected!r}")


def _parse_revisit_archive(
    root: Path,
    stem: str,
    allowed_policies: frozenset[str],
    target_keys: frozenset[RevisitKey],
    *,
    require_source: Optional[str] = None,
    expected_variant: Optional[str] = None,
) -> Dict[Tuple[str, RevisitKey], Tuple[int, ...]]:
    index: Dict[Tuple[str, RevisitKey], Tuple[int, ...]] = {}
    fh, path = _open_jsonl(root, stem)
    with fh:
        for line_no, raw_line in enumerate(fh, start=1):
            text = raw_line.strip()
            if not text:
                continue
            ctx = f"{path.name}:{line_no}"
            try:
                obj = json.loads(text)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{ctx}: malformed JSON: {exc}") from exc
            if not isinstance(obj, dict):
                raise ValueError(f"{ctx}: expected JSON object")

            policy = obj.get("policy")
            if not isinstance(policy, str):
                raise ValueError(f"{ctx}: invalid policy {policy!r}")
            if policy not in allowed_policies:
                continue

            if require_source is not None:
                source = obj.get("source")
                if source == "old":
                    continue
                if source != require_source:
                    raise ValueError(
                        f"{ctx}: mismatched source {source!r}, expected {require_source!r}"
                    )

            _check_variant(obj, expected_variant, ctx)

            raw_key = obj.get("key")
            if not isinstance(raw_key, list) or len(raw_key) != 4:
                raise ValueError(f"{ctx}: invalid key {raw_key!r}")
            if not all(_is_exact_int(x) for x in raw_key[:3]) or not isinstance(
                raw_key[3], str
            ):
                raise ValueError(f"{ctx}: malformed revisit key {raw_key!r}")
            key: RevisitKey = (
                int(raw_key[0]),
                int(raw_key[1]),
                int(raw_key[2]),
                str(raw_key[3]),
            )
            if key not in target_keys:
                continue

            actions = _validate_actions(obj.get("actions"), ctx)
            entry_key = (policy, key)
            if entry_key in index:
                raise ValueError(
                    f"{ctx}: duplicate entry for policy={policy!r}, key={key!r}"
                )
            index[entry_key] = actions
    return index


def _parse_memory_archive(
    root: Path,
    allowed_policies: frozenset[str],
    target_keys: frozenset[MemoryKey],
    *,
    expected_variant: Optional[str] = None,
) -> Dict[Tuple[str, MemoryKey], Tuple[int, ...]]:
    index: Dict[Tuple[str, MemoryKey], Tuple[int, ...]] = {}
    fh, path = _open_jsonl(root, "memory")
    with fh:
        for line_no, raw_line in enumerate(fh, start=1):
            text = raw_line.strip()
            if not text:
                continue
            ctx = f"{path.name}:{line_no}"
            try:
                obj = json.loads(text)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{ctx}: malformed JSON: {exc}") from exc
            if not isinstance(obj, dict):
                raise ValueError(f"{ctx}: expected JSON object")

            policy = obj.get("policy")
            if not isinstance(policy, str):
                raise ValueError(f"{ctx}: invalid policy {policy!r}")
            if policy not in allowed_policies:
                continue

            _check_variant(obj, expected_variant, ctx)

            raw_key = [obj.get(k) for k in ("seed", "delay", "order", "goal", "mode")]
            if "key" in obj and obj["key"] != raw_key:
                raise ValueError(f"{ctx}: invalid memory key {raw_key!r}")
            if not all(_is_exact_int(x) for x in raw_key[:4]) or not isinstance(
                raw_key[4], str
            ):
                raise ValueError(f"{ctx}: malformed memory key {raw_key!r}")
            key: MemoryKey = (
                int(raw_key[0]),
                int(raw_key[1]),
                int(raw_key[2]),
                int(raw_key[3]),
                str(raw_key[4]),
            )
            if key not in target_keys:
                continue

            actions = _validate_actions(obj.get("actions"), ctx)
            entry_key = (policy, key)
            if entry_key in index:
                raise ValueError(
                    f"{ctx}: duplicate entry for policy={policy!r}, key={key!r}"
                )
            index[entry_key] = actions
    return index


def _target_offline_keys(n: int) -> List[RevisitKey]:
    keys: List[RevisitKey] = []
    for i in range(n):
        for d in REVISIT_DELAYS:
            for s in (0, 1):
                keys.append((i, d, s, "branch_hit"))
    for d in REVISIT_DELAYS:
        for s in (0, 1):
            for mode in revisit_world.MODES:
                if mode != "branch_hit":
                    keys.append((0, d, s, mode))
    return sorted(keys)


def _target_connected_keys() -> List[RevisitKey]:
    keys: List[RevisitKey] = []
    for d in REVISIT_DELAYS:
        for s in (0, 1):
            for mode in revisit_world.MODES:
                keys.append((0, d, s, mode))
    return sorted(keys)


def _target_memory_keys(memory_seed: int) -> List[MemoryKey]:
    keys: List[MemoryKey] = []
    for d in MEMORY_DELAYS:
        for order in (0, 1):
            for goal in (0, 1):
                for mode in memory_world.MODES:
                    keys.append((int(memory_seed), d, order, goal, mode))
    return sorted(keys)


def select(
    root: Path | str,
    *,
    policies: Sequence[str] = DEFAULT_POLICIES,
    seed: int = DEFAULT_SEED,
    n: int = DEFAULT_N,
    memory_seed: int = DEFAULT_MEMORY_SEED,
) -> List[SelectedCase]:
    """Select and validate archived J500 cases across connected, offline, and memory.

    Returns a deterministically sorted list of
    ``(policy, family, key_tuple, world, saved_actions_tuple)`` sorted by
    ``(policy, family, key_tuple)``.
    """
    if not isinstance(n, int) or isinstance(n, bool) or n <= 0:
        raise ValueError(f"n must be a positive integer, got {n!r}")
    policy_list = tuple(str(p) for p in policies)
    if not policy_list or len(set(policy_list)) != len(policy_list):
        raise ValueError(f"policies must be non-empty and unique, got {policies!r}")

    root_path = Path(root)
    allowed_policies = frozenset(policy_list)

    offline_keys = _target_offline_keys(n)
    connected_keys = _target_connected_keys()
    memory_keys = _target_memory_keys(memory_seed)

    offline_index = _parse_revisit_archive(
        root_path,
        "offline",
        allowed_policies,
        frozenset(offline_keys),
        require_source=OFFLINE_SOURCE,
    )
    connected_index = _parse_revisit_archive(
        root_path,
        "connected",
        allowed_policies,
        frozenset(connected_keys), expected_variant="feedback",
    )
    memory_index = _parse_memory_archive(
        root_path,
        allowed_policies,
        frozenset(memory_keys), expected_variant="aligned",
    )

    revisit_worlds: Dict[RevisitKey, Any] = {}
    for key, world in revisit_world.cases(int(seed), int(n), delays=REVISIT_DELAYS):
        revisit_worlds[key] = world

    memory_worlds: Dict[MemoryKey, Any] = {
        key: memory_world.make_world(*key) for key in memory_keys
    }

    selected: List[SelectedCase] = []
    for policy in sorted(policy_list):
        for key in connected_keys:
            actions = connected_index.get((policy, key))
            if actions is None:
                raise ValueError(
                    f"Missing connected entry for policy={policy!r}, key={key!r}"
                )
            selected.append((policy, "connected", key, revisit_worlds[key], actions))

        for key in memory_keys:
            actions = memory_index.get((policy, key))
            if actions is None:
                raise ValueError(
                    f"Missing memory entry for policy={policy!r}, key={key!r}"
                )
            selected.append((policy, "memory", key, memory_worlds[key], actions))

        for key in offline_keys:
            actions = offline_index.get((policy, key))
            if actions is None:
                raise ValueError(
                    f"Missing offline entry for policy={policy!r}, key={key!r}"
                )
            world = replace(revisit_worlds[key], memory=None)
            selected.append((policy, "offline", key, world, actions))

    selected.sort(key=lambda item: (item[0], item[1], item[2]))
    return selected
