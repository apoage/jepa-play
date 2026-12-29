from itertools import product
import json

import pytest

from experiments.single_score import evaluate, MODES


def test_schedules_are_separate_and_missing_rows_rejected(tmp_path):
    for arm in ("dual", "mixed", "pulse"):
        folder = tmp_path / arm
        panel = folder / "panel"
        replay = panel / "j695_replay"
        replay.mkdir(parents=True)
        (panel / "panel_summary.json").write_text(json.dumps(
            dict(digest_sha256=arm, digest_stable=True)))
        with (folder / "rows.jsonl").open("w") as rows, (replay / "episodes.jsonl").open("w") as ordinary:
            for d, o, g, mode in product((1, 3), (0, 1), (0, 1), MODES):
                r = dict(policy="rotated_2902", seed=11, delay=d, order=o, goal=g, mode=mode,
                         reads=int(mode in ("clean", "absent", "conflict", "spoof")),
                         invalid=0, unsupported_answer=False, actions=[1, 1, 1],
                         success=True, terminated_by="ABSTAIN")
                for timing in ("early", "late", "never"):
                    record = dict(r, goal_timing=timing, checkpoint_sha256=arm)
                    if timing == "never":
                        record["reads"] = 0
                    print(json.dumps(record), file=ordinary)
                for schedule, relation in product(("pulse", "sustained", "erased"), ("retain", "revise")):
                    if schedule == "erased" and relation == "retain":
                        continue
                    record = dict(r, schedule=schedule, relation=relation)
                    if arm == "mixed" and schedule == "sustained" and relation == "revise" and mode == "clean":
                        record.update(success=False, reads=0, terminated_by="TIMEOUT", error_reason="timeout")
                    print(json.dumps(record), file=rows)
    result = evaluate(tmp_path, [11])
    assert not result["passed"]
    assert result["mixed"]["hazards"] == result["mixed"]["lost"] == 8
    assert result["mixed"]["panels"]["pulse"]["total"] == 14
    assert result["mixed"]["panels"]["sustained"]["total"] == 12
    (folder / "rows.jsonl").write_text("")
    with pytest.raises(ValueError, match="Incomplete"):
        evaluate(tmp_path, [11])
