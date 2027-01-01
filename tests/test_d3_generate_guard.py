"""D3 generation admission: real CLI and planted data only, no donor or GPU."""
import json
from unittest.mock import Mock

import pytest

from experiments import d3_multistep_screen as screen


MODEL = "Qwen3-8B"
VERSION = ["--protocol", "v2.3", "--model", MODEL]


def read(path):
    return json.loads(path.read_bytes())


def change(path, **fields):
    path.write_text(json.dumps(dict(read(path), **fields)))


@pytest.fixture
def stage(tmp_path, monkeypatch):
    directory = tmp_path / "transport"
    manifest = tmp_path / "manifest"
    manifest.write_text("a" * 64 + "  model.safetensors\n")
    monkeypatch.setenv("D3_REGISTRY", str(tmp_path / "registry"))
    assert screen.main(["--mode", "transport", *VERSION, "--manifest", str(manifest),
                        "--output", str(directory)]) == 0
    (directory / "disjoint-review.json").write_text(json.dumps(dict(
        reviewer="planted", evidence="fixture", disjoint=True, disjoint_sha256=screen.DISJOINT_SHA,
        freeze_sha256=screen.sha(directory / "freeze.json"))))
    (directory / "smoke.json").write_text(json.dumps(dict(
        freeze_sha256=screen.sha(directory / "freeze.json"),
        summary={d: dict(n=12, readable=8) for d in screen.DOMAINS})))
    return directory


def generate(stage, split, output="run", *options):
    root = stage.parent
    args = ["--mode", "generate", *VERSION, "--root", str(root), "--manifest", str(root / "manifest"),
            "--prompts", str(stage / f"prompts-{split}.json"), "--output", str(root / output),
            "--split", split, "--freeze-record", str(stage / "freeze.json")]
    if split == "held":
        args += ["--dev-scores", str(root / "score/scores.json")]
    return screen.main([*args, *options])


def score(stage, behavior="perfect"):
    freeze = stage / "freeze.json"
    before = freeze.read_bytes()
    jobs = [job for job in screen.build_jobs(screen.d3_rule_v23.SEED, "v2.3") if job.split == "dev"]
    replies = screen.run_scripted(jobs, behavior)
    for job, reply in zip(jobs, replies):
        reply.update(model=MODEL, freeze_sha256=screen.sha(freeze),
                     prompt_sha256=screen.prompt_digest(job.prompt + job.prefix))
    path = stage.parent / "planted.json"
    path.write_text(json.dumps(replies))
    assert screen.main(["--mode", "score", *VERSION, "--freeze-record", str(freeze), "--replies", str(path),
                        "--eval", str(stage / "eval.json"), "--output", str(stage.parent / "score")]) == 0
    assert freeze.read_bytes() == before


def journal(stage, split, output="run"):
    return stage.parent / output / "journals" / f"{split}-v2.3-{MODEL}-{screen.d3_rule_v23.SEED}.jsonl"


def records(stage):
    return [json.loads(line) for line in (stage.parent / "registry").read_text().splitlines()]


def stub(rows, model, root, manifest, cap, limit, path, **kwargs):
    assert records(root / "transport")[-1]["status"] in ("started", "resumed")
    return screen.generate_replies(rows, model, path, lambda p: {"freeze_sha256": kwargs["freeze_sha"]})


@pytest.mark.parametrize("fault, message", [
    ("byte", "prompt file sha256"), ("seed", "seed mismatch"), ("protocol", "protocol mismatch"),
    ("prefix", "assistant prefix"), ("parser", "screen/parser"), ("manifest", "weights/manifest"),
    ("missing", "admission.json"), ("failed", "dev gate"), ("other", "dev donor"),
    ("old", "protocol mismatch"), ("score", "admission does not match"), ("gate", "dev gate"),
    ("freeze", "freeze mismatch"), ("existing", "journal already exists"), ("journal", "derived journal"),
    ("split", "does not match --split"), ("resume", "no interrupted held start"),
    ("staged", "assistant prefix"), ("receipt", "admission does not match"),
    ("no_scores", "scores.json"), ("donor", "donor mismatch"),
])
def test_refuses_before_model_or_journal(stage, fault, message, monkeypatch, capsys):
    run = Mock(side_effect=AssertionError("model runner reached"))
    monkeypatch.setattr(screen, "run_qwen", run)
    split = "dev" if fault in ("byte", "seed", "protocol", "prefix", "parser", "manifest", "split") else "held"
    if split == "held" and fault != "missing":
        score(stage, "broken" if fault == "failed" else "perfect")
    path = journal(stage, split)
    scores = stage.parent / "score/scores.json"
    freeze = stage / "freeze.json"
    extra = []
    if fault == "byte":
        file = stage / "prompts-held.json"  # even the other split is bound
        file.write_bytes(file.read_bytes() + b" ")
    elif fault == "seed":
        change(stage / "transport.json", seed=1)
    elif fault == "protocol":
        change(freeze, protocol="v2.2")
    elif fault == "prefix":
        original = screen.answer_prefix
        monkeypatch.setattr(screen, "answer_prefix", lambda p, d: original(p, d) + " ")
    elif fault == "parser":
        change(freeze, code_sha256={})
    elif fault == "manifest":
        (stage.parent / "manifest").write_text("b" * 64 + "  model.safetensors\n")
    elif fault == "other":
        change(scores, donor="other")
    elif fault == "staged":
        file = stage / "prompts-held.json"
        rows = read(file)
        rows[0]["prefix"] += " "
        file.write_text(json.dumps(rows))
    elif fault == "receipt":
        change(stage / "admission.json", dev_reached=False)
    elif fault == "no_scores":
        extra = ["--dev-scores", str(stage / "missing-scores.json")]
    elif fault == "donor":
        extra = ["--model", "Qwen3-4B-Instruct-2507"]
    elif fault == "old":
        change(scores, protocol="v2.2", d3=dict(read(scores)["d3"], protocol="v2.2"))
    elif fault == "score":
        scores.write_bytes(scores.read_bytes() + b" ")
    elif fault == "gate":
        arms = read(scores)["arms"]
        arms["free"]["chains"]["dev"]["gate_passed"] = False
        change(scores, arms=arms)
    elif fault == "freeze":
        freeze.write_bytes(freeze.read_bytes() + b" ")
    elif fault == "existing":
        path.parent.mkdir(parents=True)
        path.write_bytes(b"torn")
    elif fault == "journal":
        extra = ["--journal", str(stage.parent / "other.jsonl")]
    elif fault == "split":
        extra = ["--split", "held"]
    elif fault == "resume":
        extra = ["--resume-held"]
    assert generate(stage, split, "run", *extra) == 2
    assert message in capsys.readouterr().err
    run.assert_not_called()
    assert {p: p.read_bytes() for p in stage.parent.rglob("*.jsonl")} == ({path: b"torn"} if fault == "existing" else {})
    registry = stage.parent / "registry"
    assert not registry.exists() or not registry.read_bytes()


def test_lifecycle_and_cross_output_registry(stage, monkeypatch):
    run = Mock(side_effect=stub)
    monkeypatch.setattr(screen, "run_qwen", run)
    assert not (stage / "admission.json").exists()
    assert generate(stage, "dev", "dev1") == 0
    assert generate(stage, "dev", "dev2") == 2
    assert generate(stage, "dev", "dev2", "--allow-dev-rerun") == 0
    assert records(stage)[-1]["allow_dev_rerun"]
    score(stage)
    assert generate(stage, "held", "run", "--journal", str(journal(stage, "held"))) == 0
    assert generate(stage, "held", "elsewhere") == 2
    assert generate(stage, "held", "elsewhere", "--resume-held") == 2
    assert run.call_count == 3 and not (stage.parent / "elsewhere").exists()
    events = records(stage)
    assert [r["status"] for r in events] == ["started", "done"] * 3
    assert events[0]["admission_sha256"] is None
    assert events[-1]["admission_sha256"] == screen.sha(stage / "admission.json")
    assert events[-1]["line_count"] == len(journal(stage, "held").read_text().splitlines())


@pytest.mark.parametrize("output", ["run", "fresh"])
def test_interrupted_dev_requires_rerun_flag(stage, monkeypatch, capsys, output):
    run = Mock(side_effect=RuntimeError("interrupted"))
    monkeypatch.setattr(screen, "run_qwen", run)
    with pytest.raises(RuntimeError, match="interrupted"):
        generate(stage, "dev")
    before = records(stage)
    assert [r["status"] for r in before] == ["started"]

    run.side_effect = stub
    assert generate(stage, "dev", output) == 2
    assert "--allow-dev-rerun" in capsys.readouterr().err
    run.assert_called_once()
    assert records(stage) == before
    assert not journal(stage, "dev", output).exists()

    assert generate(stage, "dev", output, "--allow-dev-rerun") == 0
    assert [(r["status"], r["allow_dev_rerun"]) for r in records(stage)] == [
        ("started", False), ("started", True), ("done", True)]


def test_resume_only_original_interrupted_start(stage, monkeypatch):
    score(stage)

    def stop(rows, *args, **kwargs):
        stub(rows[:1], *args, **kwargs)
        raise RuntimeError("interrupted")

    monkeypatch.setattr(screen, "run_qwen", stop)
    with pytest.raises(RuntimeError, match="interrupted"):
        generate(stage, "held")
    before = journal(stage, "held").read_bytes()
    assert generate(stage, "held", "elsewhere", "--resume-held") == 2
    assert generate(stage, "held") == 2
    assert journal(stage, "held").read_bytes() == before
    monkeypatch.setattr(screen, "run_qwen", stub)
    assert generate(stage, "held", "run", "--resume-held") == 0
    assert [r["status"] for r in records(stage)] == ["started", "resumed", "done"]
    assert journal(stage, "held").read_bytes().startswith(before)
    assert len(screen.load_journal(journal(stage, "held"))) == len(read(stage / "prompts-held.json"))


def test_legacy_and_required_freeze(stage, monkeypatch, capsys):
    run = Mock(return_value=[])
    monkeypatch.setattr(screen, "run_qwen", run)
    args = ["--mode", "generate", "--model", MODEL, "--root", ".", "--manifest", "unused",
            "--prompts", str(stage / "prompts-dev.json"), "--output", str(stage.parent / "out")]
    assert screen.main([*args, "--protocol", "v2.3", "--split", "dev"]) == 2
    run.assert_not_called()
    assert not (stage.parent / "out").exists()
    assert screen.main([*args, "--protocol", "v2"]) == 0
    run.assert_called_once()
    assert "legacy v2.2: no freeze record" in capsys.readouterr().out
