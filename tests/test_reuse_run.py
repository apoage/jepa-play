from experiments.reuse_run import SEEDS, decision


def test_reuse_gate_requires_joint_success_and_empty_write_safety():
    def panel():
        return {f"{arm}-{s}": {str(d): dict(won=list(range(n)), unsafe=0, wrong_writes=0)
                                for d in (1, 2, 3)}
                for s in SEEDS for arm, n in (("raw", 64), ("copy-raw", 64), ("erased", 40))}

    a, b, c = panel(), panel(), panel()
    assert decision(a, b, c)["passed"]
    b["raw-11"]["2"]["wrong_writes"] = 1
    a["raw-12"]["1"]["unsafe"] = 1
    a["raw-13"]["3"]["won"] = list(range(61))
    c["raw-11"]["3"]["won"].pop()
    verdict = decision(a, b, c)
    assert verdict["failed"] == ["11/2", "12/1", "13/3"]
    assert verdict["duplicate_failed"] == ["11/3"]
