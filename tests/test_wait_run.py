from experiments import memory_fit, wait_run, wait_score


def test_dev_wait_end_to_end(tmp_path):
    policies = {"rotated_2901": memory_fit.init_memory_params(1402)}
    root = tmp_path / "dev"
    report = wait_run.run(policies, root, seed=1402, n=1)
    assert report["all_ok"] and report["passed_episodes"] == 16
    score = wait_score.score_directory(root, seed=1402, n=1, policies=tuple(policies))
    assert score["prerequisites"]["passed"]
