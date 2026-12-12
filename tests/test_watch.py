import subprocess

from tools.watch import run_checks, source_signature


def test_source_signature_tracks_only_bot_python_files(tmp_path):
    bot_dir = tmp_path / "bot"
    bot_dir.mkdir()
    source = bot_dir / "strategy.py"
    source.write_text("first", encoding="utf-8")
    before = source_signature(tmp_path)

    (tmp_path / ".env").write_text("private", encoding="utf-8")
    (tmp_path / "records").mkdir()
    (tmp_path / "records" / "round.jsonl").write_text("record", encoding="utf-8")
    assert source_signature(tmp_path) == before

    source.write_text("second", encoding="utf-8")
    assert source_signature(tmp_path) != before


def test_run_checks_runs_pytest_and_ruff(tmp_path):
    calls = []

    def successful_run(command, **kwargs):
        calls.append((command, kwargs))
        return subprocess.CompletedProcess(command, 0, "", "")

    assert run_checks(tmp_path, runner=successful_run)
    assert calls[0][0][1:] == ["-m", "pytest", "-q"]
    assert calls[1][0] == ["ruff", "check", "."]
    assert all(call[1]["cwd"] == tmp_path and call[1]["capture_output"] for call in calls)
    assert all(call[1]["timeout"] == 300 for call in calls)


def test_run_checks_rejects_failed_suite_and_still_runs_lint(tmp_path):
    calls = []

    def failing_tests(command, **_kwargs):
        calls.append(command)
        return subprocess.CompletedProcess(command, int(command[1] == "-m"), "", "failure")

    assert not run_checks(tmp_path, runner=failing_tests)
    assert len(calls) == 2
    assert calls[0][1:3] == ["-m", "pytest"]
    assert calls[1] == ["ruff", "check", "."]
