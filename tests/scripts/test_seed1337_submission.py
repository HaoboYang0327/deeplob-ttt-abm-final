"""Keep CPU aggregation outside the numerical GPU dependency graph."""
from types import SimpleNamespace
from scripts.final_seed1337 import submit


def test_submit_allocates_nineteen_numerical_jobs_only(tmp_path, capsys):
    args = SimpleNamespace(out_root=str(tmp_path / "fresh"), data_root="/dataset", dry_run=True)
    assert submit(args) == 0
    commands = capsys.readouterr().out.splitlines()
    assert len(commands) == 19
    assert all("--gres=gpu:gh200:1" in command for command in commands)
    assert all("--export=ALL,PROJECT_ROOT=" in command for command in commands)
    assert all("summary" not in command for command in commands)
    assert sum(" train " in command for command in commands) == 4
    assert sum(" infer " in command for command in commands) == 15
