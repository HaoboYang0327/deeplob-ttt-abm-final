"""Protect the fixed protocol and dependency graph used for the final rerun."""

from pathlib import Path

from scripts.final_seed1337 import job_graph, stage_command
from scripts.train_abm_multisignal import build_arg_parser as train_parser
from scripts.infer_abm_multisignal_ttt import build_arg_parser as infer_parser


def test_dependency_graph_preserves_baseline_and_supervised_upper_bounds():
    jobs = job_graph()
    seen = set()
    for key, _, _, _, dependencies in jobs:
        assert set(dependencies) <= seen
        seen.add(key)
    assert len(seen) == 20
    assert jobs[0] == ("train_r0", "train", "r0", "", [])
    assert len(jobs[-1][-1]) == 15
    for key, stage, regime, method, dependencies in jobs:
        if stage == "infer":
            assert dependencies == [f"train_{regime}" if method == "finetune" else "train_r0"]


def test_commands_parse_and_explicitly_lock_nondefault_historical_settings(tmp_path):
    data = Path("/dataset")
    for _, stage, regime, method, _ in job_graph():
        cmd, out = stage_command(stage, regime, method, data, tmp_path)
        if stage == "train":
            args = train_parser().parse_args(cmd[4:])
            assert args.seed == 1337
            assert args.pressure_persistence_threshold == 0.03
            assert args.batch_size == 64
            assert args.task_bundle == "legacy_vnext"
            assert bool(args.resume) == (regime != "r0")
        elif stage == "infer":
            args = infer_parser().parse_args(cmd[4:])
            assert args.quantile_p == 0.99
            assert args.candidate_buffer_size == 10
            assert args.batch_size == 1
            assert not args.reset_on_episode_boundary
            assert args.gate_mode == "legacy"
            assert args.task_bundle == "legacy_vnext"
            assert args.mode == ("ttt" if method.startswith("S") else "plain")
        assert out.is_relative_to(tmp_path)


def test_precision_guard_disables_tf32_from_an_enabled_state():
    import torch
    from scripts.final_seed1337_exec import configure_precision
    old_cudnn = torch.backends.cudnn.allow_tf32
    old_precision = torch.get_float32_matmul_precision()
    try:
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
        observed = configure_precision()
        assert observed["cuda_matmul_allow_tf32"] is False
        assert observed["cudnn_allow_tf32"] is False
        assert observed["float32_matmul_precision"] == "highest"
    finally:
        torch.set_float32_matmul_precision(old_precision)
        torch.backends.cudnn.allow_tf32 = old_cudnn
