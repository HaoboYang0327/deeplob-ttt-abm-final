"""Frozen seed-1337 command runner and Roihu Slurm dependency graph.

Only orchestration lives here. Training and sequential TTT retain their existing
implementations; independent experimental arms use separate GPU jobs.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import shlex
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/final_seed1337.json"
DEFAULT_OUT = str(ROOT / "new_results/seed_1337")
DEFAULT_DATA = str(ROOT / "data/results")
TARGETS = {
    "S1_BN": "bn_affine",
    "S2_BN_HEADS": "bn_aux_heads",
    "S3_BN_INC_HEADS": "bn_inception_aux_heads",
}


def job_graph():
    """Return 4 training and 15 evaluation jobs, plus one final audit."""
    jobs = [("train_r0", "train", "r0", "", [])]
    eval_keys = []
    for regime in ("r1", "r2", "r3"):
        train_key = f"train_{regime}"
        jobs.append((train_key, "train", regime, "", ["train_r0"]))
        for method in ("E0", *TARGETS, "finetune"):
            key = f"infer_{regime}_{method}"
            deps = [train_key if method == "finetune" else "train_r0"]
            jobs.append((key, "infer", regime, method, deps))
            eval_keys.append(key)
    jobs.append(("summary", "summary", "r0", "", eval_keys))
    return jobs


def stage_command(stage, regime, method, data_root, out_root, device="cuda:0"):
    config = json.loads(CONFIG.read_text())
    baseline = out_root / "R0_baseline_vnext"
    if stage == "train":
        out = baseline if regime == "r0" else out_root / f"R{regime[1]}_finetune_vnext"
        cmd = [sys.executable, "-m", "scripts.final_seed1337_exec", "scripts.train_abm_multisignal",
               "--abm-root", str(data_root), "--split-dir", f"test_{regime}",
               "--out-dir", str(out), "--device", device, *config["train_args"]]
        if regime != "r0":
            cmd += ["--resume", str(baseline / "checkpoints/best_checkpoint.pt")]
        return cmd, out
    if stage == "infer":
        model_dir = baseline
        mode, target = "plain", "bn_affine"
        if method == "E0":
            out = out_root / "R0_zeroshot_vnext" / regime / "E0"
        elif method == "finetune":
            model_dir = out_root / f"R{regime[1]}_finetune_vnext"
            out = model_dir / f"E{int(regime[1])+1}"
        else:
            target = TARGETS[method]
            mode = "ttt"
            out = out_root / f"R{regime[1]}_ttt_vnext" / method
        cmd = [sys.executable, "-m", "scripts.final_seed1337_exec", "scripts.infer_abm_multisignal_ttt",
               "--abm-root", str(data_root), "--split-dir", f"test_{regime}",
               "--out-dir", str(out), "--device", device, "--mode", mode,
               "--adapt-target", target,
               "--checkpoint", str(model_dir / "checkpoints/best_checkpoint.pt"),
               "--aux-gen", str(model_dir / "multisignal_aux_gen.pkl"),
               *config["infer_args"]]
        return cmd, out
    return [sys.executable, "-m", "scripts.summarize_abm_results",
            "--out-root", str(out_root)], out_root / "summary"


def run_stage(args):
    cmd, out = stage_command(args.stage, args.regime, args.method,
                             Path(args.data_root), Path(args.out_root), args.device)
    print(shlex.join(cmd), flush=True)
    if args.dry_run:
        return 0
    out.mkdir(parents=True, exist_ok=True)
    revision_file = ROOT / ".source_commit"
    revision = (revision_file.read_text().strip() if revision_file.is_file() else
                subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip())
    provenance = {
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "hostname": platform.node(),
        "python_version": platform.python_version(),
        "source_commit": revision,
        "config_sha256": hashlib.sha256(CONFIG.read_bytes()).hexdigest(),
        "config": json.loads(CONFIG.read_text()),
        "command": cmd,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "execution_kind": ("local_cpu_orchestration"
                           if args.stage == "summary" and not os.environ.get("SLURM_JOB_ID")
                           else "slurm"),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    }
    provenance_path = out / "execution.json"
    provenance_path.write_text(json.dumps(provenance, indent=2) + "\n")
    result = subprocess.run(cmd, cwd=ROOT)
    provenance.update(finished_utc=datetime.now(timezone.utc).isoformat(),
                      exit_code=result.returncode)
    provenance_path.write_text(json.dumps(provenance, indent=2) + "\n")
    if result.returncode or args.stage != "summary":
        return result.returncode
    comparison = subprocess.run([
        sys.executable, "-m", "scripts.compare_final_seed1337",
        "--reference-root", str(ROOT / "reference/seed_1337"),
        "--candidate-root", args.out_root,
        "--output", str(out / "reproduction_comparison.json"),
    ], cwd=ROOT)
    provenance["comparison_exit_code"] = comparison.returncode
    provenance_path.write_text(json.dumps(provenance, indent=2) + "\n")
    return comparison.returncode


def submit(args):
    out = Path(args.out_root)
    job_ids = {}
    records = []
    if not args.dry_run:
        out.mkdir(parents=True, exist_ok=True)
        if (out / "submitted_jobs.json").exists():
            raise SystemExit("This output already has a submission manifest; use a fresh --out-root.")
        (out / "logs").mkdir(exist_ok=True)
    for key, stage, regime, method, dependencies in job_graph():
        if stage == "summary":
            continue  # Aggregate completed JSON on CPU.
        cmd = ["sbatch", "--parsable", "--account=project_2022841",
               "--partition=gpumedium", "--nodes=1", "--ntasks=1",
               "--cpus-per-task=72", "--gres=gpu:gh200:1", "--time=36:00:00",
               f"--job-name=abm-final-{key}",
               f"--output={out}/logs/{key}_%j.out", f"--error={out}/logs/{key}_%j.err",
               "--kill-on-invalid-dep=yes", f"--export=ALL,PROJECT_ROOT={ROOT}"]
        if dependencies:
            cmd.append("--dependency=afterok:" + ":".join(job_ids[d] for d in dependencies))
        cmd += [str(ROOT / "roihu/job.slurm"), stage, "--regime", regime,
                "--data-root", args.data_root, "--out-root", args.out_root]
        if method:
            cmd += ["--method", method]
        print(shlex.join(cmd), flush=True)
        job_id = f"dry_{key}" if args.dry_run else subprocess.check_output(cmd, cwd=ROOT, text=True).strip().split(";")[0]
        job_ids[key] = job_id
        records.append({"key": key, "job_id": job_id, "dependencies": dependencies, "command": cmd})
        if not args.dry_run:
            (out / "submitted_jobs.json").write_text(json.dumps(records, indent=2) + "\n")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["submit", "train", "infer", "summary"])
    parser.add_argument("--regime", choices=["r0", "r1", "r2", "r3"], default="r0")
    parser.add_argument("--method", choices=["E0", *TARGETS, "finetune"], default="E0")
    parser.add_argument("--data-root", default=DEFAULT_DATA)
    parser.add_argument("--out-root", default=DEFAULT_OUT)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    return submit(args) if args.stage == "submit" else run_stage(args)


if __name__ == "__main__":
    raise SystemExit(main())
