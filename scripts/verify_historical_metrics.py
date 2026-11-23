"""Verify the packaged historical Accuracy/F1 without model weights.

No model/checkpoint loading, training, inference, feature construction or full
window construction. The four unmodified 8052703 data/metric modules are required.
This checks consistency with the published protocol; it cannot attest the unknown
historical execution commit or recover the missing trained model weights.

Run ``uv run python -m scripts.verify_historical_metrics`` from this package.
All inputs default to this package, independently of the working directory.
The complete JSON report is printed to stdout; --output also saves a new file.
"""
from __future__ import annotations

import argparse
import codecs
from datetime import datetime, timezone
import gzip
import hashlib
import importlib
import json
import math
from pathlib import Path
import resource
import socket
import sys
import time

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT = "805270305b5d9f2663a48fab64b3d22c5345443e"
SOURCES = {
    "src/data/abm_dataset.py": "c07414154745ac57759006f613ee3a64a7fd8034533599ac5d33114200e953a3",
    "src/data/mars_dataset.py": "f3b417aacdc1004bd3f2e1fd3ef7ab6c47ea76a97e5dc7ebebb630108ce3e3e7",
    "src/data/preprocessing.py": "37c570f2bad32ecee00778b546a7e7b6c18f28692c0b93e8b6eaf20250ae77a7",
    "src/training/metrics.py": "0f0a47607ade3bf68b9bd7073b1dd0736cad5f88778b806b6e81aca5e32dd474",
}
RECOVERY_INDEX_SHA = "5e8c966007feb7ece0dedb0c4b0e6dcd7765d0d2c7e75855dbdda70d158a8584"
DATA_MANIFEST_SHA = "ff81ddc2371750c3c7f03263be118d9cf3ac8c73f02e136d7ad4cd5c3bf8d653"
DATA_COMMIT = "b547f508834860259e7ee29aced481da05e2a904"
EPISODES = [f"episode_{n:03d}" for n in range(70, 80)]
COUNTS = {"r1": 33158, "r2": 26982, "r3": 68632}
TOLERANCE = 1e-12


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def require(value, message):
    if not value:
        raise ValueError(message)


def reject_constant(value):
    raise ValueError(f"Nonstandard JSON constant: {value}")


class ArrayReader:
    """Strict streaming JSON-array reader; hash decompressed original bytes."""

    def __init__(self, handle):
        self.handle = handle
        self.buffer, self.pos, self.eof = "", 0, False
        self.decoder = json.JSONDecoder(parse_constant=reject_constant)
        self.utf8 = codecs.getincrementaldecoder("utf-8")()
        self.digest, self.bytes = hashlib.sha256(), 0

    def more(self):
        raw = self.handle.read(65536)
        self.digest.update(raw)
        self.bytes += len(raw)
        self.eof = not raw
        self.buffer = self.buffer[self.pos:] + self.utf8.decode(raw, final=self.eof)
        self.pos = 0

    def peek(self):
        while True:
            while self.pos < len(self.buffer) and self.buffer[self.pos] in " \r\n\t":
                self.pos += 1
            if self.pos < len(self.buffer):
                return self.buffer[self.pos]
            if self.eof:
                return ""
            self.more()

    def records(self):
        require(self.peek() == "[", "Expected raw JSON array")
        self.pos += 1
        if self.peek() == "]":
            self.pos += 1
        else:
            while True:
                require(self.peek() not in ("", "]"), "Truncated array or trailing comma")
                while True:
                    try:
                        row, end = self.decoder.raw_decode(self.buffer, self.pos)
                        self.pos = end
                        break
                    except json.JSONDecodeError:
                        if self.eof:
                            raise
                        self.more()
                yield row
                delimiter = self.peek()
                if delimiter == "]":
                    self.pos += 1
                    break
                require(delimiter == ",", "Expected comma or closing bracket")
                self.pos += 1
        require(not self.peek(), "Trailing bytes after JSON array")


def load_verified(path: Path, row: dict):
    require(path.is_file() and not path.is_symlink(), f"Missing/nonregular input: {path}")
    raw = path.read_bytes()
    require(len(raw) == row["bytes"] and hashlib.sha256(raw).hexdigest() == row["sha256"],
            f"Historical bytes mismatch: {path}")
    return json.loads(raw, parse_constant=reject_constant)


def run(args, report):
    import numpy as np
    import pandas as pd
    import pyarrow
    import pyarrow.parquet as pq
    import sklearn

    root = args.source_root.resolve()
    for relative, expected in SOURCES.items():
        require(sha(root / relative) == expected, f"Source is not exact 8052703: {relative}")
    sys.path.insert(0, str(root))
    pre = importlib.import_module("src.data.preprocessing")
    abm = importlib.import_module("src.data.abm_dataset")
    mars = importlib.import_module("src.data.mars_dataset")
    metric = importlib.import_module("src.training.metrics")
    for module, relative in ((pre, "src/data/preprocessing.py"),
                             (abm, "src/data/abm_dataset.py"),
                             (mars, "src/data/mars_dataset.py"),
                             (metric, "src/training/metrics.py")):
        require(Path(module.__file__).resolve() == root / relative, "Imported source root mismatch")
    require(pre._compute_tau(50) == 0.232, "Published H50 threshold changed")
    report["source_files"] = [{"path": p, "sha256": s} for p, s in SOURCES.items()]
    report["versions"] = {"numpy": np.__version__, "pandas": pd.__version__,
                          "pyarrow": pyarrow.__version__, "sklearn": sklearn.__version__}

    recovery_path = args.recovery_manifest or args.historical_root / "recovery_manifest.json"
    if not recovery_path.is_file():
        recovery_path = args.historical_root / "provenance/recovery_manifest.json"
    recovery = json.loads(recovery_path.read_text())
    require(recovery["source_publication_snapshot"] == SNAPSHOT and len(recovery["files"]) == 56,
            "Expected original 56-file recovered publication archive")
    index = sorted((r["path"], r["bytes"], r["sha256"]) for r in recovery["files"])
    require(hashlib.sha256(json.dumps(index, separators=(",", ":")).encode()).hexdigest()
            == RECOVERY_INDEX_SHA, "Recovered original file index changed")
    archived = {r["path"]: r for r in recovery["files"]}
    require(len(archived) == 56, "Duplicate historical manifest paths")
    require(sha(args.dataset_manifest) == DATA_MANIFEST_SHA, "Pinned data manifest changed")
    data = json.loads(args.dataset_manifest.read_text())
    require(data["source_commit"] == DATA_COMMIT and len(data["files"]) == 968,
            "Expected fixed 968-file dataset")
    data_rows = {r["path"]: r for r in data["files"]}
    results = args.historical_root / "results/seed_1337"
    metrics_paths = sorted(results.rglob("metrics.json"))
    expected_paths = {str(Path(r["path"]).relative_to("results/seed_1337"))
                      for r in recovery["files"] if r["path"].endswith("/metrics.json")}
    require({str(p.relative_to(results)) for p in metrics_paths} == expected_paths
            and len(metrics_paths) == 15, "Missing/extra historical evaluation metrics")

    class LabelsOnlyAbmDataset(abm.AbmDataset):
        """Retain original episode/sample indexing, replace only feature work."""

        def __getitem__(self, idx):
            raise RuntimeError("This audit never constructs windows or feature tensors")

        def _load_episode(self, episode_dir):
            relative = f"{self.split_dir.name}/{episode_dir.name}/lob.parquet"
            path = episode_dir / "lob.parquet"
            row = data_rows[relative]
            require(path.stat().st_size == row["bytes"] and sha(path) == row["sha256"],
                    f"Fixed dataset input mismatch: {relative}")
            # infer_tick_size uses only price columns from levels1/2; both
            # label and valid-top-of-book functions use only level1 prices.
            schema = pd.DataFrame(columns=pq.read_schema(path).names)
            cols = [pre.pick_level_col(schema, side, "price", level)
                    for level in (1, 2) for side in ("bid", "ask")]
            frame = pd.read_parquet(path, columns=cols)
            tick = pre.infer_tick_size(frame, depth=self.depth)
            labels = pre.compute_midprice_labels(frame, horizon=self.horizon, tick_size_raw=tick)
            valid = self._compute_valid_start_indices(len(frame), pre.compute_top_of_book_valid(frame))
            require(valid.size > 0, f"Unexpected empty historical episode: {relative}")
            self.audit.append({"path": relative, "sha256": row["sha256"], "bytes": row["bytes"],
                               "rows": len(frame), "tick_size_raw": tick,
                               "valid_windows": int(valid.size), "price_columns": cols})
            return mars._EpisodeRecord(episode_name=episode_dir.name, labels=labels,
                                       valid_start_indices=valid,
                                       feats=np.empty((0, 0), dtype=np.float32),
                                       micro_meta=np.empty((0, 0), dtype=np.float64))

    gold_by_regime = {}
    report["label_vectors"] = {}
    for regime in ("r1", "r2", "r3"):
        # Constructor preserves exact original AbmDataset episode ordering and
        # cumulative sample indexing, but its overridden episode loading omits
        # all unused features, OFI and micro_meta calculations.
        ds = LabelsOnlyAbmDataset.__new__(LabelsOnlyAbmDataset)
        ds.audit = []
        ds.__init__(str(args.data_root / f"test_{regime}"), episode_names=EPISODES,
                    depth=10, window=100, horizon=50, volume_scale_k=10.0,
                    drop_invalid_top_of_book=True, cache_dir=None)
        require([e.episode_name for e in ds._episodes] == EPISODES, "Episode order mismatch")
        gold = np.concatenate([e.labels[e.valid_start_indices + 99] for e in ds._episodes])
        require(len(gold) == len(ds) == COUNTS[regime], f"Historical window count mismatch: {regime}")
        require(np.isin(gold, [0, 1, 2]).all(), "Invalid reconstructed main label")
        gold_by_regime[regime] = gold
        report["label_vectors"][regime] = {
            "n_windows": len(gold), "counts": {str(c): int(np.sum(gold == c)) for c in range(3)},
            "sha256_int64_little_endian": hashlib.sha256(gold.astype("<i8").tobytes()).hexdigest(),
            "episodes": ds.audit}

    seen = set()
    for path in metrics_paths:
        relative = path.relative_to(args.historical_root).as_posix()
        metrics = load_verified(path, archived[relative])
        regime, experiment = metrics["regime"], metrics["experiment_id"]
        identity = (regime, experiment)
        require(identity not in seen, f"Duplicate evaluation identity: {identity}")
        seen.add(identity)
        require(regime in COUNTS and metrics["episodes"] == EPISODES
                and Path(metrics["split_dir"]).name == f"test_{regime}"
                and metrics["n_windows"] == COUNTS[regime]
                and metrics.get("reset_on_episode_boundary") is False
                and metrics.get("n_sequence_resets") == 0,
                f"Historical protocol mismatch: {relative}")
        expected_exps = {"E0", "S1_BN", "S2_BN_HEADS", "S3_BN_INC_HEADS", {"r1": "E2", "r2": "E3", "r3": "E4"}[regime]}
        require(experiment in expected_exps, f"Unexpected historical arm: {identity}")
        raw_name, stats_name = Path(metrics["results_path"]).name, Path(metrics["stats_path"]).name
        require(raw_name == f"ttt_results_{metrics['mode']}.json"
                and stats_name == f"ttt_stats_{metrics['mode']}.json", "Raw/stats routing mismatch")
        raw_path = path.parent / raw_name
        compressed = raw_path.with_suffix(raw_path.suffix + ".gz")
        candidates = [p for p in (compressed, raw_path) if p.is_file()]
        require(candidates and all(not p.is_symlink() for p in candidates),
                f"Missing/nonregular raw source: {raw_path}")
        actual_path = candidates[0]
        raw_row = archived[raw_path.relative_to(args.historical_root).as_posix()]
        stats_path = path.parent / stats_name
        stats = load_verified(stats_path, archived[stats_path.relative_to(args.historical_root).as_posix()])
        gold = gold_by_regime[regime]
        predictions = []
        opener = gzip.open if actual_path.suffix == ".gz" else open
        with opener(actual_path, "rb") as handle:
            reader = ArrayReader(handle)
            for index, item in enumerate(reader.records()):
                require(index < len(gold), f"Too many raw predictions: {relative}")
                require(isinstance(item, dict) and type(item.get("sample_idx")) is int
                        and item["sample_idx"] == index, f"Noncontiguous/ambiguous sample_idx at {relative}:{index}")
                prediction = item.get("prediction")
                require(type(prediction) is int and prediction in (0, 1, 2), "Invalid prediction")
                predictions.append(prediction)
            require(reader.bytes == raw_row["bytes"] and reader.digest.hexdigest() == raw_row["sha256"],
                    f"Raw bytes do not match publication LFS object: {relative}")
        # gzip -dk leaves both representations. Accept this only when the
        # decompressed original also has the pinned bytes and SHA256; never
        # silently choose between two different saved prediction streams.
        for other_path in candidates[1:]:
            require(other_path.stat().st_size == raw_row["bytes"]
                    and sha(other_path) == raw_row["sha256"],
                    f"Alternative raw representation differs: {other_path}")
        require(len(predictions) == len(gold) == stats["n_samples"], f"Prediction count mismatch: {relative}")
        counts = {str(c): predictions.count(c) for c in range(3)}
        require(all(type(v) is int and v >= 0 for v in stats["prediction_counts"].values())
                and set(stats["prediction_counts"]).issubset({"0", "1", "2"})
                and all(stats["prediction_counts"].get(c, 0) == n for c, n in counts.items()),
                f"Prediction histogram mismatch: {relative}")
        rebuilt = {"accuracy": metric.compute_accuracy(gold, predictions),
                   "macro_f1": metric.compute_macro_f1(gold, predictions)}
        confusion = np.zeros((3, 3), dtype=np.int64)
        np.add.at(confusion, (gold, np.asarray(predictions)), 1)
        comparisons = {name: {"reconstructed": rebuilt[name], "archived": metrics[name],
                              "absolute_delta": abs(rebuilt[name] - metrics[name]),
                              "bitwise_float_equal": rebuilt[name] == metrics[name],
                              "matches_roundoff_tolerance": math.isclose(rebuilt[name], metrics[name],
                                                                          abs_tol=TOLERANCE, rel_tol=TOLERANCE)}
                       for name in ("accuracy", "macro_f1")}
        report["evaluations"].append({"regime": regime, "experiment_id": experiment,
                                      "metrics_path": relative,
                                      "raw_path": actual_path.relative_to(args.historical_root).as_posix(),
                                      "verified_storage_representations": [p.relative_to(args.historical_root).as_posix()
                                                                           for p in candidates],
                                      "raw_original_bytes": reader.bytes,
                                      "raw_original_sha256": reader.digest.hexdigest(),
                                      "sample_idx_strictly_0_to_n_minus_1": True,
                                      "n_windows": len(gold), "prediction_counts": counts,
                                      "confusion_matrix_gold_rows_prediction_columns": confusion.tolist(),
                                      "metrics": comparisons})
    require(len(seen) == 15, "Evaluation matrix incomplete")
    report["reconstructed_main_metrics"] = 2 * len(report["evaluations"])
    report["prediction_records"] = sum(e["n_windows"] for e in report["evaluations"])
    require(report["prediction_records"] == 643860, "Unexpected prediction total")
    matches = [v["matches_roundoff_tolerance"] for e in report["evaluations"] for v in e["metrics"].values()]
    report["matching_main_metrics"] = sum(matches)
    report["bitwise_float_equal_main_metrics"] = sum(v["bitwise_float_equal"] for e in report["evaluations"] for v in e["metrics"].values())
    require(all(matches), "Reconstructed main metrics differ from archived metrics; do not alter labels or metrics")
    report["passed"] = True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, default=PACKAGE_ROOT,
                        help="Root containing the pinned src/ modules (default: this package).")
    parser.add_argument("--historical-root", type=Path, default=PACKAGE_ROOT,
                        help="Root containing results/seed_1337 (default: this package).")
    parser.add_argument("--data-root", type=Path, default=PACKAGE_ROOT / "data/results",
                        help="Fixed dataset root (default: package data/results).")
    parser.add_argument("--dataset-manifest", type=Path,
                        default=PACKAGE_ROOT / "reference/dataset/dataset_provenance.json",
                        help="Pinned dataset manifest (default: package reference/dataset).")
    parser.add_argument("--recovery-manifest", type=Path,
                        default=PACKAGE_ROOT / "provenance/recovery_manifest.json",
                        help="Original 56-file index (default: package provenance).")
    parser.add_argument("--output", type=Path,
                        help="Also save the JSON report; an existing file is never overwritten.")
    args = parser.parse_args()
    for name in ("source_root", "historical_root", "data_root", "dataset_manifest", "recovery_manifest"):
        setattr(args, name, getattr(args, name).resolve())
    if args.output is not None and args.output.exists():
        parser.error("--output already exists; choose a new path")
    start = time.perf_counter()
    report = {"schema_version": "historical-abm-main-metric-reconstruction/v1", "passed": False,
              "verified_utc": datetime.now(timezone.utc).isoformat(), "owner": "agent_4",
              "source_publication_snapshot": SNAPSHOT, "historical_execution_commit": None,
              "dataset_commit": DATA_COMMIT, "seed": 1337, "evaluations": [],
              "inputs": {name: str(getattr(args, name)) for name in
                         ("source_root", "historical_root", "data_root", "dataset_manifest", "recovery_manifest")},
              "protocol": {"window": 100, "horizon": 50, "tau": 0.232,
                           "depth_for_tick_inference": 10, "price_levels_actually_used": [1, 2],
                           "drop_invalid_top_of_book": True, "episodes": EPISODES,
                           "label_index": "valid_start_indices + window - 1",
                           "metric_absolute_and_relative_roundoff_tolerance": TOLERANCE},
              "execution": {"hostname": socket.gethostname(), "slurm_job_id": __import__("os").environ.get("SLURM_JOB_ID"),
                            "kind": "labels_only_saved_prediction_audit", "gpu_model_computation": False},
              "scope": "Consistency of pinned current dataset, publication protocol, original saved predictions and archived Accuracy/Macro F1; no weights used, no model execution, no execution-commit or historical-environment attestation.",
              "tool_sha256": sha(Path(__file__))}
    try:
        run(args, report)
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
    report["execution"].update(elapsed_seconds=time.perf_counter() - start,
                               maximum_resident_set_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    serialized = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as handle:
            handle.write(serialized)
    print(serialized, end="")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
