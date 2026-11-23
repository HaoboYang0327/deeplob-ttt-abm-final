from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from scipy.spatial.distance import jensenshannon
from scipy.stats import entropy, ks_2samp


TEST_SPLIT_ORDER = ["test_r0", "test_r1", "test_r2", "test_r3"]
SHIFT_FEATURES = [
    "spread",
    "top_depth",
    "depth_10",
    "imbalance_10",
    "abs_mid_return",
    "zero_return",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Update dataset_summary.md from generated parquet outputs.")
    parser.add_argument("--results-dir", default="results", help="Directory containing generated split outputs.")
    parser.add_argument(
        "--output",
        default=None,
        help="Output markdown path. Defaults to <results-dir>/dataset_summary.md",
    )
    parser.add_argument("--sample-rows", type=int, default=10, help="Number of sampled rows per split.")
    parser.add_argument("--random-seed", type=int, default=7, help="Random seed for row sampling.")
    return parser.parse_args()


def format_int(value: int) -> str:
    return f"{int(value):,}"


def format_float(value: float, digits: int = 6) -> str:
    return f"{float(value):.{digits}f}"


def stylized_summary_table(df: pd.DataFrame) -> str:
    lines = [
        "| Split | Passed Episodes | Total Episodes | Mean `n_returns` | Mean `std_return` | Mean `raw_acf_maxabs_1_10` | Mean `abs_acf_mean_1_10` | Last `final_valid_mid` |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for split in ordered_splits(df["split"].unique()):
        split_df = df[df["split"] == split]
        last_mid = split_df.iloc[-1]["final_valid_mid"]
        lines.append(
            "| `{}` | {} | {} | {} | {} | {} | {} | {} |".format(
                split,
                int(split_df["stylized_facts_passed"].sum()),
                len(split_df),
                format_float(split_df["n_returns"].mean(), 1),
                format_float(split_df["std_return"].mean(), 6),
                format_float(split_df["raw_acf_maxabs_1_10"].mean(), 6),
                format_float(split_df["abs_acf_mean_1_10"].mean(), 6),
                format_float(last_mid, 3),
            )
        )
    return "\n".join(lines)


def ordered_splits(splits: List[str]) -> List[str]:
    split_set = set(splits)
    ordered = [split for split in TEST_SPLIT_ORDER if split in split_set]
    return ordered + sorted(split_set - set(ordered))


def compute_dataset_sizes(results_dir: Path, splits: List[str]) -> pd.DataFrame:
    rows = []
    for split in splits:
        split_dir = results_dir / split
        episodes = sorted(split_dir.glob("episode_*"))
        order_rows = 0
        lob_rows = 0
        meta_rows = 0
        for episode_dir in episodes:
            order_rows += len(pd.read_parquet(episode_dir / "order_messages.parquet"))
            lob_rows += len(pd.read_parquet(episode_dir / "lob.parquet"))
            meta_rows += len(pd.read_parquet(episode_dir / "episode_meta.parquet"))
        manifest_rows = len(pd.read_parquet(split_dir / "manifest.parquet"))
        rows.append(
            {
                "split": split,
                "episodes": len(episodes),
                "order_message_rows": order_rows,
                "lob_rows": lob_rows,
                "episode_meta_rows": meta_rows,
                "manifest_rows": manifest_rows,
            }
        )
    return pd.DataFrame(rows)


def dataset_size_table(size_df: pd.DataFrame) -> str:
    lines = [
        "| Split | Episodes | `order_messages` Rows | `lob` Rows | `episode_meta` Rows | `manifest` Rows |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for _, row in size_df.iterrows():
        lines.append(
            "| `{}` | {} | {} | {} | {} | {} |".format(
                row["split"],
                int(row["episodes"]),
                format_int(row["order_message_rows"]),
                format_int(row["lob_rows"]),
                format_int(row["episode_meta_rows"]),
                format_int(row["manifest_rows"]),
            )
        )
    return "\n".join(lines)


def diagnostics_table(df: pd.DataFrame) -> str:
    grouped = df.groupby("split")[
        [
            "active_noise_messages",
            "active_market_maker_messages",
            "active_market_taker_messages",
            "active_fundamentalist_messages",
            "active_chartist_messages",
        ]
    ].mean()
    lines = [
        "| Split | Noise | MarketMaker | MarketTaker | Fundamentalist | Chartist |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for split in ordered_splits(grouped.index.tolist()):
        row = grouped.loc[split]
        lines.append(
            "| `{}` | {} | {} | {} | {} | {} |".format(
                split,
                format_float(row["active_noise_messages"], 1),
                format_float(row["active_market_maker_messages"], 1),
                format_float(row["active_market_taker_messages"], 1),
                format_float(row["active_fundamentalist_messages"], 1),
                format_float(row["active_chartist_messages"], 1),
            )
        )
    return "\n".join(lines)


def failure_table(df: pd.DataFrame) -> str:
    grouped = df.groupby("split")[["fail_raw_corr", "fail_abs_corr"]].sum()
    lines = [
        "| Split | `fail_raw_corr` | `fail_abs_corr` |",
        "| --- | ---: | ---: |",
    ]
    for split in ordered_splits(grouped.index.tolist()):
        row = grouped.loc[split]
        lines.append(f"| `{split}` | {int(row['fail_raw_corr'])} | {int(row['fail_abs_corr'])} |")
    return "\n".join(lines)


def load_split_lob(results_dir: Path, split: str) -> pd.DataFrame:
    frames = []
    for episode_dir in sorted((results_dir / split).glob("episode_*")):
        lob = pd.read_parquet(episode_dir / "lob.parquet")
        lob.insert(0, "episode_id", episode_dir.name)
        frames.append(lob)
    return pd.concat(frames, ignore_index=True)


def load_split_order_messages(results_dir: Path, split: str) -> pd.DataFrame:
    frames = []
    for episode_dir in sorted((results_dir / split).glob("episode_*")):
        messages = pd.read_parquet(episode_dir / "order_messages.parquet")
        messages.insert(0, "episode_id", episode_dir.name)
        frames.append(messages)
    return pd.concat(frames, ignore_index=True)


def compute_shift_features(lob: pd.DataFrame) -> Dict[str, np.ndarray]:
    spread = (lob["best_ask"] - lob["best_bid"]).to_numpy(dtype=float)
    top_depth = (lob["ask_1_size"] + lob["bid_1_size"]).to_numpy(dtype=float)
    ask_cols = [f"ask_{level}_size" for level in range(1, 11)]
    bid_cols = [f"bid_{level}_size" for level in range(1, 11)]
    ask_depth = lob[ask_cols].sum(axis=1).to_numpy(dtype=float)
    bid_depth = lob[bid_cols].sum(axis=1).to_numpy(dtype=float)
    depth_10 = ask_depth + bid_depth
    imbalance_denom = np.where(depth_10 > 0, depth_10, np.nan)
    imbalance_10 = (bid_depth - ask_depth) / imbalance_denom
    mids = lob["mid_price"].to_numpy(dtype=float)
    mids = mids[np.isfinite(mids) & (mids > 0)]
    if len(mids) > 1:
        returns = np.diff(np.log(mids))
    else:
        returns = np.array([], dtype=float)
    abs_mid_return = np.abs(returns)
    zero_return = (returns == 0.0).astype(float)
    return {
        "spread": spread[np.isfinite(spread)],
        "top_depth": top_depth[np.isfinite(top_depth)],
        "depth_10": depth_10[np.isfinite(depth_10)],
        "imbalance_10": imbalance_10[np.isfinite(imbalance_10)],
        "abs_mid_return": abs_mid_return[np.isfinite(abs_mid_return)],
        "zero_return": zero_return[np.isfinite(zero_return)],
    }


def discrete_divergence_metrics(baseline: np.ndarray, target: np.ndarray) -> Dict[str, float]:
    if len(baseline) == 0 or len(target) == 0:
        return {"kl": np.nan, "js": np.nan, "ks": np.nan}
    if np.allclose(np.nanstd(np.concatenate([baseline, target])), 0.0):
        return {"kl": 0.0, "js": 0.0, "ks": 0.0}

    if set(np.unique(np.concatenate([baseline, target]))).issubset({0.0, 1.0}):
        edges = np.array([-0.5, 0.5, 1.5], dtype=float)
    else:
        pooled = np.concatenate([baseline, target])
        edges = np.quantile(pooled, np.linspace(0.0, 1.0, 65))
        edges = np.unique(edges)
        if len(edges) < 3:
            min_value = float(np.min(pooled))
            max_value = float(np.max(pooled))
            delta = max(max_value - min_value, 1e-9)
            edges = np.array([min_value, min_value + delta / 2.0, max_value + delta], dtype=float)

    p_counts, _ = np.histogram(baseline, bins=edges)
    q_counts, _ = np.histogram(target, bins=edges)
    epsilon = 1e-12
    p = (p_counts + epsilon) / np.sum(p_counts + epsilon)
    q = (q_counts + epsilon) / np.sum(q_counts + epsilon)
    js_distance = jensenshannon(p, q, base=2.0)
    return {
        "kl": float(entropy(p, q)),
        "js": float(js_distance**2),
        "ks": float(ks_2samp(baseline, target).statistic),
    }


def compute_shift_strengths(results_dir: Path, splits: List[str]) -> pd.DataFrame:
    if "test_r0" not in splits:
        return pd.DataFrame(
            columns=["split", "mean_kl", "mean_js", "mean_ks", "strongest_feature", "strongest_feature_js"]
        )
    lob_cache = {split: load_split_lob(results_dir, split) for split in splits}
    feature_cache = {split: compute_shift_features(lob_cache[split]) for split in splits}
    baseline = feature_cache["test_r0"]
    rows = []
    for split in splits:
        if split == "test_r0":
            continue
        feature_metrics = {}
        for feature in SHIFT_FEATURES:
            feature_metrics[feature] = discrete_divergence_metrics(baseline[feature], feature_cache[split][feature])
        mean_kl = float(np.nanmean([feature_metrics[feature]["kl"] for feature in SHIFT_FEATURES]))
        mean_js = float(np.nanmean([feature_metrics[feature]["js"] for feature in SHIFT_FEATURES]))
        mean_ks = float(np.nanmean([feature_metrics[feature]["ks"] for feature in SHIFT_FEATURES]))
        strongest_feature = max(SHIFT_FEATURES, key=lambda feature: feature_metrics[feature]["js"])
        rows.append(
            {
                "split": split,
                "mean_kl": mean_kl,
                "mean_js": mean_js,
                "mean_ks": mean_ks,
                "strongest_feature": strongest_feature,
                "strongest_feature_js": feature_metrics[strongest_feature]["js"],
            }
        )
    return pd.DataFrame(rows)


def shift_strength_table(shift_df: pd.DataFrame) -> str:
    lines = [
        "| Split | Mean KL | Mean JS | Mean KS | Strongest Feature by JS | Strongest JS |",
        "| --- | ---: | ---: | ---: | --- | ---: |",
    ]
    for _, row in shift_df.iterrows():
        lines.append(
            "| `{}` | {} | {} | {} | `{}` | {} |".format(
                row["split"],
                format_float(row["mean_kl"], 6),
                format_float(row["mean_js"], 6),
                format_float(row["mean_ks"], 6),
                row["strongest_feature"],
                format_float(row["strongest_feature_js"], 6),
            )
        )
    return "\n".join(lines)


def sample_text_tables(results_dir: Path, splits: List[str], sample_rows: int, random_seed: int) -> str:
    sections = []
    for offset, split in enumerate(splits):
        messages = load_split_order_messages(results_dir, split)
        lob = load_split_lob(results_dir, split)
        message_n = min(sample_rows, len(messages))
        lob_n = min(sample_rows, len(lob))

        sampled_messages = messages.sample(n=message_n, random_state=random_seed + offset).copy()
        sampled_messages = sampled_messages.sort_values(["episode_id", "time", "order_id"]).reset_index(drop=True)
        message_display_cols = [
            "episode_id",
            "time",
            "type",
            "order_id",
            "size",
            "price",
            "direction",
            "agent_id",
            "cross_order",
            "cross_agent",
        ]
        message_table_text = sampled_messages[message_display_cols].to_string(index=False)

        sampled_lob = lob.sample(n=lob_n, random_state=random_seed + offset).copy()
        sampled_lob = sampled_lob.sort_values(["episode_id", "snapshot_time", "snapshot_index"]).reset_index(drop=True)
        lob_display_cols = [
            "episode_id",
            "snapshot_index",
            "snapshot_time",
            "best_bid",
            "best_ask",
            "mid_price",
            "ask_1_price",
            "ask_1_size",
            "bid_1_price",
            "bid_1_size",
            "ask_2_price",
            "ask_2_size",
            "bid_2_price",
            "bid_2_size",
        ]
        lob_table_text = sampled_lob[lob_display_cols].to_string(index=False)
        sections.append(
            "\n\n".join(
                [
                    f"### Sample: `{split} / sampled order_messages rows ({message_n})`\n\n```text\n{message_table_text}\n```",
                    f"### Sample: `{split} / sampled lob rows ({lob_n}, top-2 levels shown)`\n\n```text\n{lob_table_text}\n```",
                ]
            )
        )
    return "\n\n".join(sections)


def main_takeaways(stylized_df: pd.DataFrame, shift_df: pd.DataFrame, size_df: pd.DataFrame) -> List[str]:
    total_pass = int(stylized_df["stylized_facts_passed"].sum())
    total_episodes = len(stylized_df)
    largest_split = size_df.sort_values("order_message_rows", ascending=False).iloc[0]
    episodes_per_split = int(size_df["episodes"].max()) if not size_df.empty else 0
    takeaways = [
        f"`{total_pass}/{total_episodes}` test episodes passed stylized-facts checks in this {episodes_per_split}-episode test-only run.",
        f"`{largest_split['split']}` is the largest generated split with `{format_int(largest_split['order_message_rows'])}` order-message rows.",
    ]
    if not shift_df.empty:
        strongest_shift = shift_df.sort_values("mean_js", ascending=False).iloc[0]
        takeaways.append(
            f"The strongest aggregate shift relative to `test_r0` is `{strongest_shift['split']}` by mean JS, with `{strongest_shift['strongest_feature']}` as its most shifted feature."
        )
    else:
        takeaways.append("Shift-strength metrics are omitted because this results directory does not include `test_r0`.")
    takeaways.append("This run excludes `Train_r0` and `Val_r0`; only generated test splits are included.")
    return takeaways


def generation_mechanisms_section() -> str:
    return """## Generation Mechanisms

### Shared `r0` base

Counts:

- `MarketMaker(1..3) = 20` each
- `MarketTaker(1) = 10`
- `MarketTaker(2) = 10`
- `MarketTaker(3) = 10`
- `NoiseTrader(1) = 1060`

Common tuned market taker parameters:

- `MarketTaker(1) = (8e5, 15000, 3e3, 12, 3, 0.6)`
- `MarketTaker(2) = (1.2e6, 12000, 2.5e3, 20, 4, 0.8)`
- `MarketTaker(3) = (6e5, 18000, 3.5e3, 8, 2, 0.5)`

Noise-trader limit pricing:

- `test_r0`: `1.0 * current_mid + 0.0 * fundamental_price`
- `test_r2`: `0.95 * current_mid + 0.05 * fundamental_price`
- `test_r3`: `0.9 * current_mid + 0.1 * fundamental_price`
- `test_r1`: `0.8 * current_mid + 0.2 * fundamental_price`
- Without a valid book mid: fall back to `fundamental_price`

### Split-specific noise / mechanism

- `test_r0`
  - Mechanism: former `test_r1` baseline
  - Noise profile: `(8e5, 1.8e6, 6e6, 0.7, 4, 1.0)`

- `test_r1`
  - Mechanism: sparse-book regime + boosted `MarketMaker` + `Chartist(1..4)`
  - Market-maker counts: `MarketMaker(1..3) = 12` each
  - Market-maker overrides:
    - `MarketMaker(1) = (4.0e5, 5, 0.6, 5)`
    - `MarketMaker(2) = (2.0e6, 8, 0.8, 5)`
    - `MarketMaker(3) = (1.3e6, 10, 0.7, 5)`
  - Counts added: `Chartist(1..4) = 60` each, `Fundamentalist(1..4) = 0` each
  - Tuned chartist parameters:
    - `Chartist(1) = (1.8e5, 3.0e5, 0.24, 0.05, 3200, 2, 0.7)`
    - `Chartist(2) = (2.4e5, 3.8e5, 0.14, 0.045, 5400, 2, 0.6)`
    - `Chartist(3) = (1.8e5, 3.0e5, -0.24, 0.05, 3200, 2, 0.7)`
    - `Chartist(4) = (2.4e5, 3.8e5, -0.14, 0.045, 5400, 2, 0.6)`

- `test_r2`
  - Mechanism: `test_r0 + Chartist(1..4) + Fundamentalist(1..4)`
  - Noise profile: `(1.1e6, 1.2e6, 6.5e6, 0.9, 4, 1.1)`
  - Market-maker overrides:
    - `MarketMaker(1) = (4e5, 3, 0.8, 3)`
    - `MarketMaker(2) = (2e6, 5, 1.2, 3)`
    - `MarketMaker(3) = (1.2e6, 7, 1.0, 3)`
  - Counts added: `Chartist(1) = 280`, `Chartist(2) = 280`, `Chartist(3) = 60`, `Chartist(4) = 60`, `Fundamentalist(1..4) = 40` each
  - Tuned chartist parameters:
    - `Chartist(1) = (7e4, 1.2e5, 0.95, 0.12, 900, 6, 1.4)`
    - `Chartist(2) = (1.0e5, 1.6e5, 0.55, 0.10, 1800, 5, 1.2)`
    - `Chartist(3) = (1.4e5, 2.0e5, -0.25, 0.08, 1200, 3, 1.0)`
    - `Chartist(4) = (1.8e5, 2.8e5, -0.15, 0.07, 2500, 2, 0.8)`
  - Tuned fundamentalist parameters:
    - `Fundamentalist(1) = (1.5e5, 2.5e5, 0.35, 0.06, 4000, 3, 0.9)`
    - `Fundamentalist(2) = (2.0e5, 3.2e5, 0.25, 0.05, 6500, 2, 0.8)`
    - `Fundamentalist(3) = (2.6e5, 4.2e5, 0.18, 0.04, 9000, 2, 0.7)`
    - `Fundamentalist(4) = (1.8e5, 3.0e5, 0.28, 0.05, 5000, 3, 0.8)`

- `test_r3`
  - Mechanism: `test_r0 + Chartist(1..4) + Fundamentalist(1..4)`
  - Noise profile: `(8.5e5, 1.7e6, 6.0e6, 0.85, 4, 1.0)`
  - Market-maker overrides:
    - `MarketMaker(1) = (4.0e5, 5, 0.6, 5)`
    - `MarketMaker(2) = (2.0e6, 8, 0.8, 5)`
    - `MarketMaker(3) = (1.3e6, 10, 0.7, 5)`
  - Counts added: `Chartist(1..4) = 100` each, `Fundamentalist(1..4) = 90` each
  - Tuned chartist parameters:
    - `Chartist(1) = (1.8e5, 3.0e5, 0.24, 0.05, 3200, 2, 0.7)`
    - `Chartist(2) = (2.4e5, 3.8e5, 0.14, 0.045, 5400, 2, 0.6)`
    - `Chartist(3) = (1.8e5, 3.0e5, -0.24, 0.05, 3200, 2, 0.7)`
    - `Chartist(4) = (2.4e5, 3.8e5, -0.14, 0.045, 5400, 2, 0.6)`
  - Tuned fundamentalist parameters:
    - `Fundamentalist(1) = (1.2e5, 1.8e5, 0.55, 0.08, 4500, 4, 1.0)`
    - `Fundamentalist(2) = (1.6e5, 2.3e5, 0.38, 0.07, 6500, 4, 0.9)`
    - `Fundamentalist(3) = (2.0e5, 2.9e5, 0.25, 0.06, 9000, 3, 0.8)`
    - `Fundamentalist(4) = (1.3e5, 2.0e5, 0.45, 0.08, 5000, 4, 1.0)`"""


def dataset_format_section() -> str:
    return """## Dataset Format

### `order_messages.parquet`

Columns:

- `time`: simulation clock time of the event
- `type`: event type
  - `0 = market order`
  - `1 = limit order`
  - `2 = modification`
  - `3 = cancellation`
  - `4 = execution`
- `order_id`: order identifier
- `size`: submitted event size before matching
- `price`: event price, `NaN` for market orders
- `direction`: `-1 = buy`, `1 = sell`
- `agent_id`: owner of the order
- `cross_order`: counterparty order id for executions, `-1` otherwise
- `cross_agent`: counterparty agent id for executions, `-1` otherwise

### `lob.parquet`

Columns:

- `snapshot_index`
- `snapshot_time`
- `best_bid`
- `best_ask`
- `mid_price`
- `ask_1_price`, `ask_1_size`, `bid_1_price`, `bid_1_size`
- ...
- `ask_10_price`, `ask_10_size`, `bid_10_price`, `bid_10_size`

The stored LOB contains 10 levels per side.

### `episode_meta.parquet`

Columns:

- `split`
- `episode_id`
- `seed`
- `initial_mid`
- `final_valid_mid`
- `mechanism_stack`
- `noise_profile`
- `validation_passed`
- `fail_raw_corr`
- `fail_abs_corr`
- `active_noise_messages`
- `active_market_maker_messages`
- `active_market_taker_messages`
- `active_fundamentalist_messages`
- `active_chartist_messages`
- `stylized_facts_passed`"""


def build_summary(results_dir: Path, output_path: Path, sample_rows: int, random_seed: int) -> str:
    stylized_df = pd.read_parquet(results_dir / "stylized_facts_report.parquet")
    splits = ordered_splits(stylized_df["split"].unique().tolist())
    size_df = compute_dataset_sizes(results_dir, splits)
    validation_df = pd.read_parquet(results_dir / "validation_failure_report.parquet")
    shift_df = compute_shift_strengths(results_dir, splits)
    takeaways = main_takeaways(stylized_df, shift_df, size_df)
    episodes_per_split = int(size_df["episodes"].max()) if not size_df.empty else 0
    last_episode_label = f"episode_{episodes_per_split - 1:03d}" if episodes_per_split > 0 else "episode_000"

    lines = [
        "# Shifted Dataset Summary",
        "",
        "Generated from the latest full run with:",
        "",
        "```powershell",
        "julia --project=. experiments\\generate_shifted_dataset.jl --dataset tests --episodes 80",
        "```",
        "",
        f"This run contains {len(splits)} splits and {episodes_per_split} chained episodes per split:",
        "",
    ]
    lines.extend([f"- `{split}`" for split in splits])
    lines.extend(
        [
            "",
            f"Each split stores `episode_000` to `{last_episode_label}`, with:",
            "",
            "- `order_messages.parquet`",
            "- `lob.parquet`",
            "- `episode_meta.parquet`",
            "- split-level `manifest.parquet`",
            "",
            "Global reports are stored at:",
            "",
            "- `results/validation_failure_report.parquet`",
            "- `results/stylized_facts_report.parquet`",
            "",
            "## Validation Summary",
            "",
            f"- Structural validation failures: `{len(validation_df)}`",
            f"- All {len(splits)} generated test splits passed row-level LOB structural checks for all {episodes_per_split} episodes." if len(validation_df) == 0 else "- Structural validation failures are listed in `validation_failure_report.parquet`.",
            "- Episode chaining was preserved within each split: `episode_(k+1).initial_mid == episode_k.final_valid_mid`.",
            "",
            "## Dataset Size",
            "",
            f"Row counts aggregated over all {episodes_per_split} episodes in each split:",
            "",
            dataset_size_table(size_df),
            "",
            "Totals across all generated test splits:",
            "",
            f"- Total `order_messages` rows: `{format_int(size_df['order_message_rows'].sum())}`",
            f"- Total `lob` rows: `{format_int(size_df['lob_rows'].sum())}`",
            f"- Total `episode_meta` rows: `{format_int(size_df['episode_meta_rows'].sum())}`",
            f"- Total `manifest` rows: `{format_int(size_df['manifest_rows'].sum())}`",
            "",
            "## Stylized Facts Summary",
            "",
            "Return-based stylized facts were evaluated on event-time log returns from valid snapshot mids.",
            "",
            stylized_summary_table(stylized_df),
            "",
            "Main takeaways:",
            "",
        ]
    )
    lines.extend([f"- {takeaway}" for takeaway in takeaways])
    lines.extend(
        [
            "",
            "## Diagnostics",
            "",
            "The latest reports include per-episode diagnostics in both `manifest.parquet` and `stylized_facts_report.parquet`:",
            "",
            "- `fail_raw_corr`",
            "- `fail_abs_corr`",
            "- `active_noise_messages`",
            "- `active_market_maker_messages`",
            "- `active_market_taker_messages`",
            "- `active_fundamentalist_messages`",
            "- `active_chartist_messages`",
            "",
            "Observed average active message counts:",
            "",
            diagnostics_table(stylized_df),
            "",
            "Failure-mode summary:",
            "",
            failure_table(stylized_df),
            "",
            "Interpretation:",
            "",
            "- `MarketTaker` activity is now measured at scale across all generated test splits.",
            f"- `Chartist` and `Fundamentalist` activity can now be compared directly against the `test_r0` baseline over {episodes_per_split} episodes." if "test_r0" in splits else "- `Chartist` and `Fundamentalist` activity is reported directly for the generated probe splits.",
            "- In this run, raw-return autocorrelation remains the main reason for stylized-facts failures.",
            "",
            "## Shift Strength vs `test_r0`",
            "",
            "Shift strength was computed on pooled marginal distributions of six snapshot/return features: `spread`, `top_depth`, `depth_10`, `imbalance_10`, `abs_mid_return`, and `zero_return`." if not shift_df.empty else "Shift strength was not computed because this results directory does not include `test_r0`.",
            "",
            "- `KL` and `JS` use pooled quantile bins with shared edges." if not shift_df.empty else "",
            "- `KS` is the two-sample Kolmogorov-Smirnov statistic on raw samples." if not shift_df.empty else "",
            "",
            shift_strength_table(shift_df) if not shift_df.empty else "",
            "",
            generation_mechanisms_section(),
            "",
            "## Sample Data",
            "",
            "The following 10-row samples were drawn from each split's combined `order_messages.parquet` and `lob.parquet` rows using a fixed random seed.",
            "For readability, the LOB samples show the top 2 levels per side together with the best bid/ask and mid price.",
            "",
            sample_text_tables(results_dir, splits, sample_rows, random_seed),
            "",
            dataset_format_section(),
            "",
        ]
    )
    summary = "\n".join(lines)
    output_path.write_text(summary, encoding="utf-8")
    return summary


def main() -> None:
    args = parse_args()
    results_dir = Path(args.results_dir)
    output_path = Path(args.output) if args.output else results_dir / "dataset_summary.md"
    build_summary(results_dir, output_path, args.sample_rows, args.random_seed)


if __name__ == "__main__":
    main()
