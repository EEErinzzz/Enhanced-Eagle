"""
Build publication-ready category comparison tables/figures for two policies.

Inputs (mode A: from logs):
  - results2/mtbench_tradeoff_runs/Lx_r*.log
  - results2/mtbench_tradeoff_runs/LinUCB_r*.log

Inputs (mode B: from policy summary CSV):
  - a CSV with columns:
      policy,category,n,sum_infer_mean,sum_infer_std,base_mean,base_std,ret_pct_mean,ret_pct_std

Outputs (default prefix: results2/category_tradeoff):
  - *_policy_by_category.csv
  - *_comparison_by_category.csv
  - *_fig1_sum_infer_base.png
  - *_fig2_retained_ratio.png
"""

from __future__ import annotations

import argparse
import csv
import re
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np


Q_LINE = re.compile(
    r"^qid=(\d+) category=(\w+) turns=\d+ wall=([\d.]+)s sum_infer=([\d.]+)s"
)
ACTION_LINE = re.compile(r"^\s*actions:\s*(.*)$")
ACTION_SEG = re.compile(
    r"([A-Za-z0-9]+):share=\d+% n=(\d+) base=([\d.]+) ret=([\d.]+)"
)


def _mean_std(values: list[float]) -> tuple[float, float]:
    if not values:
        return float("nan"), float("nan")
    if len(values) == 1:
        return values[0], 0.0
    return statistics.mean(values), statistics.stdev(values)


def _parse_policy_logs(log_paths: list[Path], policy: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for lp in sorted(log_paths):
        pending: dict[str, Any] | None = None
        for line in lp.read_text(encoding="utf-8", errors="ignore").splitlines():
            m_q = Q_LINE.search(line)
            if m_q:
                pending = {
                    "policy": policy,
                    "run": lp.stem,
                    "qid": int(m_q.group(1)),
                    "category": m_q.group(2),
                    "sum_infer": float(m_q.group(4)),
                }
                continue
            m_a = ACTION_LINE.search(line)
            if m_a and pending is not None:
                segments = ACTION_SEG.findall(m_a.group(1))
                total_n = sum(int(n) for _, n, _, _ in segments)
                if total_n <= 0:
                    pending["base"] = float("nan")
                    pending["ret"] = float("nan")
                else:
                    pending["base"] = (
                        sum(int(n) * float(base) for _, n, base, _ in segments) / total_n
                    )
                    pending["ret"] = (
                        sum(int(n) * float(ret) for _, n, _, ret in segments) / total_n
                    )
                rows.append(pending)
                pending = None
    return rows


def _group_by_category(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        grouped[str(r["category"])].append(r)
    return grouped


def _policy_category_summary(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    grouped = _group_by_category(rows)
    out: dict[str, dict[str, Any]] = {}
    for cat, arr in grouped.items():
        sum_vals = [float(r["sum_infer"]) for r in arr]
        base_vals = [float(r["base"]) for r in arr]
        ret_vals = [float(r["ret"]) * 100.0 for r in arr]
        sum_mean, sum_std = _mean_std(sum_vals)
        base_mean, base_std = _mean_std(base_vals)
        ret_mean, ret_std = _mean_std(ret_vals)
        out[cat] = {
            "n": len(arr),
            "sum_infer_mean": sum_mean,
            "sum_infer_std": sum_std,
            "base_mean": base_mean,
            "base_std": base_std,
            "ret_pct_mean": ret_mean,
            "ret_pct_std": ret_std,
        }
    return out


def _write_policy_table(path: Path, policy: str, summary: dict[str, dict[str, Any]]) -> None:
    fieldnames = [
        "policy",
        "category",
        "n",
        "sum_infer_mean",
        "sum_infer_std",
        "base_mean",
        "base_std",
        "ret_pct_mean",
        "ret_pct_std",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for cat in sorted(summary):
            row = {"policy": policy, "category": cat}
            row.update(summary[cat])
            w.writerow(row)


def _write_combined_table(
    path: Path,
    policy_a_summary: dict[str, dict[str, Any]],
    policy_b_summary: dict[str, dict[str, Any]],
    policy_a_name: str,
    policy_b_name: str,
) -> None:
    categories = sorted(set(policy_a_summary.keys()) | set(policy_b_summary.keys()))
    a_slug = re.sub(r"[^a-z0-9]+", "_", policy_a_name.lower()).strip("_") or "policy_a"
    b_slug = re.sub(r"[^a-z0-9]+", "_", policy_b_name.lower()).strip("_") or "policy_b"
    fieldnames = [
        "category",
        f"{a_slug}_n",
        f"{b_slug}_n",
        f"{a_slug}_sum_infer_mean",
        f"{b_slug}_sum_infer_mean",
        "delta_sum_infer",
        f"{a_slug}_base_mean",
        f"{b_slug}_base_mean",
        "delta_base",
        f"{a_slug}_ret_pct_mean",
        f"{b_slug}_ret_pct_mean",
        "delta_ret_pct",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for cat in categories:
            a = policy_a_summary.get(cat, {})
            b = policy_b_summary.get(cat, {})
            row = {
                "category": cat,
                f"{a_slug}_n": a.get("n"),
                f"{b_slug}_n": b.get("n"),
                f"{a_slug}_sum_infer_mean": a.get("sum_infer_mean"),
                f"{b_slug}_sum_infer_mean": b.get("sum_infer_mean"),
                "delta_sum_infer": (
                    (a.get("sum_infer_mean", float("nan")) - b.get("sum_infer_mean", float("nan")))
                    if a and b
                    else float("nan")
                ),
                f"{a_slug}_base_mean": a.get("base_mean"),
                f"{b_slug}_base_mean": b.get("base_mean"),
                "delta_base": (
                    (a.get("base_mean", float("nan")) - b.get("base_mean", float("nan")))
                    if a and b
                    else float("nan")
                ),
                f"{a_slug}_ret_pct_mean": a.get("ret_pct_mean"),
                f"{b_slug}_ret_pct_mean": b.get("ret_pct_mean"),
                "delta_ret_pct": (
                    (a.get("ret_pct_mean", float("nan")) - b.get("ret_pct_mean", float("nan")))
                    if a and b
                    else float("nan")
                ),
            }
            w.writerow(row)


def _plot_sum_infer_base(
    path: Path,
    categories: list[str],
    policy_a_summary: dict[str, dict[str, Any]],
    policy_b_summary: dict[str, dict[str, Any]],
    policy_a_label: str,
    policy_b_label: str,
) -> None:
    x = np.arange(len(categories))
    width = 0.36

    lx_sum = np.array([policy_a_summary[c]["sum_infer_mean"] for c in categories], dtype=float)
    lin_sum = np.array([policy_b_summary[c]["sum_infer_mean"] for c in categories], dtype=float)

    lx_base = np.array([policy_a_summary[c]["base_mean"] for c in categories], dtype=float)
    lin_base = np.array([policy_b_summary[c]["base_mean"] for c in categories], dtype=float)

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13, 8.8), sharex=True)

    ax1.bar(
        x - width / 2,
        lx_sum,
        width,
        label=policy_a_label,
        color="#9AA0A6",
    )
    ax1.bar(
        x + width / 2,
        lin_sum,
        width,
        label=policy_b_label,
        color="#4C78A8",
    )
    ax1.set_ylabel("Mean Inference Time (s)")
    ax1.set_title("Per-category latency (mean)")

    delta_sum = lin_sum - lx_sum
    for i, d in enumerate(delta_sum):
        ax1.text(i, max(lx_sum[i], lin_sum[i]) + 0.8, f"d={d:+.2f}", ha="center", fontsize=9)

    ax2.plot(
        x, lx_base, marker="o", color="#9AA0A6", linewidth=2.2, label=policy_a_label
    )
    ax2.plot(
        x, lin_base, marker="o", color="#4C78A8", linewidth=2.2, label=policy_b_label
    )
    ax2.set_ylabel("Mean Accept Length of Base Model")
    ax2.set_title("Per-category quality (base model accept length, higher is better)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(categories, rotation=25, ha="right")

    fig.suptitle("Category comparison: latency and quality", fontsize=15, y=0.99)
    handles1, labels1 = ax1.get_legend_handles_labels()
    handles2, labels2 = ax2.get_legend_handles_labels()
    handles = []
    labels = []
    for h, l in list(zip(handles1, labels1)) + list(zip(handles2, labels2)):
        if l not in labels:
            handles.append(h)
            labels.append(l)
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.01),
        ncol=2,
        frameon=True,
    )
    fig.tight_layout(rect=[0, 0.07, 1, 0.97])
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=240)
    plt.close(fig)


def _plot_retained_ratio(
    path: Path,
    categories: list[str],
    policy_a_summary: dict[str, dict[str, Any]],
    policy_b_summary: dict[str, dict[str, Any]],
    policy_a_label: str,
    policy_b_label: str,
) -> None:
    x = np.arange(len(categories))
    width = 0.36

    lx_ret = np.array([policy_a_summary[c]["ret_pct_mean"] for c in categories], dtype=float)
    lin_ret = np.array([policy_b_summary[c]["ret_pct_mean"] for c in categories], dtype=float)

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, ax = plt.subplots(figsize=(13, 4.8))
    ax.bar(x - width / 2, lx_ret, width, label=policy_a_label, color="#9AA0A6")
    ax.bar(
        x + width / 2,
        lin_ret,
        width,
        label=policy_b_label,
        color="#4C78A8",
    )
    ax.set_ylabel("Mean retained ratio (%)")
    ax.set_title("Per-category data flow retention rate (lower is better)")
    ax.set_xticks(x)
    ax.set_xticklabels(categories, rotation=25, ha="right")
    ax.set_ylim(0, 110)

    ax.legend(loc="upper right")

    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=240)
    plt.close(fig)


def _plot_base_comparison(
    path: Path,
    categories: list[str],
    policy_a_summary: dict[str, dict[str, Any]],
    policy_b_summary: dict[str, dict[str, Any]],
    policy_a_label: str,
    policy_b_label: str,
) -> None:
    x = np.arange(len(categories))
    width = 0.36
    lx_base = np.array([policy_a_summary[c]["base_mean"] for c in categories], dtype=float)
    lx_base_std = np.array([policy_a_summary[c]["base_std"] for c in categories], dtype=float)
    lin_base = np.array([policy_b_summary[c]["base_mean"] for c in categories], dtype=float)
    lin_base_std = np.array([policy_b_summary[c]["base_std"] for c in categories], dtype=float)
    delta_base = lin_base - lx_base

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, ax = plt.subplots(figsize=(13, 4.8))
    ax.bar(
        x - width / 2,
        lx_base,
        width,
        yerr=lx_base_std,
        capsize=3,
        label=policy_a_label,
        color="#9AA0A6",
    )
    ax.bar(
        x + width / 2,
        lin_base,
        width,
        yerr=lin_base_std,
        capsize=3,
        label=policy_b_label,
        color="#4C78A8",
    )
    ax.set_ylabel("Mean Accept Length of Base Model")
    ax.set_title("Per-category quality  (mean accept length, higher is better)")
    ax.set_xticks(x)
    ax.set_xticklabels(categories, rotation=25, ha="right")
    ax.legend(loc="upper right")
    y_min = min(float(np.min(lx_base)), float(np.min(lin_base))) - 0.2
    y_max = max(float(np.max(lx_base)), float(np.max(lin_base))) + 0.2
    ax.set_ylim(y_min, y_max)

    for i, d in enumerate(delta_base):
        ax.text(i, max(lx_base[i], lin_base[i]) + 0.03, f"d={d:+.2f}", ha="center", fontsize=9)

    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=240)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate publication-ready Lx vs LinUCB category tables/figures."
    )
    parser.add_argument(
        "--runs-dir",
        type=Path,
        default=Path("results2/mtbench_tradeoff_runs"),
        help="Directory containing Lx_r*.log and LinUCB_r*.log",
    )
    parser.add_argument(
        "--out-prefix",
        type=Path,
        default=Path("results2/category_tradeoff"),
        help="Prefix for output tables/figures",
    )
    parser.add_argument(
        "--sum-infer-outlier-threshold",
        type=float,
        default=120.0,
        help="Drop samples with sum_infer above this threshold (seconds).",
    )
    parser.add_argument(
        "--from-policy-summary-csv",
        type=Path,
        default=None,
        help="Load policy summaries directly from CSV instead of parsing logs.",
    )
    parser.add_argument(
        "--policy-a",
        type=str,
        default="Lx",
        help="Policy name A (used for CSV filtering and labels).",
    )
    parser.add_argument(
        "--policy-b",
        type=str,
        default="LinUCB",
        help="Policy name B (used for CSV filtering and labels).",
    )
    parser.add_argument(
        "--policy-a-label",
        type=str,
        default=None,
        help="Legend label for policy A (default: --policy-a).",
    )
    parser.add_argument(
        "--policy-b-label",
        type=str,
        default=None,
        help="Legend label for policy B (default: --policy-b).",
    )
    args = parser.parse_args()

    policy_a_label = args.policy_a_label or args.policy_a
    policy_b_label = args.policy_b_label or args.policy_b
    kept_a = kept_b = total_a = total_b = 0

    if args.from_policy_summary_csv is not None:
        if not args.from_policy_summary_csv.is_file():
            raise SystemExit(f"Summary CSV not found: {args.from_policy_summary_csv}")
        policy_a_summary: dict[str, dict[str, Any]] = {}
        policy_b_summary: dict[str, dict[str, Any]] = {}
        with args.from_policy_summary_csv.open("r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                policy = (row.get("policy") or "").strip()
                summary = {
                    "n": int(float(row.get("n") or 0)),
                    "sum_infer_mean": float(row.get("sum_infer_mean") or "nan"),
                    "sum_infer_std": float(row.get("sum_infer_std") or "nan"),
                    "base_mean": float(row.get("base_mean") or "nan"),
                    "base_std": float(row.get("base_std") or "nan"),
                    "ret_pct_mean": float(row.get("ret_pct_mean") or "nan"),
                    "ret_pct_std": float(row.get("ret_pct_std") or "nan"),
                }
                cat = (row.get("category") or "").strip()
                if policy == args.policy_a:
                    policy_a_summary[cat] = summary
                elif policy == args.policy_b:
                    policy_b_summary[cat] = summary
        if not policy_a_summary or not policy_b_summary:
            raise SystemExit(
                f"Could not find both policies '{args.policy_a}' and '{args.policy_b}' "
                f"in {args.from_policy_summary_csv}"
            )
    else:
        a_logs = sorted(args.runs_dir.glob(f"{args.policy_a}_r*.log"))
        b_logs = sorted(args.runs_dir.glob(f"{args.policy_b}_r*.log"))
        if not a_logs or not b_logs:
            raise SystemExit(
                f"Missing logs under {args.runs_dir}. Need {args.policy_a}_r*.log "
                f"and {args.policy_b}_r*.log, or use --from-policy-summary-csv."
            )

        a_rows = _parse_policy_logs(a_logs, policy_a_label)
        b_rows = _parse_policy_logs(b_logs, policy_b_label)

        def keep(row: dict[str, Any]) -> bool:
            return float(row["sum_infer"]) <= float(args.sum_infer_outlier_threshold)

        a_kept = [r for r in a_rows if keep(r)]
        b_kept = [r for r in b_rows if keep(r)]
        policy_a_summary = _policy_category_summary(a_kept)
        policy_b_summary = _policy_category_summary(b_kept)
        kept_a, kept_b = len(a_kept), len(b_kept)
        total_a, total_b = len(a_rows), len(b_rows)

    categories = sorted(set(policy_a_summary.keys()) & set(policy_b_summary.keys()))

    out_prefix = args.out_prefix
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    policy_csv = Path(f"{out_prefix}_policy_by_category.csv")
    comp_csv = Path(f"{out_prefix}_comparison_by_category.csv")
    fig1 = Path(f"{out_prefix}_fig1_sum_infer_base.png")
    fig2 = Path(f"{out_prefix}_fig2_retained_ratio.png")
    fig3 = Path(f"{out_prefix}_fig3_base_accept.png")

    # Write one combined policy table with a policy column for easier post-processing.
    with policy_csv.open("w", newline="", encoding="utf-8") as f:
        fieldnames = [
            "policy",
            "category",
            "n",
            "sum_infer_mean",
            "sum_infer_std",
            "base_mean",
            "base_std",
            "ret_pct_mean",
            "ret_pct_std",
        ]
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for policy, summary in ((args.policy_a, policy_a_summary), (args.policy_b, policy_b_summary)):
            for cat in sorted(summary):
                row = {"policy": policy, "category": cat}
                row.update(summary[cat])
                w.writerow(row)

    _write_combined_table(comp_csv, policy_a_summary, policy_b_summary, args.policy_a, args.policy_b)
    _plot_sum_infer_base(
        fig1, categories, policy_a_summary, policy_b_summary, policy_a_label, policy_b_label
    )
    _plot_retained_ratio(
        fig2, categories, policy_a_summary, policy_b_summary, policy_a_label, policy_b_label
    )
    _plot_base_comparison(
        fig3, categories, policy_a_summary, policy_b_summary, policy_a_label, policy_b_label
    )

    print("Wrote:")
    print(f"  {policy_csv}")
    print(f"  {comp_csv}")
    print(f"  {fig1}")
    print(f"  {fig2}")
    print(f"  {fig3}")
    if total_a > 0 and total_b > 0:
        print(
            f"Outlier rule: sum_infer <= {args.sum_infer_outlier_threshold:.1f}s "
            f"({args.policy_a} kept {kept_a}/{total_a}, {args.policy_b} kept {kept_b}/{total_b})"
        )
    else:
        print("Loaded summaries from CSV; no additional outlier filtering applied.")


if __name__ == "__main__":
    main()

