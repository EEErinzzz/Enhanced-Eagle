"""
Collect MT-Bench tradeoff experiments for multiple compression policies and
plot quality-vs-flow / quality-vs-tail-latency curves.

Default policies: Lx, fixed L0, fixed L1, LinUCB.

Usage (repo root):
  python -m local.collect_mtbench_tradeoff \
    --stress-workers 3 \
    --per-category 3 \
    --repeats 5 \
    --out-prefix results/mtbench_tradeoff
"""

from __future__ import annotations

import argparse
import csv
import os
import re
import signal
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _safe_float(value: str | None) -> float | None:
    if value is None:
        return None
    s = str(value).strip()
    if not s:
        return None
    try:
        return float(s)
    except ValueError:
        return None


def _percentile(values: list[float], p: float) -> float | None:
    if not values:
        return None
    if len(values) == 1:
        return values[0]
    x = sorted(values)
    k = (len(x) - 1) * max(0.0, min(100.0, p)) / 100.0
    lo = int(k)
    hi = min(lo + 1, len(x) - 1)
    frac = k - lo
    return x[lo] * (1.0 - frac) + x[hi] * frac


def _summarize_csv(path: Path) -> dict[str, float | int | None]:
    walls: list[float] = []
    with path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row.get("error"):
                continue
            w = _safe_float(row.get("time_total_wall_sec"))
            if w is not None:
                walls.append(w)
    return {
        "n_ok": len(walls),
        "mean_wall_sec": statistics.mean(walls) if walls else None,
        "p95_wall_sec": _percentile(walls, 95.0),
        "p99_wall_sec": _percentile(walls, 99.0),
    }


def _parse_action_diagnostics(stdout: str) -> dict[str, float | int | None]:
    """
    Parse mtbench_run aggregated action line:
      Lx:share=100% n=123 base=2.40 ret=1.000 verify=0.287s tps=11.820 | ...
    Return weighted means over n.
    """
    key = "Action diagnostics (aggregated across all successful questions):"
    if key not in stdout:
        return {
            "verify_rounds": 0,
            "quality_base_accept": None,
            "flow_retained_ratio": None,
            "verify_round_sec": None,
            "verify_tps": None,
        }
    tail = stdout.split(key, 1)[1]
    line = ""
    for raw in tail.splitlines():
        s = raw.strip()
        if s and "share=" in s and "base=" in s and "ret=" in s:
            line = s
            break
    if not line:
        return {
            "verify_rounds": 0,
            "quality_base_accept": None,
            "flow_retained_ratio": None,
            "verify_round_sec": None,
            "verify_tps": None,
        }

    matches = re.findall(
        r"([A-Za-z0-9]+):share=(\d+)% n=(\d+) base=([\d.]+) ret=([\d.]+) verify=([\d.]+)s tps=([\d.]+)",
        line,
    )
    if not matches:
        return {
            "verify_rounds": 0,
            "quality_base_accept": None,
            "flow_retained_ratio": None,
            "verify_round_sec": None,
            "verify_tps": None,
        }

    total_n = sum(int(m[2]) for m in matches)
    if total_n <= 0:
        return {
            "verify_rounds": 0,
            "quality_base_accept": None,
            "flow_retained_ratio": None,
            "verify_round_sec": None,
            "verify_tps": None,
        }

    def wmean(i: int) -> float:
        return sum(int(m[2]) * float(m[i]) for m in matches) / total_n

    return {
        "verify_rounds": total_n,
        "quality_base_accept": wmean(3),
        "flow_retained_ratio": wmean(4),
        "verify_round_sec": wmean(5),
        "verify_tps": wmean(6),
    }


def _start_stress_workers(root: Path, workers: int, log_dir: Path) -> list[subprocess.Popen]:
    procs: list[subprocess.Popen] = []
    if workers <= 0:
        return procs
    py = sys.executable
    log_dir.mkdir(parents=True, exist_ok=True)
    for i in range(workers):
        out_tmp = log_dir / f"_stress_worker_{i}.csv"
        loop = (
            f"cd {root!s} && "
            f"while true; do "
            f"{py!s} -u -m local.mtbench_run --limit 1 --quiet --out {out_tmp!s} "
            f"|| true; sleep 1; done"
        )
        if sys.platform == "win32":
            proc = subprocess.Popen(
                ["cmd", "/c", loop],
                cwd=str(root),
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        else:
            proc = subprocess.Popen(
                ["/bin/bash", "-lc", loop],
                cwd=str(root),
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                preexec_fn=os.setsid,
            )
        procs.append(proc)
    return procs


def _stop_stress_workers(procs: list[subprocess.Popen]) -> None:
    for p in procs:
        if p.poll() is None:
            try:
                if sys.platform != "win32":
                    os.killpg(os.getpgid(p.pid), signal.SIGTERM)
                else:
                    p.terminate()
            except (ProcessLookupError, PermissionError, OSError):
                p.kill()
            try:
                p.wait(timeout=5)
            except subprocess.TimeoutExpired:
                p.kill()


def _policy_flags(policy: str) -> list[str]:
    p = policy.strip().lower()
    if p == "lx":
        return ["--fixed-action", "Lx"]
    if p == "l0":
        return ["--fixed-action", "L0"]
    if p == "l1":
        return ["--fixed-action", "L1"]
    if p == "l2":
        return ["--fixed-action", "L2"]
    if p == "l3":
        return ["--fixed-action", "L3"]
    if p == "linucb":
        return ["--linucb"]
    raise ValueError(f"Unsupported policy '{policy}'. Use Lx,L0,L1,L2,L3,LinUCB")


def _mean_std(values: list[float]) -> tuple[float | None, float | None]:
    if not values:
        return None, None
    if len(values) == 1:
        return values[0], 0.0
    return statistics.mean(values), statistics.stdev(values)


def _plot_tradeoff(
    summary_rows: list[dict[str, Any]],
    out_png: Path,
    *,
    y_key: str,
    y_label: str,
) -> bool:
    try:
        import matplotlib.pyplot as plt
    except Exception:
        print(
            f"[warn] matplotlib not available, skip plot: {out_png.name}. "
            "Install with: pip install matplotlib"
        )
        return False

    xs: list[float] = []
    ys: list[float] = []
    xerr: list[float] = []
    yerr: list[float] = []
    labels: list[str] = []
    for row in summary_rows:
        q = row.get("quality_base_accept_mean")
        y = row.get(f"{y_key}_mean")
        if q is None or y is None:
            continue
        xs.append(float(q))
        ys.append(float(y))
        xerr.append(float(row.get("quality_base_accept_std") or 0.0))
        yerr.append(float(row.get(f"{y_key}_std") or 0.0))
        labels.append(str(row["policy"]))

    if not xs:
        print(f"[warn] no valid points for {out_png.name}")
        return False

    plt.figure(figsize=(7.5, 5.5))
    plt.errorbar(xs, ys, xerr=xerr, yerr=yerr, fmt="o", capsize=4)
    for i, label in enumerate(labels):
        plt.annotate(label, (xs[i], ys[i]), xytext=(6, 4), textcoords="offset points")
    plt.xlabel("Quality proxy (mean base_accept)")
    plt.ylabel(y_label)
    plt.title(f"{y_label} vs quality")
    plt.grid(True, alpha=0.3)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(out_png, dpi=180)
    plt.close()
    return True


def main() -> None:
    root = _repo_root()
    parser = argparse.ArgumentParser(
        description="Run MT-Bench tradeoff experiments and plot flow/tail-latency vs quality curves.",
    )
    parser.add_argument("--questions", type=Path, default=None)
    parser.add_argument("--per-category", type=int, default=3)
    parser.add_argument("--categories", type=str, default=None)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument(
        "--policies",
        type=str,
        default="Lx,L0,L1,LinUCB",
        help="Comma-separated policy set. Supported: Lx,L0,L1,L2,L3,LinUCB",
    )
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--stress-workers", type=int, default=0)
    parser.add_argument("--stress-warmup-s", type=float, default=15.0)
    parser.add_argument(
        "--out-prefix",
        type=Path,
        default=Path("results/mtbench_tradeoff"),
        help="Prefix for outputs; also used as directory name stem.",
    )
    args, passthrough = parser.parse_known_args()

    extra = list(passthrough)
    if extra and extra[0] == "--":
        extra = extra[1:]

    out_prefix = args.out_prefix
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    run_dir = out_prefix.parent / f"{out_prefix.name}_runs"
    run_dir.mkdir(parents=True, exist_ok=True)

    qpath = args.questions or (root / "EAGLE" / "data" / "mt_bench" / "question.jsonl")
    policies = [p.strip() for p in args.policies.split(",") if p.strip()]
    if not policies:
        raise SystemExit("No policies selected.")
    for p in policies:
        _policy_flags(p)  # validate early

    base_cmd = [
        sys.executable,
        "-u",
        "-m",
        "local.mtbench_run",
        "--questions",
        str(qpath),
    ]
    if args.per_category is not None:
        base_cmd += ["--per-category", str(args.per_category)]
    if args.categories:
        base_cmd += ["--categories", args.categories]
    if args.quiet:
        base_cmd.append("--quiet")
    base_cmd += extra

    stress_procs: list[subprocess.Popen] = []
    try:
        if args.stress_workers > 0:
            stress_log_dir = run_dir / "_stress_logs"
            print(
                f"Starting {args.stress_workers} stress workers, warmup={args.stress_warmup_s:.1f}s",
                flush=True,
            )
            stress_procs = _start_stress_workers(root, args.stress_workers, stress_log_dir)
            time.sleep(max(0.0, float(args.stress_warmup_s)))

        run_records: list[dict[str, Any]] = []
        for repeat in range(1, args.repeats + 1):
            for policy in policies:
                tag = f"{policy}_r{repeat}"
                out_csv = run_dir / f"{tag}.csv"
                out_jsonl = run_dir / f"{tag}.jsonl"
                log_path = run_dir / f"{tag}.log"

                cmd = base_cmd + ["--out", str(out_csv), "--answers-out", str(out_jsonl)] + _policy_flags(policy)
                print(f"\n>>> [{tag}] {' '.join(cmd)}\n", flush=True)
                proc = subprocess.run(cmd, cwd=str(root), capture_output=True, text=True)
                full_log = (proc.stdout or "") + ("\n--- stderr ---\n" + proc.stderr if proc.stderr else "")
                log_path.write_text(full_log, encoding="utf-8")
                if proc.stdout:
                    sys.stdout.write(proc.stdout)
                if proc.stderr:
                    sys.stderr.write(proc.stderr)

                row = {
                    "policy": policy,
                    "repeat": repeat,
                    "exit_code": proc.returncode,
                    "csv_path": str(out_csv),
                    "log_path": str(log_path),
                }
                row.update(_summarize_csv(out_csv))
                row.update(_parse_action_diagnostics(proc.stdout or ""))
                run_records.append(row)

    finally:
        if stress_procs:
            print("Stopping stress workers...", flush=True)
            _stop_stress_workers(stress_procs)

    run_csv = Path(f"{out_prefix}_run_metrics.csv")
    run_fields = [
        "policy",
        "repeat",
        "exit_code",
        "n_ok",
        "mean_wall_sec",
        "p95_wall_sec",
        "p99_wall_sec",
        "verify_rounds",
        "quality_base_accept",
        "flow_retained_ratio",
        "verify_round_sec",
        "verify_tps",
        "csv_path",
        "log_path",
    ]
    with run_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=run_fields)
        w.writeheader()
        w.writerows(run_records)

    grouped: dict[str, list[dict[str, Any]]] = {}
    for r in run_records:
        if int(r.get("exit_code") or 0) != 0:
            continue
        grouped.setdefault(str(r["policy"]), []).append(r)

    summary_rows: list[dict[str, Any]] = []
    for policy in policies:
        rows = grouped.get(policy, [])
        m_wall, s_wall = _mean_std([float(r["mean_wall_sec"]) for r in rows if r.get("mean_wall_sec") is not None])
        p95, p95s = _mean_std([float(r["p95_wall_sec"]) for r in rows if r.get("p95_wall_sec") is not None])
        qual, quals = _mean_std(
            [float(r["quality_base_accept"]) for r in rows if r.get("quality_base_accept") is not None]
        )
        flow, flows = _mean_std(
            [float(r["flow_retained_ratio"]) for r in rows if r.get("flow_retained_ratio") is not None]
        )
        ver, vers = _mean_std([float(r["verify_round_sec"]) for r in rows if r.get("verify_round_sec") is not None])
        tps, tpss = _mean_std([float(r["verify_tps"]) for r in rows if r.get("verify_tps") is not None])
        summary_rows.append(
            {
                "policy": policy,
                "n_runs_ok": len(rows),
                "mean_wall_sec_mean": m_wall,
                "mean_wall_sec_std": s_wall,
                "p95_wall_sec_mean": p95,
                "p95_wall_sec_std": p95s,
                "quality_base_accept_mean": qual,
                "quality_base_accept_std": quals,
                "flow_retained_ratio_mean": flow,
                "flow_retained_ratio_std": flows,
                "verify_round_sec_mean": ver,
                "verify_round_sec_std": vers,
                "verify_tps_mean": tps,
                "verify_tps_std": tpss,
            }
        )

    summary_csv = Path(f"{out_prefix}_policy_summary.csv")
    summary_fields = [
        "policy",
        "n_runs_ok",
        "mean_wall_sec_mean",
        "mean_wall_sec_std",
        "p95_wall_sec_mean",
        "p95_wall_sec_std",
        "quality_base_accept_mean",
        "quality_base_accept_std",
        "flow_retained_ratio_mean",
        "flow_retained_ratio_std",
        "verify_round_sec_mean",
        "verify_round_sec_std",
        "verify_tps_mean",
        "verify_tps_std",
    ]
    with summary_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=summary_fields)
        w.writeheader()
        w.writerows(summary_rows)

    flow_png = Path(f"{out_prefix}_flow_vs_quality.png")
    tail_png = Path(f"{out_prefix}_tailp95_vs_quality.png")
    plotted_flow = _plot_tradeoff(
        summary_rows,
        flow_png,
        y_key="flow_retained_ratio",
        y_label="Flow proxy (mean retained_ratio)",
    )
    plotted_tail = _plot_tradeoff(
        summary_rows,
        tail_png,
        y_key="p95_wall_sec",
        y_label="Tail latency (P95 wall sec)",
    )

    summary_txt = Path(f"{out_prefix}_summary.txt")
    lines = [
        "MT-Bench tradeoff collection complete.",
        "",
        f"questions={qpath}",
        f"policies={','.join(policies)}",
        f"repeats={args.repeats}",
        f"stress_workers={args.stress_workers}",
        f"run_metrics={run_csv}",
        f"policy_summary={summary_csv}",
        f"flow_vs_quality_plot={flow_png if plotted_flow else 'skipped (no matplotlib or data)'}",
        f"tail_vs_quality_plot={tail_png if plotted_tail else 'skipped (no matplotlib or data)'}",
        "",
        "Quality proxy = weighted mean base_accept from aggregated action diagnostics.",
        "Flow proxy = weighted mean retained_ratio from aggregated action diagnostics.",
        "Tail latency = P95 of per-question time_total_wall_sec.",
    ]
    summary_txt.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print("\n".join(lines), flush=True)
    failed = any(int(r.get("exit_code") or 0) != 0 for r in run_records)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()

