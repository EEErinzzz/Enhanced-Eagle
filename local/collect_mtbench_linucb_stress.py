"""
Collect paired MT-Bench runs for fixed Lx vs LinUCB under optional background load.

Use case: high-stress regime where you expect LinUCB to beat fixed Lx on wall time
while keeping accept (proxy: per-round base accept from printed stats) reasonable.

Background stress: spawns `--stress-workers` bash loops, each repeatedly running
`python -m local.mtbench_run --limit 1 --quiet` so the remote GPU stays busy.

Usage (from repo root):

  # Full 8-category stress + paired A/B (adjust paths as needed)
  python -m local.collect_mtbench_linucb_stress \\
    --stress-workers 6 \\
    --per-category 2 \\
    --out-prefix results/mtbench_stress_ab

  # Extra mtbench flags after `--`
  python -m local.collect_mtbench_linucb_stress --stress-workers 4 --per-category 2 -- \\
    --oom-retry 0

  # No background stress (sanity / low-pressure baseline)
  python -m local.collect_mtbench_linucb_stress --stress-workers 0 --per-category 2

Outputs:
  {out-prefix}_Lx.csv, {out-prefix}_Lx.jsonl
  {out-prefix}_LinUCB.csv, {out-prefix}_LinUCB.jsonl
  {out-prefix}_Lx_mtbench.log, {out-prefix}_LinUCB_mtbench.log  (full mtbench stdout/stderr)
  {out-prefix}_summary.txt   (mean wall / sum_turns / weighted mean_base_accept + paired deltas)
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


def _parse_float(s: str) -> float | None:
    s = (s or "").strip()
    if not s:
        return None
    try:
        return float(s)
    except ValueError:
        return None


def _summarize_csv(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {"error": f"missing {path}"}
    walls: list[float] = []
    sums: list[float] = []
    qids: list[str] = []
    with path.open(newline="", encoding="utf-8") as f:
        r = csv.DictReader(f)
        for row in r:
            if row.get("error"):
                continue
            w = _parse_float(row.get("time_total_wall_sec", "") or "")
            s = _parse_float(row.get("time_sum_turns_sec", "") or "")
            if w is not None:
                walls.append(w)
            if s is not None:
                sums.append(s)
            qids.append(str(row.get("question_id", "")))
    out: dict[str, Any] = {
        "n": len(walls),
        "mean_wall": statistics.mean(walls) if walls else None,
        "stdev_wall": statistics.stdev(walls) if len(walls) > 1 else 0.0,
        "mean_sum_turns": statistics.mean(sums) if sums else None,
        "stdev_sum_turns": statistics.stdev(sums) if len(sums) > 1 else 0.0,
        "question_ids": qids,
    }
    return out


def _mean_base_accept_from_aggregated_stdout(stdout: str) -> float | None:
    """
    Parse mtbench_run final block:
      Action diagnostics (aggregated across all successful questions):
        Lx:share=..% n=.. base=.. | L0:...
    Returns weighted mean base accept: sum(n_i * base_i) / sum(n_i).
    """
    key = "Action diagnostics (aggregated across all successful questions):"
    if key not in stdout:
        return None
    tail = stdout.split(key, 1)[1]
    for raw in tail.splitlines():
        line = raw.strip()
        if not line:
            continue
        if "base=" not in line or "share=" not in line:
            continue
        matches = re.findall(
            r"([A-Za-z0-9]+):share=(\d+)% n=(\d+) base=([\d.]+)",
            line,
        )
        if not matches:
            continue
        total_n = sum(int(m[2]) for m in matches)
        if total_n <= 0:
            return None
        weighted = sum(int(m[2]) * float(m[3]) for m in matches)
        return weighted / total_n
    return None


def _paired_delta(
    path_a: Path, path_b: Path, field: str
) -> dict[str, Any]:
    """Paired delta B - A by question_id on a numeric CSV column."""
    def load(p: Path) -> dict[str, float]:
        m: dict[str, float] = {}
        with p.open(newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if row.get("error"):
                    continue
                qid = str(row.get("question_id", ""))
                v = _parse_float(row.get(field, "") or "")
                if qid and v is not None:
                    m[qid] = v
        return m

    a = load(path_a)
    b = load(path_b)
    common = sorted(set(a) & set(b))
    if not common:
        return {"n_pairs": 0, "mean_delta": None}
    deltas = [b[q] - a[q] for q in common]
    return {
        "n_pairs": len(common),
        "mean_delta": statistics.mean(deltas),
        "stdev_delta": statistics.stdev(deltas) if len(deltas) > 1 else 0.0,
    }


def _start_stress_workers(
    root: Path,
    n: int,
    log_dir: Path,
) -> list[subprocess.Popen]:
    """Start n bash loops; each runs mtbench single-question repeatedly."""
    procs: list[subprocess.Popen] = []
    py = sys.executable
    log_dir.mkdir(parents=True, exist_ok=True)
    for i in range(n):
        out_tmp = log_dir / f"_stress_worker_{i}.csv"
        # Loop forever until process group is killed.
        inner = (
            f"cd {root!s} && "
            f"while true; do "
            f"{py!s} -u -m local.mtbench_run --limit 1 --quiet --out {out_tmp!s} "
            f"|| true; sleep 1; done"
        )
        # New session per worker so Ctrl+C does not kill children only on some shells.
        if sys.platform == "win32":
            proc = subprocess.Popen(
                ["cmd", "/c", inner],
                cwd=str(root),
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        else:
            proc = subprocess.Popen(
                ["/bin/bash", "-lc", inner],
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


def main() -> None:
    root = _repo_root()
    parser = argparse.ArgumentParser(
        description="Paired MT-Bench: fixed Lx (--no-linucb) vs LinUCB under optional stress.",
    )
    parser.add_argument(
        "--stress-workers",
        type=int,
        default=6,
        help="Number of background mtbench loops (0 = no stress). Default: 6",
    )
    parser.add_argument(
        "--stress-warmup-s",
        type=float,
        default=15.0,
        help="Seconds to wait after starting stress before Run A. Default: 15",
    )
    parser.add_argument(
        "--questions",
        type=Path,
        default=None,
        help="question.jsonl path (default: EAGLE/data/mt_bench/question.jsonl)",
    )
    parser.add_argument("--per-category", type=int, default=None)
    parser.add_argument("--categories", type=str, default=None)
    parser.add_argument(
        "--out-prefix",
        type=Path,
        default=Path("mtbench_linucb_stress_ab"),
        help="Prefix for CSV/JSONL/summary; parent dirs are created",
    )
    parser.add_argument("--quiet", action="store_true", help="Pass --quiet to mtbench_run")
    args, passthrough = parser.parse_known_args()
    extra = list(passthrough)
    if extra and extra[0] == "--":
        extra = extra[1:]

    args.out_prefix.parent.mkdir(parents=True, exist_ok=True)
    prefix = args.out_prefix
    lx_csv = Path(f"{prefix}_Lx.csv")
    lx_jsonl = Path(f"{prefix}_Lx.jsonl")
    ucb_csv = Path(f"{prefix}_LinUCB.csv")
    ucb_jsonl = Path(f"{prefix}_LinUCB.jsonl")
    summary_path = Path(f"{prefix}_summary.txt")

    qpath = args.questions
    if qpath is None:
        qpath = root / "EAGLE" / "data" / "mt_bench" / "question.jsonl"

    base_mt = [
        sys.executable,
        "-u",
        "-m",
        "local.mtbench_run",
        "--questions",
        str(qpath),
    ]
    if args.per_category is not None:
        base_mt.extend(["--per-category", str(args.per_category)])
    if args.categories:
        base_mt.extend(["--categories", args.categories])
    if args.quiet:
        base_mt.append("--quiet")
    base_mt.extend(extra)

    stress_procs: list[subprocess.Popen] = []
    stress_log = prefix.parent / f"{prefix.name}_stress_logs"
    lx_log = Path(f"{prefix}_Lx_mtbench.log")
    ucb_log = Path(f"{prefix}_LinUCB_mtbench.log")
    code_lx = -1
    code_ucb = -1
    out_lx = ""
    out_ucb = ""
    try:
        if args.stress_workers > 0:
            print(
                f"Starting {args.stress_workers} background stress workers "
                f"(limit 1 question per iteration). Warmup {args.stress_warmup_s}s...",
                flush=True,
            )
            stress_procs = _start_stress_workers(root, args.stress_workers, stress_log)
            time.sleep(max(0.0, float(args.stress_warmup_s)))

        def run_mtbench(
            out_csv: Path, answers: Path, linucb_flag: str | None, log_path: Path
        ) -> tuple[int, str]:
            cmd = base_mt + ["--out", str(out_csv), "--answers-out", str(answers)]
            if linucb_flag == "no":
                cmd.append("--no-linucb")
            elif linucb_flag == "yes":
                cmd.append("--linucb")
            print(f"\n>>> {' '.join(cmd)}\n", flush=True)
            proc = subprocess.run(
                cmd,
                cwd=str(root),
                capture_output=True,
                text=True,
            )
            full = (proc.stdout or "") + ("\n--- stderr ---\n" + proc.stderr if proc.stderr else "")
            log_path.write_text(full, encoding="utf-8")
            if proc.stdout:
                sys.stdout.write(proc.stdout)
                sys.stdout.flush()
            if proc.stderr:
                sys.stderr.write(proc.stderr)
                sys.stderr.flush()
            return proc.returncode, proc.stdout or ""

        code_lx, out_lx = run_mtbench(lx_csv, lx_jsonl, "no", lx_log)
        code_ucb, out_ucb = run_mtbench(ucb_csv, ucb_jsonl, "yes", ucb_log)
    finally:
        if stress_procs:
            print("Stopping stress workers...", flush=True)
            _stop_stress_workers(stress_procs)

    s_lx = _summarize_csv(lx_csv)
    s_ucb = _summarize_csv(ucb_csv)
    d_wall = _paired_delta(lx_csv, ucb_csv, "time_total_wall_sec")
    d_sum = _paired_delta(lx_csv, ucb_csv, "time_sum_turns_sec")

    base_lx = _mean_base_accept_from_aggregated_stdout(out_lx)
    base_ucb = _mean_base_accept_from_aggregated_stdout(out_ucb)
    d_base = None
    if base_lx is not None and base_ucb is not None:
        d_base = base_ucb - base_lx

    lines = [
        "Paired MT-Bench (LinUCB - Lx), positive delta means LinUCB slower unless noted.",
        "",
        f"stress_workers={args.stress_workers}",
        f"Lx exit_code={code_lx} LinUCB exit_code={code_ucb}",
        "",
        "[Lx]",
        f"  mean time_total_wall_sec: {s_lx.get('mean_wall')}",
        f"  mean time_sum_turns_sec:  {s_lx.get('mean_sum_turns')}",
        f"  mean_base_accept (weighted by verify rounds): {base_lx}",
        "",
        "[LinUCB]",
        f"  mean time_total_wall_sec: {s_ucb.get('mean_wall')}",
        f"  mean time_sum_turns_sec:  {s_ucb.get('mean_sum_turns')}",
        f"  mean_base_accept (weighted by verify rounds): {base_ucb}",
        "",
        "[Paired delta LinUCB - Lx] (same question_id)",
        f"  wall: mean_delta={d_wall.get('mean_delta')} n_pairs={d_wall.get('n_pairs')}",
        f"  sum_turns: mean_delta={d_sum.get('mean_delta')} n_pairs={d_sum.get('n_pairs')}",
        f"  mean_base_accept: delta={d_base}  (positive => LinUCB higher accept on average)",
        "",
        "Interpretation: negative mean_delta on wall/sum_turns => LinUCB faster.",
        "mean_base_accept uses the aggregated Action diagnostics line from mtbench stdout "
        "(sum_i n_i*base_i / sum_i n_i). If missing, run produced no global action block.",
        "",
        f"files:\n  {lx_csv}\n  {lx_jsonl}\n  {ucb_csv}\n  {ucb_jsonl}\n  {lx_log}\n  {ucb_log}",
    ]
    text = "\n".join(lines) + "\n"
    summary_path.write_text(text, encoding="utf-8")
    print(text, flush=True)

    sys.exit(0 if code_lx == 0 and code_ucb == 0 else 1)


if __name__ == "__main__":
    main()
