"""
Run multiple `python -m local.mtbench_run` processes in parallel to stress the remote server
(GPU queue, HTTP latency, verify RTT).

Usage (from repo root):

  python -m local.run_mtbench_parallel --workers 4 -- \\
    --per-category 1 --quiet --out mtbench_times.csv

Each worker writes its own CSV under --out-dir (default: mtbench_parallel_runs/):
  mtbench_w0.csv, mtbench_w1.csv, ... and mtbench_w0.log, ...

Note: All workers share the same LocalConfig (e.g. server_base_url). Ensure the remote
can handle concurrent sessions (see server EAGLE_GPU_MAX_CONCURRENCY).
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _run_one(worker_id: int, out_dir: Path, mtbench_argv: list[str]) -> tuple[int, Path, Path]:
    root = _repo_root()
    out_csv = out_dir / f"mtbench_w{worker_id}.csv"
    answers = out_dir / f"answers_w{worker_id}.jsonl"
    cmd = [
        sys.executable,
        "-u",
        "-m",
        "local.mtbench_run",
        "--out",
        str(out_csv),
        "--answers-out",
        str(answers),
    ] + mtbench_argv
    proc = subprocess.run(
        cmd,
        cwd=str(root),
        capture_output=True,
        text=True,
    )
    log_path = out_dir / f"mtbench_w{worker_id}.log"
    log_path.write_text(
        proc.stdout + "\n--- stderr ---\n" + proc.stderr,
        encoding="utf-8",
    )
    return proc.returncode, out_csv, log_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Parallel mtbench_run workers to load the remote GPU server.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Number of concurrent mtbench_run processes (default: 4)",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("mtbench_parallel_runs"),
        help="Directory for per-worker CSV, answers JSONL, and logs",
    )
    parser.add_argument(
        "mtbench_args",
        nargs=argparse.REMAINDER,
        help="Pass-through args for each mtbench_run. Use -- before them, e.g. "
        "-- --per-category 1 --quiet",
    )
    args = parser.parse_args()
    extra = list(args.mtbench_args)
    if extra and extra[0] == "--":
        extra = extra[1:]

    args.out_dir.mkdir(parents=True, exist_ok=True)

    failed: list[tuple[int, Path]] = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = {
            pool.submit(_run_one, i, args.out_dir, extra): i
            for i in range(args.workers)
        }
        for fut in as_completed(futs):
            wid = futs[fut]
            code, csv_path, log_path = fut.result()
            if code != 0:
                failed.append((wid, log_path))
                print(f"[worker {wid}] exit={code} log={log_path}", file=sys.stderr)
            else:
                print(f"[worker {wid}] ok csv={csv_path}")

    print(f"Done. workers={args.workers} failed={len(failed)} out_dir={args.out_dir.resolve()}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
