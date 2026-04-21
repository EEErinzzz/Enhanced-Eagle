"""
Cross-over A/B timing: alternate run order to reduce time-drift bias.

Default: 2 rounds (A->B then B->A), each with --per-category 5.

Run from repo root:
  python -m local.mtbench_ab

Outputs:
  mtbench_ab_run_a.csv  (concatenated successful/error rows from all A rounds)
  mtbench_ab_run_b.csv  (concatenated successful/error rows from all B rounds)
"""

from __future__ import annotations

import argparse
import csv
import statistics
import subprocess
import sys
from pathlib import Path


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _read_rows(csv_path: Path) -> list[dict[str, str]]:
    with csv_path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _write_rows(csv_path: Path, rows: list[dict[str, str]]) -> None:
    fieldnames = [
        "question_id",
        "category",
        "num_turns",
        "per_turn_infer_sec_json",
        "per_turn_tokens_json",
        "time_sum_turns_sec",
        "time_total_wall_sec",
        "error",
    ]
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _parse_means(rows: list[dict[str, str]]) -> tuple[list[float], list[float]]:
    sums: list[float] = []
    walls: list[float] = []
    for row in rows:
        err = (row.get("error") or "").strip()
        if err:
            continue
        sums.append(float(row["time_sum_turns_sec"]))
        walls.append(float(row["time_total_wall_sec"]))
    return sums, walls


def main() -> None:
    parser = argparse.ArgumentParser(description="Cross-over MT-Bench mini-runs for A/B timing means")
    parser.add_argument(
        "--per-category",
        type=int,
        default=5,
        metavar="N",
        help="Up to N questions per MT-Bench category per run (default: 5)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Alternative: only first N questions total (passes through to mtbench_run)",
    )
    parser.add_argument(
        "--out-a",
        type=Path,
        default=Path("mtbench_ab_run_a.csv"),
        help="CSV for first run",
    )
    parser.add_argument(
        "--out-b",
        type=Path,
        default=Path("mtbench_ab_run_b.csv"),
        help="CSV for second run",
    )
    parser.add_argument(
        "--answers-a",
        type=Path,
        default=None,
        help="Optional JSONL for run A",
    )
    parser.add_argument(
        "--answers-b",
        type=Path,
        default=None,
        help="Optional JSONL for run B",
    )
    parser.add_argument(
        "--rounds",
        type=int,
        default=2,
        metavar="N",
        help="Number of A/B rounds (order alternates each round; default: 2)",
    )
    args = parser.parse_args()
    if args.rounds < 1:
        raise SystemExit("--rounds must be >= 1")

    root = _repo_root()
    py = sys.executable

    def run_once(label: str, out: Path, answers: Path | None) -> None:
        cmd = [py, "-m", "local.mtbench_run", "--quiet", "--out", str(out)]
        # A: baseline fixed Lx (no pruning, no LinUCB); B: LinUCB enabled.
        if label == "A":
            cmd.append("--no-linucb")
        else:
            cmd.append("--linucb")
        if args.limit is not None:
            cmd.extend(["--limit", str(args.limit)])
        else:
            cmd.extend(["--per-category", str(args.per_category)])
        if answers is not None:
            cmd.extend(["--answers-out", str(answers)])
        subprocess.check_call(cmd, cwd=root)

    path_a = args.out_a if args.out_a.is_absolute() else root / args.out_a
    path_b = args.out_b if args.out_b.is_absolute() else root / args.out_b

    all_a_rows: list[dict[str, str]] = []
    all_b_rows: list[dict[str, str]] = []
    paired_sum_deltas: list[float] = []
    paired_wall_deltas: list[float] = []

    for round_idx in range(args.rounds):
        round_no = round_idx + 1
        first, second = ("A", "B") if (round_idx % 2 == 0) else ("B", "A")
        order = [first, second]
        print(f"Round {round_no}: {order[0]} -> {order[1]}")

        round_rows: dict[str, list[dict[str, str]]] = {}
        for label in order:
            out_base = path_a if label == "A" else path_b
            out_round = out_base.with_name(
                f"{out_base.stem}_round{round_no}_{label.lower()}{out_base.suffix}"
            )
            answers_base = args.answers_a if label == "A" else args.answers_b
            answers_round = None
            if answers_base is not None:
                answers_path = answers_base if answers_base.is_absolute() else root / answers_base
                answers_round = answers_path.with_name(
                    f"{answers_path.stem}_round{round_no}_{label.lower()}{answers_path.suffix}"
                )
            run_once(label, out_round, answers_round)
            round_rows[label] = _read_rows(out_round)

        all_a_rows.extend(round_rows["A"])
        all_b_rows.extend(round_rows["B"])

        a_ok = {
            row["question_id"]: row
            for row in round_rows["A"]
            if not (row.get("error") or "").strip()
        }
        b_ok = {
            row["question_id"]: row
            for row in round_rows["B"]
            if not (row.get("error") or "").strip()
        }
        for qid in sorted(set(a_ok.keys()) & set(b_ok.keys())):
            paired_sum_deltas.append(
                float(b_ok[qid]["time_sum_turns_sec"]) - float(a_ok[qid]["time_sum_turns_sec"])
            )
            paired_wall_deltas.append(
                float(b_ok[qid]["time_total_wall_sec"]) - float(a_ok[qid]["time_total_wall_sec"])
            )

    _write_rows(path_a, all_a_rows)
    _write_rows(path_b, all_b_rows)

    sums_a, walls_a = _parse_means(all_a_rows)
    sums_b, walls_b = _parse_means(all_b_rows)

    def fmt(label: str, sums: list[float], walls: list[float]) -> None:
        if not sums:
            print(f"{label}: no successful rows")
            return
        print(f"{label}: n={len(sums)}")
        print(f"  mean time_sum_turns_sec: {statistics.mean(sums):.4f}")
        print(f"  mean time_total_wall_sec: {statistics.mean(walls):.4f}")
        if len(sums) > 1:
            print(f"  stdev time_sum_turns_sec: {statistics.stdev(sums):.4f}")
            print(f"  stdev time_total_wall_sec: {statistics.stdev(walls):.4f}")

    print()
    fmt("Run A", sums_a, walls_a)
    fmt("Run B", sums_b, walls_b)

    if sums_a and sums_b:
        print()
        print(
            "Delta (B - A): "
            f"mean_sum={statistics.mean(sums_b) - statistics.mean(sums_a):+.4f}s, "
            f"mean_wall={statistics.mean(walls_b) - statistics.mean(walls_a):+.4f}s"
        )
    if paired_sum_deltas and paired_wall_deltas:
        print()
        print(
            "Paired delta by question_id in each round (B - A): "
            f"mean_sum={statistics.mean(paired_sum_deltas):+.4f}s, "
            f"mean_wall={statistics.mean(paired_wall_deltas):+.4f}s, "
            f"n_pairs={len(paired_sum_deltas)}"
        )

    print(f"\nWrote: {path_a.resolve()}")
    print(f"Wrote: {path_b.resolve()}")


if __name__ == "__main__":
    main()
