"""
Run MT-Bench questions with the current split speculative pipeline; record per-question latency.

Expects `question.jsonl` in FastChat MT-Bench format: `turns` is a list of user messages
(one multi-turn round per element). Standard MT-Bench uses 2 strings; longer lists work the same way.

Usage (from repo root):
  python -m local.mtbench_run --out mtbench_times.csv
  python -m local.mtbench_run --questions EAGLE/data/mt_bench/question.jsonl --per-category 5

By default each question prints Turn1/Turn2 model text to stdout; use --quiet to disable.
Save full answers with: --answers-out mtbench_answers.jsonl
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import requests
from transformers import AutoTokenizer

from local.client import RemoteBaseClient
from local.config import LocalConfig
from local.draft_worker import LocalDraftWorker
from local.linucb import LinUCBAgent, LinUCBConfig
from local.speculative_generate import format_linucb_action_stats, run_speculative_generation


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _default_questions_path() -> Path:
    return _repo_root() / "EAGLE" / "data" / "mt_bench" / "question.jsonl"


def _truncate_for_print(text: str, max_chars: int) -> str:
    if max_chars <= 0 or len(text) <= max_chars:
        return text
    return (
        text[:max_chars]
        + f"\n... [truncated, {len(text) - max_chars} chars omitted; full text in --answers-out JSONL]"
    )


def _messages_to_prompt_ids(tokenizer, messages: List[Dict[str, str]]) -> List[int]:
    """
    Normalize tokenizer output to List[int]. BatchEncoding is not always a `dict` subclass;
    iterating it yields keys like 'input_ids', which must not be passed to int().
    """
    prompt_ids = tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True
    )
    if isinstance(prompt_ids, dict):
        prompt_ids = prompt_ids["input_ids"]
    if hasattr(prompt_ids, "input_ids"):
        prompt_ids = prompt_ids.input_ids
    if hasattr(prompt_ids, "tolist"):
        prompt_ids = prompt_ids.tolist()
    if prompt_ids and isinstance(prompt_ids[0], list):
        prompt_ids = prompt_ids[0]
    if not prompt_ids:
        raise ValueError("Chat template produced empty token list.")
    return [int(x) for x in prompt_ids]


def _one_turn(
    cfg: LocalConfig,
    client: RemoteBaseClient,
    draft: LocalDraftWorker,
    tokenizer,
    messages: List[Dict[str, str]],
    linucb_agent: LinUCBAgent | None,
    debug_metrics: Dict[str, Any] | None = None,
    print_progress: bool = False,
) -> Tuple[List[int], float]:
    prompt_ids = _messages_to_prompt_ids(tokenizer, messages)
    stop_token_ids: List[int] = []
    eos_id = getattr(tokenizer, "eos_token_id", None)
    if isinstance(eos_id, (list, tuple)):
        stop_token_ids.extend(int(x) for x in eos_id if x is not None)
    elif eos_id is not None:
        stop_token_ids.append(int(eos_id))
    draft.reset()
    session_id = client.create_session(
        use_mock=cfg.server_use_mock,
        model_name=cfg.server_base_model_path or None,
        ea_model_path=getattr(cfg, "server_ea_model_path", None),
        use_eagle3=cfg.use_eagle3,
        total_token=cfg.draft_total_token,
        depth=cfg.draft_depth,
        top_k=cfg.draft_top_k,
        threshold=cfg.draft_threshold,
        device=cfg.server_device,
        dtype=cfg.server_dtype,
        max_length=cfg.server_max_length,
    )
    try:
        out_ids, elapsed = run_speculative_generation(
            client,
            draft,
            session_id,
            prompt_ids,
            max_outer_steps=cfg.max_steps,
            max_output_tokens=cfg.max_output_tokens,
            linucb_agent=linucb_agent,
            linucb_lambda_bw=cfg.linucb_lambda_bw,
            linucb_lambda_accept=cfg.linucb_lambda_accept,
            linucb_target_accept=cfg.linucb_accept_target,
            linucb_accept_penalty_power=cfg.linucb_accept_penalty_power,
            linucb_low_accept_boost=cfg.linucb_low_accept_boost,
            linucb_rtt_ref_s=cfg.linucb_rtt_ref_s,
            linucb_rtt_bw_boost=cfg.linucb_rtt_bw_boost,
            linucb_feature_mode=cfg.linucb_feature_mode,
            hidden_transport=cfg.hidden_transport,
            stop_token_ids=stop_token_ids or None,
            debug_metrics=debug_metrics,
            print_progress=print_progress,
        )
        return out_ids, elapsed
    finally:
        client.close(session_id)


def _run_question(
    cfg: LocalConfig,
    client: RemoteBaseClient,
    draft: LocalDraftWorker,
    tokenizer,
    turns: List[str],
    linucb_agent: LinUCBAgent | None,
    print_progress: bool = False,
) -> Tuple[List[str], List[float], List[int], Dict[str, Dict[str, float]]]:
    """
    Multi-turn: for each user string in `turns`, append user message, run one generation,
    append assistant reply to `messages` for the next round.

    Returns (answers, per_turn_infer_sec, per_turn_num_tokens).
    """
    if len(turns) < 1:
        raise ValueError("Each question needs at least one user turn in `turns`")

    messages: List[Dict[str, str]] = []
    answers: List[str] = []
    infer_times: List[float] = []
    token_counts: List[int] = []
    per_action_totals: Dict[str, Dict[str, float]] = {}

    for user_content in turns:
        messages.append({"role": "user", "content": user_content})
        turn_metrics: Dict[str, Any] = {}
        out_ids, ti = _one_turn(
            cfg,
            client,
            draft,
            tokenizer,
            messages,
            linucb_agent,
            debug_metrics=turn_metrics,
            print_progress=print_progress,
        )
        for action, stats in (turn_metrics.get("actions") or {}).items():
            agg = per_action_totals.setdefault(
                action,
                {
                    "rounds": 0.0,
                    "base_accept_sum": 0.0,
                    "retained_sum": 0.0,
                    "verify_sec_sum": 0.0,
                    "produced_tokens_sum": 0.0,
                },
            )
            for key in agg.keys():
                agg[key] += float(stats.get(key, 0.0))
        text = tokenizer.decode(out_ids, skip_special_tokens=cfg.skip_special_tokens)
        messages.append({"role": "assistant", "content": text})
        answers.append(text)
        infer_times.append(ti)
        token_counts.append(len(out_ids))

    return answers, infer_times, token_counts, per_action_totals


def _looks_like_oom(exc: Exception) -> bool:
    text = str(exc).lower()
    return "out of memory" in text or "cuda out of memory" in text or "oom" in text


def main() -> None:
    parser = argparse.ArgumentParser(description="MT-Bench timing with split EAGLE inference")
    parser.add_argument(
        "--questions",
        type=Path,
        default=_default_questions_path(),
        help="Path to question.jsonl",
    )
    parser.add_argument("--out", type=Path, default=Path("mtbench_times.csv"), help="CSV output path")
    parser.add_argument("--answers-out", type=Path, default=None, help="Optional JSONL of model answers")
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Do not print generated text (timing lines only)",
    )
    parser.add_argument(
        "--max-print-chars",
        type=int,
        default=0,
        help="Truncate printed answer text per turn (0 = print full text)",
    )
    parser.add_argument("--limit", type=int, default=None, help="Only first N questions (ignored if --per-category is set)")
    parser.add_argument(
        "--per-category",
        type=int,
        default=None,
        metavar="N",
        help="Run up to N questions per category (file order); overrides --limit when set",
    )
    parser.add_argument(
        "--categories",
        type=str,
        default=None,
        help="Comma-separated categories to include (e.g. writing,reasoning)",
    )
    parser.add_argument(
        "--oom-retry",
        type=int,
        default=1,
        help="When OOM-like errors occur, call /admin/reset then retry this question N times",
    )
    parser.add_argument(
        "--progress",
        action="store_true",
        help="Print per-step speculative progress to diagnose stalls",
    )
    linucb_group = parser.add_mutually_exclusive_group()
    linucb_group.add_argument(
        "--linucb",
        action="store_true",
        help="Force-enable LinUCB compression policy (overrides LocalConfig)",
    )
    linucb_group.add_argument(
        "--no-linucb",
        action="store_true",
        help="Disable LinUCB and use fixed Lx compression (ratio=1.0; no pruning)",
    )
    args = parser.parse_args()

    cfg = LocalConfig()
    if args.linucb:
        cfg.use_linucb_compression = True
    elif args.no_linucb:
        cfg.use_linucb_compression = False

    cat_filter: Optional[set[str]] = None
    if args.categories:
        cat_filter = {c.strip() for c in args.categories.split(",") if c.strip()}

    rows: List[Dict[str, Any]] = []
    answer_records: List[Dict[str, Any]] = []
    global_action_totals: Dict[str, Dict[str, float]] = {}

    client = RemoteBaseClient(
        cfg.server_base_url,
        create_session_timeout_s=cfg.create_session_timeout_s,
        prefill_timeout_s=cfg.prefill_timeout_s,
        tree_decode_timeout_s=cfg.tree_decode_timeout_s,
        commit_timeout_s=cfg.commit_timeout_s,
        close_timeout_s=cfg.close_timeout_s,
    )

    tokenizer_source = cfg.tokenizer_path or cfg.local_base_model_path
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_source, use_fast=False)
    if not hasattr(tokenizer, "apply_chat_template"):
        raise SystemExit("Tokenizer must support apply_chat_template for MT-Bench.")

    draft = LocalDraftWorker(
        top_k=cfg.draft_top_k if cfg.use_eagle_draft else cfg.top_k,
        tree_depth=cfg.draft_depth if cfg.use_eagle_draft else cfg.tree_depth,
        use_eagle=cfg.use_eagle_draft,
        use_eagle3=cfg.use_eagle3,
        ea_model_path=cfg.local_ea_model_path,
        base_model_path=cfg.local_base_model_path,
        total_token=cfg.draft_total_token,
        depth=cfg.draft_depth,
        threshold=cfg.draft_threshold,
        device=cfg.local_draft_device,
        compute_dtype=cfg.local_draft_dtype,
    )
    linucb_agent = None
    if cfg.use_linucb_compression:
        linucb_agent = LinUCBAgent(
            LinUCBConfig(
                alpha=cfg.linucb_alpha,
                feature_mode=cfg.linucb_feature_mode,
                include_lx_action=True,
                l3_min_verify_s=cfg.linucb_l3_min_verify_s,
            )
        )

    if not args.questions.is_file():
        raise SystemExit(f"Questions file not found: {args.questions}")

    with args.questions.open("r", encoding="utf-8") as f:
        raw_lines = f.readlines()

    if args.per_category is not None:
        selected: List[str] = []
        per_cat_counts: Dict[str, int] = defaultdict(int)
        for raw in raw_lines:
            s = raw.strip()
            if not s:
                continue
            obj = json.loads(s)
            category = obj["category"]
            if cat_filter is not None and category not in cat_filter:
                continue
            if per_cat_counts[category] >= args.per_category:
                continue
            per_cat_counts[category] += 1
            selected.append(s)
        lines = selected
    elif args.limit is not None:
        lines = [x.strip() for x in raw_lines[: args.limit]]
    else:
        lines = [x.strip() for x in raw_lines]

    for line in lines:
        if not line:
            continue
        obj = json.loads(line)
        qid = obj["question_id"]
        category = obj["category"]
        turns = obj["turns"]
        if cat_filter is not None and category not in cat_filter:
            continue

        t_start = time.perf_counter()
        err = ""
        answers: List[str] = []
        infer_times: List[float] = []
        token_counts: List[int] = []
        question_action_totals: Dict[str, Dict[str, float]] = {}
        attempts_left = args.oom_retry + 1
        while attempts_left > 0:
            try:
                answers, infer_times, token_counts, question_action_totals = _run_question(
                    cfg, client, draft, tokenizer, turns, linucb_agent, print_progress=args.progress
                )
                err = ""
                break
            except Exception as exc:
                err = str(exc)
                attempts_left -= 1
                if attempts_left <= 0 or not _looks_like_oom(exc):
                    break
                print(
                    f"qid={qid} OOM detected, calling /admin/reset and retrying "
                    f"({attempts_left} retries left)"
                )
                try:
                    client.admin_reset()
                    time.sleep(2.0)
                except requests.RequestException as reset_exc:
                    err = f"{err} | admin_reset_failed: {reset_exc}"
                    break
        total_wall = time.perf_counter() - t_start

        sum_infer = sum(infer_times) if infer_times else float("nan")
        row = {
            "question_id": qid,
            "category": category,
            "num_turns": len(turns),
            # JSON arrays: same order as `turns` / assistant replies.
            "per_turn_infer_sec_json": json.dumps([round(t, 4) for t in infer_times]) if infer_times else "",
            "per_turn_tokens_json": json.dumps(token_counts) if token_counts else "",
            "time_sum_turns_sec": (f"{sum_infer:.4f}" if infer_times else ""),
            "time_total_wall_sec": f"{total_wall:.4f}",
            "error": err,
        }
        rows.append(row)
        answer_records.append(
            {
                "question_id": qid,
                "category": category,
                "num_turns": len(turns),
                "answers": answers,
                "per_turn_infer_sec": infer_times,
                "per_turn_num_tokens": token_counts,
            }
        )
        infer_bracket = (
            "[" + ", ".join(f"{t:.2f}s" for t in infer_times) + "]" if infer_times else "[]"
        )
        print(
            f"qid={qid} category={category} turns={len(turns)} "
            f"wall={total_wall:.2f}s sum_infer={sum_infer:.2f}s per_turn={infer_bracket}"
        )
        if not err and question_action_totals:
            print(f"  actions: {format_linucb_action_stats(question_action_totals)}")
            for action, stats in question_action_totals.items():
                agg = global_action_totals.setdefault(
                    action,
                    {
                        "rounds": 0.0,
                        "base_accept_sum": 0.0,
                        "retained_sum": 0.0,
                        "verify_sec_sum": 0.0,
                        "produced_tokens_sum": 0.0,
                    },
                )
                for key in agg.keys():
                    agg[key] += float(stats.get(key, 0.0))
        if not err and not args.quiet:
            for ti, (ans, nt) in enumerate(zip(answers, token_counts), start=1):
                show = _truncate_for_print(ans, args.max_print_chars)
                print(f"  [Turn {ti}] ({nt} tokens)\n{show}\n")
            print("  " + "-" * 72)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as csvfile:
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
        w = csv.DictWriter(csvfile, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)

    if args.answers_out:
        args.answers_out.parent.mkdir(parents=True, exist_ok=True)
        with args.answers_out.open("w", encoding="utf-8") as af:
            for rec in answer_records:
                af.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # Summary
    ok_times = [float(r["time_total_wall_sec"]) for r in rows if not r["error"]]
    if ok_times:
        print("\n--- Summary ---")
        print(f"questions_ok: {len(ok_times)} / {len(rows)}")
        print(f"mean time_total_wall_sec: {statistics.mean(ok_times):.4f}")
        if len(ok_times) > 1:
            print(f"stdev time_total_wall_sec: {statistics.stdev(ok_times):.4f}")

        by_cat: Dict[str, List[float]] = defaultdict(list)
        for r in rows:
            if r["error"]:
                continue
            by_cat[r["category"]].append(float(r["time_total_wall_sec"]))
        print("\nMean time_total_wall_sec by category:")
        for cat in sorted(by_cat.keys()):
            vals = by_cat[cat]
            print(f"  {cat}: {statistics.mean(vals):.4f}s (n={len(vals)})")
        if global_action_totals:
            print("\nAction diagnostics (aggregated across all successful questions):")
            print("  " + format_linucb_action_stats(global_action_totals))

    print(f"\nWrote: {args.out.resolve()}")
    if args.answers_out:
        print(f"Answers: {args.answers_out.resolve()}")


if __name__ == "__main__":
    main()
