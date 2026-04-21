"""
Shared speculative decoding loop (local draft + remote verify) used by main and benchmarks.
"""

from __future__ import annotations

import base64
import time
from typing import Any, Dict, List, Tuple

import requests
import torch

from local.client import RemoteBaseClient
from local.draft_worker import LocalDraftWorker
from local.linucb import LinUCBAgent, build_context_vector


def format_linucb_action_stats(stats: Dict[str, Dict[str, float]]) -> str:
    """Format per-action share / mean base accept / retained / mean verify RTT / tps (same as mtbench_run)."""
    if not stats:
        return "no verify stats"
    total_rounds = sum(v["rounds"] for v in stats.values())
    parts: List[str] = []
    for action in sorted(stats.keys()):
        v = stats[action]
        rounds = max(v["rounds"], 1.0)
        share = (v["rounds"] / total_rounds * 100.0) if total_rounds > 0 else 0.0
        mean_base_accept = v["base_accept_sum"] / rounds
        mean_retained = v["retained_sum"] / rounds
        mean_verify = v["verify_sec_sum"] / rounds
        tps = v["produced_tokens_sum"] / max(v["verify_sec_sum"], 1e-9)
        parts.append(
            f"{action}:share={share:.0f}% n={int(v['rounds'])} "
            f"base={mean_base_accept:.2f} ret={mean_retained:.3f} verify={mean_verify:.3f}s tps={tps:.3f}"
        )
    return " | ".join(parts)


def _unpack_fp16_b64(b64: str, rows: int, dim: int) -> List[List[float]]:
    raw = base64.b64decode(b64.encode("ascii"))
    t = torch.frombuffer(bytearray(raw), dtype=torch.float16).reshape(rows, dim)
    return t.float().tolist()


def _unpack_int8_b64(b64: str, rows: int, dim: int, scale: float) -> List[List[float]]:
    raw = base64.b64decode(b64.encode("ascii"))
    q = torch.frombuffer(bytearray(raw), dtype=torch.int8).reshape(rows, dim).float()
    return (q * (float(scale) / 127.0)).tolist()


def _reconstruct_hidden_states_from_sparse(payload: dict) -> List[List[float]]:
    if payload.get("accepted_hidden_states") is not None:
        return payload["accepted_hidden_states"]
    transport = (payload.get("hidden_transport") or "").lower()
    b64 = payload.get("accepted_hidden_b64")
    if b64 and transport in ("fp16_b64", "int8_b64"):
        rows = int(payload.get("hidden_num_rows", 0))
        dim = int(payload.get("hidden_dim", 0))
        if rows > 0 and dim > 0:
            if transport == "int8_b64":
                scale = float(payload.get("int8_scale") or 1.0)
                return _unpack_int8_b64(b64, rows, dim, scale)
            return _unpack_fp16_b64(b64, rows, dim)
    indices = payload.get("accepted_hidden_sparse_indices") or []
    values = payload.get("accepted_hidden_sparse_values") or []
    hidden_dim = int(payload.get("hidden_dim", 0))
    if not indices or hidden_dim <= 0:
        return []
    dense_rows: List[List[float]] = []
    for row_idx, row_indices in enumerate(indices):
        row = [0.0] * hidden_dim
        row_values = values[row_idx] if row_idx < len(values) else []
        for j, col in enumerate(row_indices):
            if 0 <= int(col) < hidden_dim and j < len(row_values):
                row[int(col)] = float(row_values[j])
        dense_rows.append(row)
    return dense_rows


def run_speculative_generation(
    client: RemoteBaseClient,
    draft: LocalDraftWorker,
    session_id: str,
    prompt_ids: List[int],
    *,
    max_outer_steps: int,
    max_output_tokens: int,
    linucb_agent: LinUCBAgent | None = None,
    linucb_lambda_bw: float = 0.5,
    linucb_lambda_accept: float = 0.8,
    linucb_target_accept: float = 2.0,
    linucb_accept_penalty_power: float = 2.0,
    linucb_low_accept_boost: float = 1.0,
    linucb_rtt_ref_s: float = 1.3,
    linucb_rtt_bw_boost: float = 1.0,
    linucb_feature_mode: str = "all",
    hidden_transport: str = "int8_b64",
    stop_token_ids: List[int] | None = None,
    debug_metrics: Dict[str, Any] | None = None,
    print_linucb_stats: bool = False,
    print_progress: bool = False,
) -> Tuple[List[int], float]:
    """
    Run one continuation from a full prompt (already tokenized).

    Returns (generated_token_ids from verifier, wall_time_seconds).
    """
    t0 = time.perf_counter()
    if print_progress:
        print(f"[spec] session={session_id} prefill start (prompt_len={len(prompt_ids)})")
    prefill_out = client.prefill(session_id, prompt_ids)
    if print_progress:
        print("[spec] prefill done")
    # Each round we pass only the NEW hidden states from the latest verify.
    # The draft's stable_kv caches the prefix, so it only needs to process
    # the incremental positions.  Accumulating all hidden is WRONG because
    # fc(cat(embed, hidden)) requires embed and hidden to have the same
    # seq-length, and stable_kv slices input_ids to [kv_len:] which only
    # covers the new positions.
    current_hidden: List[List[float]] = prefill_out["hidden_states"]
    output_tokens: List[int] = [prefill_out["next_token"]]
    input_ids = prompt_ids + output_tokens
    stop_ids = {int(t) for t in (stop_token_ids or [])}
    last_context = build_context_vector(0.0, 0.0, 1.0, linucb_feature_mode)
    last_verify_sec = float(linucb_rtt_ref_s)
    action_stats: Dict[str, Dict[str, float]] = {}

    for step in range(max_outer_steps):
        draft_tokens, tree_position_ids, retrieve_indices, parent_indices = draft.propose_tree(
            current_hidden, input_ids
        )
        try:
            compression_action = "Lx"
            if linucb_agent is not None:
                compression_action = linucb_agent.select_action(last_context, verify_s=last_verify_sec)
            if print_progress:
                print(
                    f"[spec] step={step + 1} verify start "
                    f"(tree_nodes={len(draft_tokens)}, input_len={len(input_ids)})"
                )
            _t_verify = time.perf_counter()
            verify_out = client.verify_commit(
                session_id=session_id,
                tree_candidates=draft_tokens,
                tree_position_ids=tree_position_ids,
                retrieve_indices=retrieve_indices,
                parent_indices=parent_indices,
                compression_action=compression_action,
                hidden_transport=hidden_transport,
            )
            verify_round_sec = time.perf_counter() - _t_verify
            last_verify_sec = float(verify_round_sec)
            retained_ratio = float(verify_out["retained_ratio"])
            newly_accepted = verify_out["newly_accepted_tokens"]
            hit_stop = False
            if stop_ids:
                for i, tok in enumerate(newly_accepted):
                    if int(tok) in stop_ids:
                        newly_accepted = newly_accepted[: i + 1]
                        hit_stop = True
                        break
            # 树接受长度：以服务端 accept_length 为准（与 len(newly_accepted) 一致；accept_length=0 时后者必为空）
            accept_len_api = float(verify_out.get("accept_length", len(newly_accepted)))
            base_accept_len = accept_len_api
            produced_tokens = base_accept_len + 1.0
            output_tokens.extend(newly_accepted)
            input_ids.extend(newly_accepted)
            if hit_stop:
                if print_progress:
                    print(
                        f"[spec] step={step + 1} stop token accepted "
                        f"(accepted={len(newly_accepted)}, total_out={len(output_tokens)})"
                    )
                break
            next_token = int(verify_out["next_token"])
            output_tokens.append(next_token)
            input_ids.append(next_token)
            if stop_ids and next_token in stop_ids:
                if print_progress:
                    print(f"[spec] step={step + 1} stop token predicted")
                break
            if print_progress:
                print(
                    f"[spec] step={step + 1} verify done "
                    f"(accepted={len(newly_accepted)}, total_out={len(output_tokens)}, rtt={verify_round_sec:.2f}s)"
                )
            # Replace current_hidden with ONLY the new accepted hidden states.
            # stable_kv inside the draft model caches the prefix context;
            # we only need the incremental positions for the next round.
            new_hidden = _reconstruct_hidden_states_from_sparse(verify_out)
            if new_hidden:
                current_hidden = new_hidden
            s = action_stats.setdefault(
                compression_action,
                {
                    "rounds": 0.0,
                    "base_accept_sum": 0.0,
                    "retained_sum": 0.0,
                    "verify_sec_sum": 0.0,
                    "produced_tokens_sum": 0.0,
                },
            )
            s["rounds"] += 1.0
            s["base_accept_sum"] += base_accept_len
            s["retained_sum"] += retained_ratio
            s["verify_sec_sum"] += float(verify_round_sec)
            s["produced_tokens_sum"] += produced_tokens
            # Online reward with dynamic priorities:
            # - low accept_length => stronger penalty (prefer less compression)
            # - high RTT => stronger bandwidth pressure (prefer more compression)
            if linucb_agent is not None:
                verify_s = max(float(verify_round_sec), 1e-6)
                tps = produced_tokens / verify_s
                accept_deficit = max(0.0, float(linucb_target_accept) - base_accept_len)
                low_accept_factor = 1.0 + linucb_low_accept_boost * accept_deficit
                accept_penalty = (
                    linucb_lambda_accept
                    * low_accept_factor
                    * (accept_deficit ** max(float(linucb_accept_penalty_power), 1.0))
                )
                rtt_excess = max(0.0, verify_s / max(linucb_rtt_ref_s, 1e-6) - 1.0)
                bw_weight = linucb_lambda_bw * (1.0 + linucb_rtt_bw_boost * rtt_excess)
                reward = tps - accept_penalty - bw_weight * retained_ratio
                linucb_agent.update(compression_action, last_context, reward)
                last_context = build_context_vector(
                    float(verify_out["entropy"]),
                    float(verify_out["varentropy"]),
                    float(verify_out["top1_confidence"]),
                    linucb_feature_mode,
                )
        except requests.HTTPError as exc:
            if exc.response is None or exc.response.status_code != 404:
                raise
            decode_out = client.tree_decode(
                session_id=session_id,
                tree_candidates=draft_tokens,
                tree_position_ids=tree_position_ids,
                retrieve_indices=retrieve_indices,
                parent_indices=parent_indices,
            )
            draft_tokens_t = torch.tensor(draft_tokens, dtype=torch.long)
            retrieve_indices_t = torch.tensor(retrieve_indices, dtype=torch.long)
            padded = torch.cat([draft_tokens_t, torch.tensor([-1], dtype=torch.long)], dim=0)
            safe_retrieve_indices_t = retrieve_indices_t.clone()
            safe_retrieve_indices_t[safe_retrieve_indices_t < 0] = padded.shape[0] - 1
            candidates_t = padded[safe_retrieve_indices_t]
            candidates = candidates_t.tolist()
            best_candidate, accept_length = draft.evaluate_posterior(
                decode_out["logits_by_path"], candidates
            )
            commit_out = client.commit(
                session_id=session_id,
                candidates=candidates,
                best_candidate=best_candidate,
                accept_length=accept_length,
                retrieve_indices=retrieve_indices,
            )
            committed_tokens = commit_out["committed_tokens"]
            newly_accepted = committed_tokens[1:] if committed_tokens else []
            hit_stop = False
            if stop_ids:
                for i, tok in enumerate(newly_accepted):
                    if int(tok) in stop_ids:
                        newly_accepted = newly_accepted[: i + 1]
                        hit_stop = True
                        break
            output_tokens.extend(newly_accepted)
            input_ids.extend(newly_accepted)
            if hit_stop:
                break
            next_token_logits = torch.tensor(commit_out["next_token_logits"], dtype=torch.float32)
            next_token = int(torch.argmax(next_token_logits).item())
            output_tokens.append(next_token)
            input_ids.append(next_token)
            if stop_ids and next_token in stop_ids:
                break
            hidden_state_new = torch.tensor(decode_out["hidden_states"], dtype=torch.float32).unsqueeze(0)
            retrieve_indices_for_hidden = retrieve_indices_t.clone()
            retrieve_indices_for_hidden[retrieve_indices_for_hidden < 0] = 0
            retrieve_hidden_state_new = hidden_state_new[:, retrieve_indices_for_hidden]
            accept_hidden_state_new = retrieve_hidden_state_new[
                :, best_candidate, : accept_length + 1
            ]
            new_hidden_fb = accept_hidden_state_new.squeeze(0).tolist()
            if new_hidden_fb:
                current_hidden = new_hidden_fb

        if len(output_tokens) >= max_output_tokens:
            break

    elapsed = time.perf_counter() - t0
    if debug_metrics is not None:
        debug_metrics.clear()
        debug_metrics["hidden_transport"] = hidden_transport
        debug_metrics["total_verify_rounds"] = int(
            sum(v["rounds"] for v in action_stats.values())
        )
        debug_metrics["actions"] = action_stats
    if print_linucb_stats and action_stats:
        total_rounds = sum(v["rounds"] for v in action_stats.values())
        total_verify_sec = sum(v["verify_sec_sum"] for v in action_stats.values())
        mean_rtt = total_verify_sec / max(total_rounds, 1.0)
        print(
            f"[LinUCB] verify_rounds={int(total_rounds)} mean_RTT={mean_rtt:.3f}s "
            f"hidden_transport={hidden_transport}"
        )
        print(f"[LinUCB] {format_linucb_action_stats(action_stats)}")
    return output_tokens, elapsed
