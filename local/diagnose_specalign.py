"""
One-shot diagnostic: draft tree vs remote base greedy verifier (why accept_length may stay 0).

Run from repo root (needs network to your server + same deps as local.main):

  python -m local.diagnose_specalign

Checks:
  - Client/server input_ids length alignment after prefill
  - Per-path length in retrieve_indices (must be >= 2 for any accept_length > 0)
  - First extension: argmax(logits[path,0]) vs candidate token at path step 1
  - Full greedy accept_length (same as server evaluate_posterior_greedy)

Does not modify server code.
"""

from __future__ import annotations

import sys

import torch
from transformers import AutoTokenizer

from local.client import RemoteBaseClient
from local.config import LocalConfig
from local.draft_worker import LocalDraftWorker


def _build_candidates(tree_candidates: list[int], retrieve_indices: list[list[int]]) -> list[list[int]]:
    draft_tokens_t = torch.tensor(tree_candidates, dtype=torch.long)
    retrieve_indices_t = torch.tensor(retrieve_indices, dtype=torch.long)
    padded = torch.cat([draft_tokens_t, torch.tensor([-1], dtype=torch.long)], dim=0)
    safe = retrieve_indices_t.clone()
    safe[safe < 0] = padded.shape[0] - 1
    return padded[safe].tolist()


def _evaluate_posterior_greedy(logits_by_path: torch.Tensor, candidates: list[list[int]]) -> tuple[int, int]:
    cand = torch.tensor(candidates, dtype=torch.long)
    posterior_mask = (cand[:, 1:] == torch.argmax(logits_by_path[:, :-1], dim=-1)).int()
    candidates_accept_length = torch.cumprod(posterior_mask, dim=1).sum(dim=1)
    accept_length = int(candidates_accept_length.max().item())
    if accept_length == 0:
        best_candidate = 0
    else:
        best_candidate = int(torch.argmax(candidates_accept_length).item())
    return best_candidate, accept_length


def main() -> None:
    cfg = LocalConfig()
    client = RemoteBaseClient(
        cfg.server_base_url,
        create_session_timeout_s=cfg.create_session_timeout_s,
        prefill_timeout_s=cfg.prefill_timeout_s,
        tree_decode_timeout_s=cfg.tree_decode_timeout_s,
        commit_timeout_s=cfg.commit_timeout_s,
        close_timeout_s=cfg.close_timeout_s,
    )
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
        device="cpu",
        compute_dtype=cfg.local_draft_dtype,
    )
    draft.reset()

    tok_src = cfg.tokenizer_path or cfg.local_base_model_path
    if tok_src:
        tokenizer = AutoTokenizer.from_pretrained(tok_src, use_fast=False)
        prompt_ids = tokenizer.encode(cfg.prompt_text or "Hello", add_special_tokens=False)[:256]
    else:
        prompt_ids = list(range(1, 33))
    if len(prompt_ids) < 2:
        prompt_ids = [1, 2, 3, 4, 5]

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
    )
    try:
        prefill_out = client.prefill(session_id, prompt_ids)
        hidden_states = prefill_out["hidden_states"]
        next_tok = int(prefill_out["next_token"])
        seq_len = int(prefill_out.get("seq_len", -1))
        input_ids = prompt_ids + [next_tok]

        print("=== prefill ===")
        print(f"  prompt_len={len(prompt_ids)} next_token={next_tok} seq_len_reported={seq_len}")
        print(f"  client input_ids len={len(input_ids)} hidden rows={len(hidden_states) if hidden_states else 0}")
        if hidden_states:
            print(f"  hidden[0] dim={len(hidden_states[0])}")

        if cfg.use_eagle_draft and hidden_states:
            hl = len(hidden_states)
            if hl + 1 != len(input_ids):
                print(
                    f"  [WARN] EAGLE expects hidden_len+1==len(input_ids); got {hl}+1 vs {len(input_ids)}"
                )

        draft_tokens, tree_position_ids, retrieve_indices, parent_indices = draft.propose_tree(
            hidden_states, input_ids
        )

        print("\n=== draft tree ===")
        print(f"  len(draft_tokens)={len(draft_tokens)} len(parent_indices)={len(parent_indices)}")
        lens = [len(p) for p in retrieve_indices]
        print(f"  retrieve_indices path lengths: min={min(lens)} max={max(lens)} sample={lens[:3]}")
        if min(lens) < 2:
            print(
                "  [BUG] If every path has length < 2, cand[:,1:] is empty → accept_length stays 0 by definition."
            )

        decode_out = client.tree_decode(
            session_id,
            draft_tokens,
            tree_position_ids,
            retrieve_indices,
            parent_indices,
        )
        logits = torch.tensor(decode_out["logits_by_path"], dtype=torch.float32)
        candidates = _build_candidates(draft_tokens, retrieve_indices)

        print("\n=== verifier (same as server) ===")
        print(f"  logits shape={tuple(logits.shape)} num_candidates={len(candidates)}")
        c0 = torch.tensor(candidates[0], dtype=torch.long)
        print(f"  path0 tokens (first 8): {c0.tolist()[:8]}")

        if c0.numel() < 2:
            print("  [STOP] Path has <2 tokens → greedy accept_length cannot exceed 0.")
        else:
            pred0 = int(torch.argmax(logits[0, 0]).item())
            want1 = int(c0[1].item())
            print(f"  path0: argmax(logits[0,0])={pred0} vs cand step1 token={want1} match={pred0 == want1}")

        best_c, acc_len = _evaluate_posterior_greedy(logits, candidates)
        print(f"  greedy best_candidate={best_c} accept_length={acc_len}")

        print("\n=== hints ===")
        print("  - If path lengths >=2 but first step never matches: draft/base disagree (weights, hidden drift, or quantization).")
        print("  - Align local base_model_path with server checkpoint; try hidden_transport=fp16_b64 to reduce drift.")
        print("  - Server dtype (bf16) vs local draft fp32 can still shift argmax on borderline logits.")
    finally:
        client.close(session_id)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"diagnose_specalign failed: {exc}", file=sys.stderr)
        raise
