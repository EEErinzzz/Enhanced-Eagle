from __future__ import annotations

import sys
from transformers import AutoTokenizer

from local.client import RemoteBaseClient
from local.config import LocalConfig
from local.draft_worker import LocalDraftWorker
from local.linucb import LinUCBAgent, LinUCBConfig
from local.speculative_generate import run_speculative_generation


def _build_prompt_ids(cfg: LocalConfig, tokenizer, cli_prompt: str | None) -> list[int]:
    prompt_text = cli_prompt if cli_prompt is not None else cfg.prompt_text
    if tokenizer is None:
        raise ValueError("Tokenizer is required for text input. Set tokenizer_path/local_base_model_path.")

    if cfg.use_chat_template and hasattr(tokenizer, "apply_chat_template"):
        messages = [{"role": "user", "content": prompt_text}]
        prompt_ids = tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True
        )
    else:
        prompt_ids = tokenizer(prompt_text, return_tensors="pt")

    # Normalize tokenizer outputs to plain List[int] for JSON transport.
    if isinstance(prompt_ids, dict):
        prompt_ids = prompt_ids["input_ids"]
    if hasattr(prompt_ids, "input_ids"):
        prompt_ids = prompt_ids.input_ids
    if hasattr(prompt_ids, "tolist"):
        prompt_ids = prompt_ids.tolist()
    if prompt_ids and isinstance(prompt_ids[0], list):
        prompt_ids = prompt_ids[0]

    if not prompt_ids:
        raise ValueError("Prompt text encoded to empty token list.")
    return [int(x) for x in prompt_ids]


def run_demo(cli_prompt: str | None = None, *, linucb_print_stats: bool | None = None) -> None:
    cfg = LocalConfig()
    if linucb_print_stats is not None:
        cfg.linucb_print_stats = linucb_print_stats
    client = RemoteBaseClient(
        cfg.server_base_url,
        create_session_timeout_s=cfg.create_session_timeout_s,
        prefill_timeout_s=cfg.prefill_timeout_s,
        tree_decode_timeout_s=cfg.tree_decode_timeout_s,
        commit_timeout_s=cfg.commit_timeout_s,
        close_timeout_s=cfg.close_timeout_s,
    )
    tokenizer = None
    tokenizer_source = cfg.tokenizer_path or cfg.local_base_model_path
    if tokenizer_source:
        try:
            tokenizer = AutoTokenizer.from_pretrained(tokenizer_source, use_fast=False)
        except Exception as exc:
            print(f"Tokenizer load failed from '{tokenizer_source}': {exc}")
            print("Continuing with token-id-only output.")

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
    draft.reset()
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
        prompt_ids = _build_prompt_ids(cfg, tokenizer, cli_prompt)
        stop_token_ids: list[int] = []
        if tokenizer is not None:
            eos_id = getattr(tokenizer, "eos_token_id", None)
            if isinstance(eos_id, (list, tuple)):
                stop_token_ids.extend(int(x) for x in eos_id if x is not None)
            elif eos_id is not None:
                stop_token_ids.append(int(eos_id))
        output_tokens, _elapsed = run_speculative_generation(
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
            print_linucb_stats=cfg.linucb_print_stats,
        )

        print("Generated token ids:", output_tokens)
        if tokenizer is not None:
            generated_text = tokenizer.decode(
                output_tokens, skip_special_tokens=cfg.skip_special_tokens
            )
            print("Generated text:", generated_text)
    finally:
        client.close(session_id)


if __name__ == "__main__":
    argv = [a for a in sys.argv[1:] if a != "--no-linucb-stats"]
    no_stats = "--no-linucb-stats" in sys.argv[1:]
    prompt_arg = " ".join(argv).strip() if argv else None
    run_demo(prompt_arg if prompt_arg else None, linucb_print_stats=False if no_stats else None)

