from __future__ import annotations

import os
import threading

from fastapi import FastAPI, HTTPException
from fastapi.middleware.gzip import GZipMiddleware
import torch

from .schemas import (
    CommitRequest,
    CommitResponse,
    CreateSessionRequest,
    CreateSessionResponse,
    PrefillRequest,
    PrefillResponse,
    VerifyCommitRequest,
    VerifyCommitResponse,
    TreeDecodeRequest,
    TreeDecodeResponse,
)
from .session_manager import SessionManager
from .model_worker import (
    build_candidates,
    compress_hidden_states_sparse,
    evaluate_posterior_greedy,
    gather_accepted_hidden_states,
    logits_uncertainty_stats,
)

app = FastAPI(title="EAGLE Remote Base Server")
# Compress responses > 500 bytes — hidden states payloads benefit significantly.
app.add_middleware(GZipMiddleware, minimum_size=500)
manager = SessionManager()
_GPU_MAX_CONCURRENCY = max(1, int(os.getenv("EAGLE_GPU_MAX_CONCURRENCY", "1")))
_GPU_SEMAPHORE = threading.Semaphore(_GPU_MAX_CONCURRENCY)


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}

@app.post("/admin/reset")
def admin_reset() -> dict:
    """
    Emergency cleanup endpoint for OOM recovery in long benchmark runs.
    """
    manager.reset_all()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()
    return {"reset": True}


@app.post("/session/create", response_model=CreateSessionResponse)
def create_session(req: CreateSessionRequest) -> CreateSessionResponse:
    # Backward compatibility: tolerate older request schemas without `max_length`.
    max_length = int(getattr(req, "max_length", 512))
    create_kwargs = dict(
        use_mock=req.use_mock,
        model_name=req.model_name,
        ea_model_path=req.ea_model_path or "",
        use_eagle3=req.use_eagle3,
        total_token=req.total_token,
        depth=req.depth,
        top_k=req.top_k,
        threshold=req.threshold,
        device=req.device,
        dtype=req.dtype,
    )
    try:
        session_id = manager.create(
            **create_kwargs,
            max_length=max_length,
        )
    except TypeError as exc:
        # Backward compatibility: older SessionManager.create has no max_length kwarg.
        if "unexpected keyword argument 'max_length'" not in str(exc):
            raise
        session_id = manager.create(**create_kwargs)
    return CreateSessionResponse(session_id=session_id)


@app.post("/session/{session_id}/prefill", response_model=PrefillResponse)
def prefill(session_id: str, req: PrefillRequest) -> PrefillResponse:
    try:
        handle = manager.get(session_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    try:
        with _GPU_SEMAPHORE:
            next_token, hidden = handle.runner.prefill(handle.state, req.input_ids)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(
            status_code=507,
            detail=f"prefill failed (likely CUDA OOM): {exc}",
        ) from exc
    return PrefillResponse(
        next_token=next_token,
        hidden_states=hidden.tolist() if req.return_hidden else None,
        seq_len=len(handle.state.input_ids),
    )


@app.post("/session/{session_id}/tree_decode", response_model=TreeDecodeResponse)
def tree_decode(session_id: str, req: TreeDecodeRequest) -> TreeDecodeResponse:
    try:
        handle = manager.get(session_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    try:
        with _GPU_SEMAPHORE:
            logits, hidden = handle.runner.tree_decode(
                handle.state,
                req.tree_candidates,
                req.tree_position_ids,
                req.retrieve_indices,
                req.parent_indices,
                req.tree_mask,
            )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(
            status_code=507,
            detail=f"tree_decode failed (likely CUDA OOM): {exc}",
        ) from exc
    return TreeDecodeResponse(
        logits_by_path=logits.tolist(),
        hidden_states=hidden.tolist() if req.return_hidden else None,
    )


@app.post("/session/{session_id}/commit", response_model=CommitResponse)
def commit(session_id: str, req: CommitRequest) -> CommitResponse:
    try:
        handle = manager.get(session_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    try:
        with _GPU_SEMAPHORE:
            committed, next_logits = handle.runner.commit(
                handle.state,
                req.candidates,
                req.best_candidate,
                req.accept_length,
                req.retrieve_indices,
            )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(
            status_code=507,
            detail=f"commit failed (likely CUDA OOM): {exc}",
        ) from exc
    return CommitResponse(
        committed_tokens=committed,
        seq_len=len(handle.state.input_ids),
        next_token_logits=next_logits.tolist(),
    )


@app.post("/session/{session_id}/verify_commit", response_model=VerifyCommitResponse)
def verify_commit(session_id: str, req: VerifyCommitRequest) -> VerifyCommitResponse:
    try:
        handle = manager.get(session_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    try:
        with _GPU_SEMAPHORE:
            logits, hidden = handle.runner.tree_decode(
                handle.state,
                req.tree_candidates,
                req.tree_position_ids,
                req.retrieve_indices,
                req.parent_indices,
                req.tree_mask,
            )
            candidates = build_candidates(req.tree_candidates, req.retrieve_indices)
            best_candidate, accept_length = evaluate_posterior_greedy(logits, candidates)
            committed, next_logits = handle.runner.commit(
                handle.state,
                candidates,
                best_candidate,
                accept_length,
                req.retrieve_indices,
            )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(
            status_code=507,
            detail=f"verify_commit failed (likely CUDA OOM): {exc}",
        ) from exc
    newly_accepted = committed[1:] if committed else []
    accepted_hidden = gather_accepted_hidden_states(
        hidden, req.retrieve_indices, best_candidate, accept_length
    )
    transport = "sparse"
    sparse_indices: list | None = None
    sparse_values: list | None = None
    hidden_b64: str | None = None
    hidden_rows = 0
    hidden_dim = int(accepted_hidden.shape[-1]) if accepted_hidden.dim() > 0 else 0
    int8_scale: float | None = None
    retained_ratio: float
    recon_nnz = 0
    recon_numel = 0
    recon_max_abs = 0.0
    accepted_hidden_states_out: list | None = None

    (
        sparse_indices,
        sparse_values,
        hidden_dim,
        retained_ratio,
        recon_nnz,
        recon_numel,
        recon_max_abs,
    ) = compress_hidden_states_sparse(accepted_hidden, req.compression_action)

    next_token = int(torch.argmax(next_logits).item())
    entropy, varentropy, top1_confidence = logits_uncertainty_stats(next_logits)
    return VerifyCommitResponse(
        newly_accepted_tokens=newly_accepted,
        next_token=next_token,
        hidden_transport=transport,
        accepted_hidden_states=accepted_hidden_states_out,
        accepted_hidden_sparse_indices=sparse_indices,
        accepted_hidden_sparse_values=sparse_values,
        accepted_hidden_b64=hidden_b64,
        hidden_num_rows=hidden_rows,
        hidden_dim=hidden_dim,
        int8_scale=int8_scale,
        best_candidate=best_candidate,
        accept_length=accept_length,
        seq_len=len(handle.state.input_ids),
        retained_ratio=retained_ratio,
        entropy=entropy,
        varentropy=varentropy,
        top1_confidence=top1_confidence,
        hidden_recon_nnz=recon_nnz,
        hidden_recon_numel=recon_numel,
        hidden_recon_max_abs=recon_max_abs,
    )


@app.delete("/session/{session_id}")
def close_session(session_id: str) -> dict:
    manager.close(session_id)
    return {"closed": True}

