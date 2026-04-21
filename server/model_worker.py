from __future__ import annotations

import base64
import gc
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import torch
from transformers import AutoConfig
from eagle.model.kv_cache import initialize_past_key_values
from eagle.model.modeling_llama_kv import LlamaForCausalLM as KVLlamaForCausalLM
from eagle.model.modeling_mixtral_kv import MixtralForCausalLM as KVMixtralForCausalLM
from eagle.model.modeling_qwen2_kv import Qwen2ForCausalLM as KVQwen2ForCausalLM
# from eagle.model.modeling_qwen3_kv import Qwen3ForCausalLM as KVQwen3ForCausalLM

ACTION_RATIOS = {
    "Lx": 1.00,
    "L0": 0.70,
    "L1": 0.50,
    "L2": 0.30,
    "L3": 0.12,
}


def prune_hidden_dense(hidden_states: torch.Tensor, action: str) -> Tuple[torch.Tensor, float]:
    """Same top-k magnitude pruning as sparse transport; returns dense [rows, dim] with zeros."""
    ratio = float(ACTION_RATIOS.get(action, ACTION_RATIOS["L1"]))
    if hidden_states.numel() == 0:
        return hidden_states, ratio
    keep = max(1, int(hidden_states.shape[-1] * ratio))
    if keep >= hidden_states.shape[-1]:
        return hidden_states, ratio
    _, indices = torch.topk(hidden_states.abs(), k=keep, dim=-1)
    dense = torch.zeros_like(hidden_states)
    dense.scatter_(-1, indices, hidden_states.gather(-1, indices))
    return dense, ratio


def pack_hidden_fp16_b64(hidden_states: torch.Tensor) -> Tuple[str, int, int]:
    t = hidden_states.detach().cpu().contiguous().float().half()
    raw = t.numpy().tobytes()
    rows, dim = int(t.shape[0]), int(t.shape[1])
    return base64.b64encode(raw).decode("ascii"), rows, dim


def pack_hidden_int8_b64(hidden_states: torch.Tensor) -> Tuple[str, int, int, float]:
    x = hidden_states.detach().cpu().float()
    scale = float(x.abs().max().clamp(min=1e-12).item())
    q = (x / scale * 127.0).round().clamp(-127, 127).to(torch.int8)
    raw = q.numpy().tobytes()
    rows, dim = int(q.shape[0]), int(q.shape[1])
    return base64.b64encode(raw).decode("ascii"), rows, dim, scale


def build_candidates(tree_candidates: List[int], retrieve_indices: List[List[int]]) -> List[List[int]]:
    draft_tokens_t = torch.tensor(tree_candidates, dtype=torch.long)
    retrieve_indices_t = torch.tensor(retrieve_indices, dtype=torch.long)
    padded = torch.cat([draft_tokens_t, torch.tensor([-1], dtype=torch.long)], dim=0)
    safe_retrieve_indices_t = retrieve_indices_t.clone()
    safe_retrieve_indices_t[safe_retrieve_indices_t < 0] = padded.shape[0] - 1
    candidates_t = padded[safe_retrieve_indices_t]
    return candidates_t.tolist()


def evaluate_posterior_greedy(
    logits_by_path: torch.Tensor, candidates: List[List[int]]
) -> Tuple[int, int]:
    cand = torch.tensor(candidates, dtype=torch.long)
    posterior_mask = (cand[:, 1:] == torch.argmax(logits_by_path[:, :-1], dim=-1)).int()
    candidates_accept_length = torch.cumprod(posterior_mask, dim=1).sum(dim=1)
    accept_length = int(candidates_accept_length.max().item())
    if accept_length == 0:
        best_candidate = 0
    else:
        best_candidate = int(torch.argmax(candidates_accept_length).item())
    return best_candidate, accept_length


def gather_accepted_hidden_states(
    hidden_states: torch.Tensor,
    retrieve_indices: List[List[int]],
    best_candidate: int,
    accept_length: int,
) -> torch.Tensor:
    # hidden_states: [num_tree_nodes, hidden_dim]
    hidden_state_new = hidden_states.unsqueeze(0)
    retrieve_indices_t = torch.tensor(retrieve_indices, dtype=torch.long)
    retrieve_indices_t[retrieve_indices_t < 0] = 0
    retrieve_hidden = hidden_state_new[:, retrieve_indices_t]
    accepted_hidden = retrieve_hidden[:, best_candidate, : accept_length + 1]
    return accepted_hidden.squeeze(0)


def _sparse_gather_diagnostics(
    gathered: torch.Tensor, hidden_dim: int, eps: float = 1e-6
) -> Tuple[int, int, float]:
    """Stats for the dense tensor implied by top-k gather (no materialized dense)."""
    if gathered.numel() == 0 or hidden_dim <= 0:
        return 0, 0, 0.0
    rows = int(gathered.shape[0])
    recon_numel = rows * hidden_dim
    g = gathered.detach().float().abs().flatten()
    recon_nnz = int((g > eps).sum().item())
    recon_max_abs = float(g.max().item())
    return recon_nnz, recon_numel, recon_max_abs


def compress_hidden_states_sparse(
    hidden_states: torch.Tensor, action: str
) -> Tuple[List[List[int]], List[List[float]], int, float, int, int, float]:
    ratio = float(ACTION_RATIOS.get(action, ACTION_RATIOS["L1"]))
    hidden_dim = int(hidden_states.shape[-1]) if hidden_states.dim() > 0 else 0
    if hidden_states.numel() == 0:
        return [], [], hidden_dim, ratio, 0, 0, 0.0
    keep = max(1, int(hidden_states.shape[-1] * ratio))
    # Sparse transport payload: per-token top-k indices and values.
    if keep >= hidden_states.shape[-1]:
        all_indices = torch.arange(hidden_states.shape[-1], device=hidden_states.device)
        indices = all_indices.unsqueeze(0).repeat(hidden_states.shape[0], 1)
    else:
        _, indices = torch.topk(hidden_states.abs(), k=keep, dim=-1)
    gathered = hidden_states.gather(-1, indices)
    recon_nnz, recon_numel, recon_max_abs = _sparse_gather_diagnostics(gathered, hidden_dim)
    return (
        indices.detach().cpu().tolist(),
        gathered.detach().cpu().tolist(),
        hidden_dim,
        ratio,
        recon_nnz,
        recon_numel,
        recon_max_abs,
    )


def logits_uncertainty_stats(next_token_logits: torch.Tensor) -> Tuple[float, float, float]:
    probs = torch.softmax(next_token_logits.float(), dim=-1)
    eps = 1e-12
    logp = torch.log(probs + eps)
    entropy = float((-probs * logp).sum().item())
    surprisal = -logp
    varentropy = float((probs * (surprisal - entropy) ** 2).sum().item())
    top1_conf = float(torch.max(probs).item())
    return entropy, varentropy, top1_conf


def _dtype_from_str(dtype: str) -> torch.dtype:
    mapping = {
        "float16": torch.float16,
        "fp16": torch.float16,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }
    key = dtype.lower()
    if key not in mapping:
        raise ValueError(f"Unsupported dtype '{dtype}'. Use one of {sorted(mapping.keys())}.")
    return mapping[key]


def build_tree_mask(parent_indices: List[int], device: torch.device) -> torch.Tensor:
    """
    Build EAGLE-style tree attention mask from parent indices.

    Conventions:
    - node 0 is root
    - parent_indices[0] == -1
    - for i > 0, 0 <= parent_indices[i] < i
    """
    if not parent_indices:
        raise ValueError("parent_indices must be non-empty")
    if parent_indices[0] != -1:
        raise ValueError("parent_indices[0] must be -1 for root")

    node_count = len(parent_indices)
    mask = torch.eye(node_count, dtype=torch.bool, device=device)
    mask[:, 0] = True

    for node in range(1, node_count):
        parent = parent_indices[node]
        if parent < 0 or parent >= node:
            raise ValueError(
                f"Invalid parent index at node {node}: {parent}. Expected 0 <= parent < {node}."
            )
        # Same semantics as EAGLE topK_genrate: child inherits ancestor visibility.
        mask[node].logical_or_(mask[parent])

    return mask.float().unsqueeze(0).unsqueeze(0)


@dataclass
class SessionState:
    input_ids: List[int] = field(default_factory=list)
    input_ids_tensor: Optional[torch.Tensor] = None
    past_key_values: Optional[list] = None
    past_key_values_data_list: Optional[list] = None
    current_length_data: Optional[torch.Tensor] = None
    last_tree_logits: Optional[torch.Tensor] = None


class EagleBaseModelRunner:
    """Remote base-only verifier with server-owned KV cache."""

    def __init__(
        self,
        base_model_path: str,
        use_eagle3: bool = True,
        total_token: int = 60,
        depth: int = 7,
        top_k: int = 10,
        threshold: float = 1.0,
        device: str = "cuda",
        dtype: str = "float16",
        max_length: int = 512,
    ) -> None:
        _ = total_token
        _ = depth
        _ = top_k
        _ = threshold
        torch_dtype = _dtype_from_str(dtype)
        kwargs = {"torch_dtype": torch_dtype}
        if device != "auto":
            kwargs["device_map"] = device

        arch = AutoConfig.from_pretrained(base_model_path).architectures[0]
        if arch == "LlamaForCausalLM":
            self.base_model = KVLlamaForCausalLM.from_pretrained(base_model_path, **kwargs)
        elif arch == "Qwen2ForCausalLM":
            self.base_model = KVQwen2ForCausalLM.from_pretrained(base_model_path, **kwargs)
        elif arch == "Qwen3ForCausalLM":
            self.base_model = KVQwen3ForCausalLM.from_pretrained(base_model_path, **kwargs)
        else:
            self.base_model = KVMixtralForCausalLM.from_pretrained(base_model_path, **kwargs)
        self.base_model.eval()

        self.use_eagle3 = use_eagle3
        self.max_length = max_length
        self.device = self.base_model.lm_head.weight.device

    def _ensure_kv_initialized(self, state: SessionState) -> None:
        if state.past_key_values is not None:
            state.current_length_data.zero_()
            return

        target_len = int(self.max_length)
        min_len = 64
        last_oom: Exception | None = None
        while target_len >= min_len:
            try:
                (
                    state.past_key_values,
                    state.past_key_values_data_list,
                    state.current_length_data,
                ) = initialize_past_key_values(self.base_model, max_length=target_len)
                if target_len != self.max_length:
                    print(
                        f"[server] KV cache max_length downgraded from {self.max_length} to {target_len} due to CUDA OOM"
                    )
                    self.max_length = target_len
                return
            except torch.OutOfMemoryError as exc:
                last_oom = exc
                state.past_key_values = None
                state.past_key_values_data_list = None
                state.current_length_data = None
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                    torch.cuda.ipc_collect()
                target_len //= 2

        raise RuntimeError(
            f"Failed to initialize KV cache even at max_length<{min_len}; latest OOM: {last_oom}"
        )

    def release(self) -> None:
        # Explicitly release heavyweight CUDA objects when runner is swapped/reset.
        if hasattr(self, "base_model") and self.base_model is not None:
            del self.base_model
            self.base_model = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()

    def _extract_hidden_for_draft(self, outputs) -> torch.Tensor:
        if self.use_eagle3:
            hidden_states = outputs["hidden_states"]
            return torch.cat(hidden_states, dim=-1)
        return outputs[0]

    def _kv_capacity(self, state: SessionState) -> int:
        if not state.past_key_values_data_list:
            return 0
        return int(min(int(t.shape[-2]) for t in state.past_key_values_data_list))

    def _assert_kv_capacity(
        self, state: SessionState, total_tokens_needed: int, where: str
    ) -> None:
        capacity = self._kv_capacity(state)
        if capacity > 0 and total_tokens_needed > capacity:
            raise RuntimeError(
                f"{where} would exceed KV capacity (need={total_tokens_needed}, capacity={capacity}). "
                "Lower max_length or reduce prompt/output length."
            )

    def prefill(self, state: SessionState, input_ids: List[int]) -> Tuple[int, torch.Tensor]:
        if not input_ids:
            raise ValueError("prefill requires non-empty input_ids")

        self._ensure_kv_initialized(state)
        self._assert_kv_capacity(state, len(input_ids) + 1, "prefill")

        input_ids_tensor = torch.tensor(input_ids, device=self.device, dtype=torch.long).unsqueeze(0)
        with torch.inference_mode():
            outputs = self.base_model.model(
                input_ids=input_ids_tensor,
                past_key_values=state.past_key_values,
            )
            # Avoid full-sequence lm_head during prefill to reduce peak memory.
            logits_last = self.base_model.lm_head(outputs[0][:, -1:, :])
            next_token = torch.argmax(logits_last[:, -1], dim=-1, keepdim=True)
            hidden_states = self._extract_hidden_for_draft(outputs)

        state.input_ids = input_ids + [int(next_token.item())]
        state.input_ids_tensor = torch.cat((input_ids_tensor, next_token.to(self.device)), dim=1)
        return int(next_token.item()), hidden_states.squeeze(0).detach().cpu()

    def tree_decode(
        self,
        state: SessionState,
        tree_candidates: List[int],
        tree_position_ids: List[int],
        retrieve_indices: List[List[int]],
        parent_indices: Optional[List[int]] = None,
        tree_mask: Optional[List[List[float]]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if state.input_ids_tensor is None or state.past_key_values is None:
            raise ValueError("prefill must be called before tree_decode")
        if len(tree_candidates) == 0:
            raise ValueError("tree_decode requires non-empty tree_candidates")
        base_len = int(state.input_ids_tensor.shape[1])
        self._assert_kv_capacity(
            state,
            base_len + len(tree_candidates),
            "tree_decode",
        )

        tree_candidates_t = torch.tensor(
            tree_candidates, device=self.device, dtype=torch.long
        ).unsqueeze(0)
        tree_position_ids_t = torch.tensor(tree_position_ids, device=self.device, dtype=torch.long)
        retrieve_indices_t = torch.tensor(retrieve_indices, device=self.device, dtype=torch.long)
        position_ids = tree_position_ids_t + state.input_ids_tensor.shape[1]
        if position_ids.dim() == 1:
            position_ids = position_ids.unsqueeze(0)

        if parent_indices is not None:
            self.base_model.model.tree_mask = build_tree_mask(parent_indices, self.device)
        elif tree_mask is None:
            self.base_model.model.tree_mask = None
        else:
            mask_t = torch.tensor(tree_mask, device=self.device, dtype=torch.float32)
            self.base_model.model.tree_mask = mask_t.unsqueeze(0).unsqueeze(0)

        with torch.inference_mode():
            outputs = self.base_model.model(
                input_ids=tree_candidates_t,
                past_key_values=state.past_key_values,
                position_ids=position_ids,
            )
            tree_logits = self.base_model.lm_head(outputs[0])
            hidden_state = self._extract_hidden_for_draft(outputs)
            logits = tree_logits[0, retrieve_indices_t]

        state.last_tree_logits = logits.detach()
        return logits.detach().cpu(), hidden_state.squeeze(0).detach().cpu()

    def commit(
        self,
        state: SessionState,
        candidates: List[List[int]],
        best_candidate: int,
        accept_length: int,
        retrieve_indices: List[List[int]],
    ) -> Tuple[List[int], torch.Tensor]:
        if state.input_ids_tensor is None or state.current_length_data is None:
            raise ValueError("prefill must be called before commit")
        if best_candidate < 0 or best_candidate >= len(candidates):
            raise ValueError(f"best_candidate out of range: {best_candidate}")
        if accept_length < 0:
            raise ValueError(f"accept_length must be >= 0, got {accept_length}")

        prev_input_len = state.input_ids_tensor.shape[1]
        self._assert_kv_capacity(
            state,
            int(prev_input_len) + int(accept_length) + 1,
            "commit",
        )
        retrieve_indices_t = torch.tensor(retrieve_indices, device=self.device, dtype=torch.long)
        select_indices = retrieve_indices_t[best_candidate, : accept_length + 1] + prev_input_len

        with torch.inference_mode():
            for past_key_values_data in state.past_key_values_data_list:
                tgt = past_key_values_data[..., select_indices.to(past_key_values_data.device), :]
                dst = past_key_values_data[..., prev_input_len : prev_input_len + tgt.shape[-2], :]
                dst.copy_(tgt, non_blocking=True)

        state.current_length_data.fill_(prev_input_len + accept_length + 1)
        committed = candidates[best_candidate][: accept_length + 1]

        committed_t = torch.tensor(committed, device=self.device, dtype=torch.long).unsqueeze(0)
        state.input_ids_tensor = torch.cat([state.input_ids_tensor, committed_t], dim=-1)
        state.input_ids.extend(committed)

        if state.last_tree_logits is None:
            next_token_logits = torch.zeros(
                (self.base_model.lm_head.weight.shape[0],), dtype=torch.float32
            )
        else:
            next_token_logits = state.last_tree_logits[best_candidate, accept_length].detach().cpu()
        return committed, next_token_logits


class MockBaseModelRunner:
    """Fallback mock runner for local smoke tests."""

    def __init__(self, vocab_size: int = 32000, hidden_size: int = 64, seed: int = 7):
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.gen = torch.Generator().manual_seed(seed)

    def prefill(self, state: SessionState, input_ids: List[int]) -> Tuple[int, torch.Tensor]:
        state.input_ids.extend(input_ids)
        next_token = int(torch.randint(0, self.vocab_size, (1,), generator=self.gen).item())
        hidden = torch.randn((1, self.hidden_size), generator=self.gen)
        return next_token, hidden

    def tree_decode(
        self,
        state: SessionState,
        tree_candidates: List[int],
        tree_position_ids: List[int],
        retrieve_indices: List[List[int]],
        parent_indices: Optional[List[int]] = None,
        tree_mask: Optional[List[List[float]]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        _ = state
        _ = tree_position_ids
        _ = parent_indices
        _ = tree_mask
        num_paths = len(retrieve_indices)
        max_depth = len(retrieve_indices[0]) if num_paths > 0 else 1
        logits = torch.randn((num_paths, max_depth, self.vocab_size), generator=self.gen)
        hidden = torch.randn((len(tree_candidates), self.hidden_size), generator=self.gen)
        return logits, hidden

    def commit(
        self,
        state: SessionState,
        candidates: List[List[int]],
        best_candidate: int,
        accept_length: int,
        retrieve_indices: List[List[int]],
    ) -> Tuple[List[int], torch.Tensor]:
        _ = retrieve_indices
        committed = candidates[best_candidate][: accept_length + 1]
        state.input_ids.extend(committed)
        next_logits = torch.randn((self.vocab_size,), generator=self.gen)
        return committed, next_logits

