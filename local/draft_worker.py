from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import List, Tuple

import torch
from huggingface_hub import hf_hub_download


class LocalDraftWorker:
    """
    Minimal local draft placeholder.
    Replace with EAGLE `ea_layer.topK_genrate(...)` integration.
    """

    def __init__(
        self,
        vocab_size: int = 32000,
        top_k: int = 4,
        tree_depth: int = 3,
        use_eagle: bool = False,
        use_eagle3: bool = True,
        ea_model_path: str = "",
        base_model_path: str = "",
        total_token: int = 60,
        depth: int = 7,
        threshold: float = 1.0,
        device: str = "cpu",
        compute_dtype: str = "bfloat16",
    ):
        self.vocab_size = vocab_size
        self.top_k = top_k
        self.tree_depth = tree_depth
        self.gen = torch.Generator().manual_seed(42)
        self.use_eagle = use_eagle
        self.use_eagle3 = use_eagle3
        self.device = torch.device(device)
        self.compute_dtype = self._dtype_from_str(compute_dtype)
        self.ea_layer = None

        self.base_lm_head: torch.nn.Linear | None = None

        if self.use_eagle:
            if not ea_model_path or not base_model_path:
                raise ValueError("ea_model_path and base_model_path are required when use_eagle=True")
            self.ea_layer = self._load_eagle_layer(
                ea_model_path=ea_model_path,
                base_model_path=base_model_path,
                use_eagle3=use_eagle3,
                total_token=total_token,
                depth=depth,
                top_k=top_k,
                threshold=threshold,
            )
            self.ea_layer.to(device=self.device, dtype=self.compute_dtype).eval()
            self.ea_layer.init_tree()
            # cnets1 (EAGLE-1/2) has no lm_head; it relies on the base model's
            # lm_head being passed in.  Download only the relevant shard so we
            # don't need the full base model locally.
            if not hasattr(self.ea_layer, "lm_head") or self.ea_layer.lm_head is None:
                self.base_lm_head = self._load_base_lm_head(
                    base_model_path, self.device, self.compute_dtype
                )

    @staticmethod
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
            raise ValueError(f"Unsupported compute_dtype '{dtype}'. Use one of {sorted(mapping.keys())}.")
        return mapping[key]

    def reset(self) -> None:
        if self.ea_layer is not None:
            self.ea_layer.reset_kv()

    def _load_eagle_layer(
        self,
        ea_model_path: str,
        base_model_path: str,
        use_eagle3: bool,
        total_token: int,
        depth: int,
        top_k: int,
        threshold: float,
    ):
        # Ensure project root is importable when running as `python -m local.main`.
        project_root = str(Path(__file__).resolve().parents[1])
        if project_root not in sys.path:
            sys.path.insert(0, project_root)

        # Delay imports so mock/local-only mode does not require draft package.
        try:
            from eagle.model.cnets import Model as DraftModelEagle3
            from eagle.model.cnets1 import Model as DraftModelLegacy
            from eagle.model.configs import EConfig
        except ModuleNotFoundError:
            # Some local checkouts keep this package directory as `EAGLE/`.
            from EAGLE.model.cnets import Model as DraftModelEagle3
            from EAGLE.model.cnets1 import Model as DraftModelLegacy
            from EAGLE.model.configs import EConfig

        config_path = os.path.join(ea_model_path, "config.json")
        if not os.path.exists(config_path):
            config_path = hf_hub_download(ea_model_path, "config.json")
        config = EConfig.from_pretrained(config_path)
        with open(config_path, "r", encoding="utf-8") as f:
            conf = json.loads(f.read())
        bias = conf.get("bias", True)

        if use_eagle3:
            layer = DraftModelEagle3(
                config,
                load_emb=True,
                path=base_model_path,
                bias=bias,
                total_tokens=total_token,
                depth=depth,
                top_k=top_k,
                threshold=threshold,
            )
        else:
            layer = DraftModelLegacy(
                config,
                load_emb=True,
                path=base_model_path,
                bias=bias,
                total_tokens=total_token,
                depth=depth,
                top_k=top_k,
                threshold=threshold,
            )

        try:
            weights_path = os.path.join(ea_model_path, "pytorch_model.bin")
            if not os.path.exists(weights_path):
                weights_path = hf_hub_download(ea_model_path, "pytorch_model.bin")
            state_dict = torch.load(weights_path, map_location="cpu")
        except Exception:
            from safetensors.torch import load_file

            weights_path = os.path.join(ea_model_path, "model.safetensors")
            if not os.path.exists(weights_path):
                weights_path = hf_hub_download(ea_model_path, "model.safetensors")
            state_dict = load_file(weights_path)

        layer.load_state_dict(state_dict, strict=False)
        return layer

    @staticmethod
    def _load_base_lm_head(
        base_model_path: str, device: torch.device, dtype: torch.dtype
    ) -> torch.nn.Linear:
        """Download only the safetensors shard containing lm_head.weight from HF."""
        from safetensors import safe_open

        # Locate the shard that holds lm_head.weight via the index file.
        index_json_path = os.path.join(base_model_path, "model.safetensors.index.json")
        if not os.path.exists(index_json_path):
            index_json_path = hf_hub_download(base_model_path, "model.safetensors.index.json")
        with open(index_json_path, "r", encoding="utf-8") as f:
            weight_map = json.loads(f.read())["weight_map"]
        shard_name = weight_map["lm_head.weight"]
        local_shard = os.path.join(base_model_path, shard_name)
        if not os.path.exists(local_shard):
            local_shard = hf_hub_download(base_model_path, shard_name)

        with safe_open(local_shard, framework="pt", device="cpu") as f:
            w = f.get_tensor("lm_head.weight").to(dtype)

        vocab_size, hidden_size = w.shape
        head = torch.nn.Linear(hidden_size, vocab_size, bias=False)
        head.weight.data = w
        head.to(device=device, dtype=dtype)
        head.eval()
        for p in head.parameters():
            p.requires_grad = False
        print(f"[draft_worker] loaded base lm_head.weight from HF: {vocab_size}×{hidden_size}")
        return head

    def propose_tree(
        self, hidden_states: List[List[float]], input_ids: List[int]
    ) -> Tuple[List[int], List[int], List[List[int]], List[int]]:
        if self.use_eagle:
            return self._propose_tree_eagle(hidden_states, input_ids)
        return self._propose_tree_mock(hidden_states)

    def _propose_tree_mock(
        self, _hidden_states: List[List[float]]
    ) -> Tuple[List[int], List[int], List[List[int]], List[int]]:
        # Build a tiny synthetic tree with root + top_k * depth tokens.
        total = self.top_k * self.tree_depth
        draft_tokens = torch.randint(0, self.vocab_size, (total + 1,), generator=self.gen).tolist()
        tree_position_ids = [0] + [i // self.top_k + 1 for i in range(total)]
        parent_indices = [-1]
        for d in range(self.tree_depth):
            for leaf in range(self.top_k):
                if d == 0:
                    parent_indices.append(0)
                else:
                    parent_indices.append(1 + (d - 1) * self.top_k + leaf)

        # Path mapping for posterior evaluation.
        retrieve_indices = []
        for leaf in range(self.top_k):
            path = [0]
            for d in range(self.tree_depth):
                idx = 1 + d * self.top_k + leaf
                path.append(idx)
            retrieve_indices.append(path)
        return draft_tokens, tree_position_ids, retrieve_indices, parent_indices

    def _propose_tree_eagle(
        self, hidden_states: List[List[float]], input_ids: List[int]
    ) -> Tuple[List[int], List[int], List[List[int]], List[int]]:
        hidden_t = torch.tensor(hidden_states, dtype=self.compute_dtype, device=self.device).unsqueeze(0)
        # cnets1.topK_genrate does:
        #   input_ids = input_ids[:, 1:]          # strip first token
        #   if stable_kv:
        #       input_ids = input_ids[:, kv_len:]  # strip cached prefix
        #   fc(cat(embed(input_ids), hidden_states))
        #
        # So the final input_ids after slicing MUST have the same seq-length
        # as hidden_states.
        #
        # First call (stable_kv==None): hidden has P positions (full prefill),
        #   input_ids[:, 1:] has P tokens → match.
        # Subsequent calls (stable_kv!=None): hidden has A+1 positions (new
        #   accepted hidden only), input_ids[:, 1:][:, kv_len:] has A+1 → match.
        #
        # We pass the FULL input_ids — topK_genrate handles the slicing.
        hidden_len = int(hidden_t.shape[1])
        if len(input_ids) < hidden_len + 1:
            raise ValueError(
                f"input_ids is too short for draft proposal: got {len(input_ids)}, "
                f"need at least {hidden_len + 1} for hidden_len={hidden_len}"
            )
        input_ids_t = torch.tensor(input_ids, dtype=torch.long, device=self.device).unsqueeze(0)
        # Let stable_kv accumulate across rounds so draft benefits from full
        # prefix context, matching the original single-machine EAGLE behaviour.
        # We only reset at the start of a new generation session (via reset()).
        # EAGLE-1/2 draft layer expects a callable head(hidden)->logits.
        # For EAGLE3, the draft layer has its own lm_head.
        # For EAGLE1/2 (cnets1), we must use the base model's real lm_head
        # to match the scoring that the server-side verifier uses.
        if hasattr(self.ea_layer, "lm_head") and self.ea_layer.lm_head is not None:
            head = self.ea_layer.lm_head
        elif self.base_lm_head is not None:
            head = self.base_lm_head
        else:
            raise RuntimeError(
                "No lm_head available for draft scoring. "
                "For EAGLE-1/2 (cnets1), the base model's lm_head.weight must be loaded. "
                "Set local_base_model_path to a valid HF repo id or local path."
            )

        draft_tokens, retrieve_indices, tree_mask, tree_position_ids = self.ea_layer.topK_genrate(
            hidden_t,
            input_ids_t,
            head=head,
            logits_processor=None,
        )

        parent_indices = self._parents_from_tree_mask(tree_mask[0, 0])
        return (
            draft_tokens[0].detach().cpu().tolist(),
            tree_position_ids.detach().cpu().tolist(),
            retrieve_indices.detach().cpu().tolist(),
            parent_indices,
        )

    @staticmethod
    def _parents_from_tree_mask(tree_mask_2d: torch.Tensor) -> List[int]:
        parent_indices = [-1]
        # Nodes are in draft_tokens order; each row marks visible ancestors.
        for node in range(1, tree_mask_2d.shape[0]):
            visible = torch.nonzero(tree_mask_2d[node] > 0, as_tuple=True)[0].tolist()
            ancestors = [idx for idx in visible if idx < node]
            if not ancestors:
                parent_indices.append(0)
            else:
                parent_indices.append(max(ancestors))
        return parent_indices

    def evaluate_posterior(
        self, logits_by_path: List[List[List[float]]], candidates: List[List[int]]
    ) -> Tuple[int, int]:
        """
        Match EAGLE greedy verification semantics in `evaluate_posterior`.
        """
        logits = torch.tensor(logits_by_path, dtype=torch.float32)
        cand = torch.tensor(candidates, dtype=torch.long)
        posterior_mask = (cand[:, 1:] == torch.argmax(logits[:, :-1], dim=-1)).int()
        candidates_accept_length = torch.cumprod(posterior_mask, dim=1).sum(dim=1)
        accept_length = int(candidates_accept_length.max().item())
        if accept_length == 0:
            best_candidate = 0
        else:
            best_candidate = int(torch.argmax(candidates_accept_length).item())
        return best_candidate, accept_length

