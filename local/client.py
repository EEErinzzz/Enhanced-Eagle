from __future__ import annotations

from typing import List, Optional

import requests


class RemoteBaseClient:
    def __init__(
        self,
        base_url: str,
        *,
        create_session_timeout_s: int = 30,
        prefill_timeout_s: int = 30,
        tree_decode_timeout_s: int = 60,
        commit_timeout_s: int = 30,
        close_timeout_s: int = 10,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.create_session_timeout_s = create_session_timeout_s
        self.prefill_timeout_s = prefill_timeout_s
        self.tree_decode_timeout_s = tree_decode_timeout_s
        self.commit_timeout_s = commit_timeout_s
        self.close_timeout_s = close_timeout_s
        # Persistent session: TCP keep-alive avoids per-request TLS handshake.
        self._session = requests.Session()
        self._session.headers.update({
            "Accept-Encoding": "gzip, deflate",
            "Connection": "keep-alive",
        })

    def create_session(
        self,
        *,
        use_mock: bool = True,
        model_name: Optional[str] = None,
        ea_model_path: Optional[str] = None,
        use_eagle3: bool = True,
        total_token: int = 60,
        depth: int = 7,
        top_k: int = 10,
        threshold: float = 1.0,
        device: str = "cuda",
        dtype: str = "float16",
        max_length: int = 512,
    ) -> str:
        payload = {
            "use_mock": use_mock,
            "use_eagle3": use_eagle3,
            "total_token": total_token,
            "depth": depth,
            "top_k": top_k,
            "threshold": threshold,
            "device": device,
            "dtype": dtype,
            "max_length": max_length,
        }
        if model_name:
            payload["model_name"] = model_name
        if ea_model_path:
            payload["ea_model_path"] = ea_model_path
        resp = self._session.post(
            f"{self.base_url}/session/create",
            json=payload,
            timeout=self.create_session_timeout_s,
        )
        resp.raise_for_status()
        return resp.json()["session_id"]

    def prefill(self, session_id: str, input_ids: List[int]) -> dict:
        resp = self._session.post(
            f"{self.base_url}/session/{session_id}/prefill",
            json={"input_ids": input_ids, "return_hidden": True},
            timeout=self.prefill_timeout_s,
        )
        resp.raise_for_status()
        return resp.json()

    def tree_decode(
        self,
        session_id: str,
        tree_candidates: List[int],
        tree_position_ids: List[int],
        retrieve_indices: List[List[int]],
        parent_indices: List[int],
    ) -> dict:
        resp = self._session.post(
            f"{self.base_url}/session/{session_id}/tree_decode",
            json={
                "tree_candidates": tree_candidates,
                "tree_position_ids": tree_position_ids,
                "retrieve_indices": retrieve_indices,
                "parent_indices": parent_indices,
                "return_hidden": True,
            },
            timeout=self.tree_decode_timeout_s,
        )
        resp.raise_for_status()
        return resp.json()

    def commit(
        self,
        session_id: str,
        candidates: List[List[int]],
        best_candidate: int,
        accept_length: int,
        retrieve_indices: List[List[int]],
    ) -> dict:
        resp = self._session.post(
            f"{self.base_url}/session/{session_id}/commit",
            json={
                "candidates": candidates,
                "best_candidate": best_candidate,
                "accept_length": accept_length,
                "retrieve_indices": retrieve_indices,
            },
            timeout=self.commit_timeout_s,
        )
        resp.raise_for_status()
        return resp.json()

    def verify_commit(
        self,
        session_id: str,
        tree_candidates: List[int],
        tree_position_ids: List[int],
        retrieve_indices: List[List[int]],
        parent_indices: List[int],
        compression_action: str = "L1",
        hidden_transport: str = "int8_b64",
    ) -> dict:
        resp = self._session.post(
            f"{self.base_url}/session/{session_id}/verify_commit",
            json={
                "tree_candidates": tree_candidates,
                "tree_position_ids": tree_position_ids,
                "retrieve_indices": retrieve_indices,
                "parent_indices": parent_indices,
                "compression_action": compression_action,
                "hidden_transport": hidden_transport,
            },
            timeout=self.tree_decode_timeout_s,
        )
        resp.raise_for_status()
        return resp.json()

    def close(self, session_id: str) -> None:
        try:
            self._session.delete(
                f"{self.base_url}/session/{session_id}",
                timeout=self.close_timeout_s,
            )
        except requests.RequestException as exc:
            # Cleanup is best-effort; don't hide the primary inference error.
            print(f"Warning: failed to close remote session {session_id}: {exc}")

    def admin_reset(self) -> None:
        resp = self._session.post(
            f"{self.base_url}/admin/reset",
            timeout=self.close_timeout_s,
        )
        resp.raise_for_status()

