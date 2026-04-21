from __future__ import annotations

import gc
from dataclasses import dataclass
from typing import Dict, Union
from uuid import uuid4

import torch

from .model_worker import EagleBaseModelRunner, MockBaseModelRunner, SessionState


@dataclass
class SessionHandle:
    state: SessionState
    runner: Union[EagleBaseModelRunner, MockBaseModelRunner]


class SessionManager:
    def __init__(self) -> None:
        self.sessions: Dict[str, SessionHandle] = {}
        self._shared_runner: Union[EagleBaseModelRunner, MockBaseModelRunner, None] = None
        self._shared_runner_key: tuple | None = None

    def create(
        self,
        *,
        use_mock: bool,
        model_name: str,
        ea_model_path: str,
        use_eagle3: bool,
        total_token: int,
        depth: int,
        top_k: int,
        threshold: float,
        device: str,
        dtype: str,
        max_length: int,
    ) -> str:
        session_id = str(uuid4())
        runner_key = (
            use_mock,
            model_name,
            use_eagle3,
            total_token,
            depth,
            top_k,
            threshold,
            device,
            dtype,
            max_length,
        )
        if self._shared_runner is None or self._shared_runner_key != runner_key:
            # Runner key changed: drop all sessions bound to old runner and release GPU memory.
            self.sessions.clear()
            if isinstance(self._shared_runner, EagleBaseModelRunner):
                self._shared_runner.release()
            self._shared_runner = None
            self._shared_runner_key = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.ipc_collect()
            if use_mock:
                runner = MockBaseModelRunner()
            else:
                runner = EagleBaseModelRunner(
                    base_model_path=model_name,
                    use_eagle3=use_eagle3,
                    total_token=total_token,
                    depth=depth,
                    top_k=top_k,
                    threshold=threshold,
                    device=device,
                    dtype=dtype,
                    max_length=max_length,
                )
            self._shared_runner = runner
            self._shared_runner_key = runner_key
        runner = self._shared_runner
        self.sessions[session_id] = SessionHandle(
            state=SessionState(),
            runner=runner,
        )
        return session_id

    def get(self, session_id: str) -> SessionHandle:
        if session_id not in self.sessions:
            raise KeyError(f"Unknown session_id: {session_id}")
        return self.sessions[session_id]

    def close(self, session_id: str) -> None:
        self.sessions.pop(session_id, None)

    def reset_all(self) -> None:
        self.sessions.clear()
        if isinstance(self._shared_runner, EagleBaseModelRunner):
            self._shared_runner.release()
        self._shared_runner = None
        self._shared_runner_key = None

