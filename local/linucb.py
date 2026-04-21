from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Dict, List

import numpy as np


ACTION_RATIOS: Dict[str, float] = {
    "Lx": 1.00,  # No pruning (baseline only)
    "L0": 0.70,  # Safe
    "L1": 0.50,  # Base
    "L2": 0.30,  # Aggressive
    "L3": 0.12,  # Extreme
}


def build_context_vector(
    entropy: float,
    varentropy: float,
    top1_confidence: float,
    feature_mode: str = "all",
) -> np.ndarray:
    # Include bias term.
    base = {
        "entropy": float(np.asarray(entropy).reshape(-1)[0]),
        "varentropy": float(np.asarray(varentropy).reshape(-1)[0]),
        "top1_confidence": float(np.asarray(top1_confidence).reshape(-1)[0]),
    }
    if feature_mode == "entropy":
        vals = [1.0, base["entropy"]]
    elif feature_mode == "varentropy":
        vals = [1.0, base["varentropy"]]
    elif feature_mode == "top1":
        vals = [1.0, base["top1_confidence"]]
    elif feature_mode == "entropy_varentropy":
        vals = [1.0, base["entropy"], base["varentropy"]]
    elif feature_mode == "entropy_top1":
        vals = [1.0, base["entropy"], base["top1_confidence"]]
    elif feature_mode == "varentropy_top1":
        vals = [1.0, base["varentropy"], base["top1_confidence"]]
    else:
        vals = [1.0, base["entropy"], base["varentropy"], base["top1_confidence"]]
    return np.asarray(vals, dtype=np.float64)


@dataclass
class LinUCBConfig:
    alpha: float = 0.8
    feature_mode: str = "all"
    include_lx_action: bool = True
    l3_min_verify_s: float = 0.0


class LinUCBAgent:
    def __init__(self, cfg: LinUCBConfig):
        self.cfg = cfg
        self.actions: List[str] = ["L0", "L1", "L2", "L3"]
        if cfg.include_lx_action:
            self.actions = ["Lx"] + self.actions
        self._dim = len(build_context_vector(0.0, 0.0, 0.0, cfg.feature_mode))
        self.A = {a: np.eye(self._dim, dtype=np.float64) for a in self.actions}
        self.b = {a: np.zeros((self._dim, 1), dtype=np.float64) for a in self.actions}

    def select_action(self, x: np.ndarray, verify_s: float | None = None) -> str:
        x = np.asarray(x, dtype=np.float64).reshape(-1, 1)
        scores: Dict[str, float] = {}
        candidate_actions = list(self.actions)
        # Guardrail: only allow the most aggressive action when network/server RTT is high enough.
        if (
            verify_s is not None
            and self.cfg.l3_min_verify_s > 0.0
            and verify_s < self.cfg.l3_min_verify_s
            and "L3" in candidate_actions
        ):
            candidate_actions.remove("L3")
        if not candidate_actions:
            candidate_actions = list(self.actions)
        for a in candidate_actions:
            A_inv = np.linalg.inv(self.A[a])
            theta = A_inv @ self.b[a]
            exploit = float((theta.T @ x).item())
            ucb_var = float((x.T @ A_inv @ x).item())
            explore = self.cfg.alpha * float(np.sqrt(max(ucb_var, 0.0)))
            scores[a] = exploit + explore
        best = max(scores.values())
        # 分数相同时勿固定选 L0（列表首项），否则 bandit 会锁死。
        tie_eps = 1e-9
        tied = [a for a, s in scores.items() if s >= best - tie_eps]
        return random.choice(tied)

    def update(self, action: str, x: np.ndarray, reward: float) -> None:
        x = np.asarray(x, dtype=np.float64).reshape(-1, 1)
        self.A[action] = self.A[action] + (x @ x.T)
        self.b[action] = self.b[action] + float(reward) * x

