from typing import List, Optional

from pydantic import BaseModel, Field


class CreateSessionRequest(BaseModel):
    model_name: str = "meta-llama/Llama-2-7b-hf"
    ea_model_path: Optional[str] = None
    use_eagle3: bool = True
    total_token: int = 60
    depth: int = 7
    top_k: int = 10
    threshold: float = 1.0
    device: str = "cuda"
    dtype: str = "float16"
    max_length: int = 512
    use_mock: bool = True


class CreateSessionResponse(BaseModel):
    session_id: str


class PrefillRequest(BaseModel):
    input_ids: List[int] = Field(default_factory=list)
    return_hidden: bool = True


class PrefillResponse(BaseModel):
    next_token: int
    hidden_states: Optional[List[List[float]]] = None
    seq_len: int


class TreeDecodeRequest(BaseModel):
    tree_candidates: List[int]
    tree_position_ids: List[int]
    retrieve_indices: List[List[int]]
    parent_indices: Optional[List[int]] = None
    tree_mask: Optional[List[List[float]]] = None
    return_hidden: bool = True


class TreeDecodeResponse(BaseModel):
    logits_by_path: List[List[List[float]]]
    hidden_states: Optional[List[List[float]]] = None


class VerifyCommitRequest(BaseModel):
    tree_candidates: List[int]
    tree_position_ids: List[int]
    retrieve_indices: List[List[int]]
    parent_indices: Optional[List[int]] = None
    tree_mask: Optional[List[List[float]]] = None
    compression_action: str = "L1"
    # sparse only
    hidden_transport: str = "sparse"


class VerifyCommitResponse(BaseModel):
    newly_accepted_tokens: List[int]
    next_token: int
    hidden_transport: str = "sparse"
    accepted_hidden_states: Optional[List[List[float]]] = None
    accepted_hidden_sparse_indices: Optional[List[List[int]]] = None
    accepted_hidden_sparse_values: Optional[List[List[float]]] = None
    accepted_hidden_b64: Optional[str] = None
    hidden_num_rows: int = 0
    hidden_dim: int = 0
    int8_scale: Optional[float] = None
    best_candidate: int
    accept_length: int
    seq_len: int
    retained_ratio: float
    entropy: float
    varentropy: float
    top1_confidence: float


class CommitRequest(BaseModel):
    candidates: List[List[int]]
    best_candidate: int
    accept_length: int
    retrieve_indices: List[List[int]]


class CommitResponse(BaseModel):
    committed_tokens: List[int]
    seq_len: int
    next_token_logits: List[float]

