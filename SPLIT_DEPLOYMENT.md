# EAGLE Split Deployment (`local/` + `server/`)

This scaffold separates inference into:

- `local/`: draft model logic + orchestration loop
- `server/`: base model service + KV cache ownership

## Directory Layout

- `local/main.py`: run local orchestrator demo
- `local/draft_worker.py`: local draft proposal (`mock` or real EAGLE `topK_genrate`)
- `local/client.py`: HTTP client for remote base server
- `server/app.py`: FastAPI service
- `server/session_manager.py`: per-request session lifecycle
- `server/model_worker.py`: real EAGLE base-model execution + KV ownership
- `server/schemas.py`: API request/response models

## Run

### 1) Start remote base server

```bash
pip install -r server/requirements.txt
uvicorn server.app:app --host 0.0.0.0 --port 8000
```

### 2) Run local draft side

```bash
pip install -r local/requirements.txt
python -m local.main
```

## Protocol (Primary)

- **Primary tree protocol:** local sends `parent_indices` to `/tree_decode`.
- Server reconstructs `tree_mask` internally via `build_tree_mask(parent_indices)`.
- This keeps tree-attention logic deterministic at base side and reduces payload size.

`TreeDecodeRequest` fields:

- `tree_candidates`
- `tree_position_ids`
- `retrieve_indices`
- `parent_indices` (recommended)
- `tree_mask` (optional compatibility fallback)

## Real EAGLE wiring (current status)

Server-side (`server/model_worker.py`) now uses:

1. **Session create**  
   `EaModel.from_pretrained(...)`

2. **KV init / reuse**  
   `initialize_past_key_values(...)`

3. **Prefill**  
   `initialize_tree(...)`

4. **Tree decode**  
   `tree_decoding(...)` with server-owned KV and server-generated `tree_mask`

5. **Commit**  
   KV copy/compact logic equivalent to `update_inference_inputs(...)` KV update segment

## Recommended production protocol

- Keep all KV cache on `server/` only.
- Send only small tensors (`tree_candidates`, `retrieve_indices`, `parent_indices`, selected indices).
- Optionally use gRPC/MessagePack for lower serialization overhead than JSON.

## Local Draft Modes

- `use_eagle_draft = false` (default): mock tree proposer for lightweight smoke tests.
- `use_eagle_draft = true`: local `draft_worker` loads EAGLE draft layer and directly calls
  `topK_genrate(...)`, then converts returned `tree_mask` to `parent_indices` for transport.

When enabling real local draft, set in `local/config.py`:

- `ea_model_path`
- `base_model_path`
- `use_eagle3`
- `draft_total_token`, `draft_depth`, `draft_top_k`, `draft_threshold`
