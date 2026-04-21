from dataclasses import dataclass


@dataclass
class LocalConfig:
    server_base_url: str = "https://uu858080-8053-38c4bebb.westc.seetacloud.com:8443"
    server_use_mock: bool = False
    server_device: str = "cuda"
    server_dtype: str = "bfloat16"
    create_session_timeout_s: int = 60
    prefill_timeout_s: int = 60
    tree_decode_timeout_s: int = 300
    commit_timeout_s: int = 120
    close_timeout_s: int = 30
    # A/B 对比时请保持两次运行使用同一数值（勿在两次之间改这里）。
    max_steps: int = 40
    # Stop speculative loop after this many generated tokens (verifier output ids).
    max_output_tokens: int = 512
    top_k: int = 10
    tree_depth: int = 5
    use_eagle_draft: bool = True
    use_eagle3: bool = False
    # Local draft-side paths
    # 本地 draft
    local_ea_model_path = "/Users/erin/Desktop/SDP2/EAGLE/EAGLE-Qwen2-7B-Instruct"
    local_base_model_path = "Qwen/Qwen2-7B-Instruct"   # 建议用 HF repo id，自动拉 embedding
    tokenizer_path: str = "Qwen/Qwen2-7B-Instruct"
    prompt_text: str = "please introduce what is EAGLE"
    use_chat_template: bool = False

    # Remote server-side paths (resolved on remote machine)
    server_base_model_path: str = "/root/autodl-tmp/Enhanced-Eagle/Qwen2-7B-Instruct"
    # Server-side KV cache allocation upper bound; lower this if CUDA OOM appears.
    server_max_length: int = 512
    skip_special_tokens: bool = True
    draft_total_token: int = 60
    draft_depth: int = 5
    draft_top_k: int = 10
    draft_threshold: float = 1.0
    # Local draft compute dtype. Keep this aligned with server_dtype whenever possible.
    local_draft_dtype: str = "bfloat16"
    # Device for local draft model: cpu | mps | cuda.
    local_draft_device: str = "cpu"
    # LinUCB 与 hidden_transport 独立；A/B 时两次运行保持一致。
    use_linucb_compression: bool = True
    # 探索强度：0.2–0.4 较稳；过高会乱跳压缩档。
    linucb_alpha: float = 0.3
    # 带宽惩罚：0.3–0.7；过高会过度偏向激进压缩、拉低 accept_length。
    linucb_lambda_bw: float = 0.5
    # accept_length 低于目标值时的惩罚强度（越大越保守压缩）。
    linucb_lambda_accept: float = 0.8
    # 目标 accept_length（建议 2.0~2.5）；低于该值会触发惩罚。
    linucb_accept_target: float = 2.0
    # accept 惩罚幂次；2.0 为平方惩罚（更强抑制低 accept）。
    linucb_accept_penalty_power: float = 2.0
    # 只有当上一轮 verify RTT >= 该阈值（秒）时，LinUCB 才允许选择 L3。
    linucb_l3_min_verify_s: float = 0.8
    # 低 accept 时额外放大系数（0 关闭；>0 时会更强地偏向少压缩）。
    linucb_low_accept_boost: float = 1.0
    # 触发高 RTT 压缩偏好的参考值（秒）。
    linucb_rtt_ref_s: float = 1.3
    # RTT 高于参考值时，带宽惩罚放大系数（越大越倾向更多压缩）。
    linucb_rtt_bw_boost: float = 1.0
    # python -m local.main 时打印每轮汇总：share / mean RTT / base / ret / tps
    linucb_print_stats: bool = True
    # all | entropy | varentropy | top1 | entropy_varentropy | entropy_top1 | varentropy_top1
    linucb_feature_mode: str = "all"
    # 固定为 int8_b64：以量化二进制传 hidden，降低 JSON 传输开销。
    hidden_transport: str = "int8_b64"
    
