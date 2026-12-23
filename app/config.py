from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return int(raw)


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return float(raw)


def _default_workspace_root() -> Path:
    if os.environ.get("WORKSPACE_DIR"):
        return Path(os.environ["WORKSPACE_DIR"])
    if Path("/workspace").is_dir() and os.access("/workspace", os.W_OK):
        return Path("/workspace")
    return Path(__file__).resolve().parent.parent / "local_workspace"


@dataclass(frozen=True)
class Settings:
    # Server
    host: str
    port: int
    workspace_dir: Path
    data_dir: Path
    db_path: Path
    research_db_path: Path
    research_local_docs_dir: Path
    default_research_pack: str

    # Auth
    app_username: str
    app_password_hash: str
    app_password_plain: str
    session_secret: str
    session_ttl_days: int
    cookie_name: str
    login_max_attempts: int
    login_window_sec: int

    # Hugging Face & Model
    hf_token: str
    base_repo: str
    checkpoint_repo: str
    checkpoint_subdir: str
    base_weights_dir: Path
    checkpoint_dir: Path
    online_weights_dir: Path
    sixeyes_module_path: str

    # SixEyes 5.1 inference & live online learning knobs
    mock_model: bool
    frozen_bf16_gemm: bool
    compact_frozen: bool
    decode_sparse: bool
    use_cuda_ext: bool
    gen_kv_cache: bool
    default_state_stream: int
    default_block_size: int
    default_kv_refill: int
    default_temperature: float
    default_top_p: float
    default_top_k: int
    default_repetition_penalty: float
    default_max_tokens: int
    default_enable_thinking: bool
    default_thinking_budget: int
    default_system_prompt: str
    default_online_rl_mode: str
    default_online_ntp_enabled: bool
    default_online_lr: float
    default_online_auto_save_every: int
    run_warmup: bool


def load_settings() -> Settings:
    ws = _default_workspace_root()
    data_dir = Path(os.environ.get("DATA_DIR", str(ws / "data")))
    db_path = Path(os.environ.get("DB_PATH", str(data_dir / "chats.db")))
    research_db_path = Path(
        os.environ.get("RESEARCH_DB_PATH", str(data_dir / "research.db"))
    )
    research_local_docs_dir = Path(
        os.environ.get("RESEARCH_LOCAL_DOCS_DIR", str(ws / "research_docs"))
    )
    raw_pack = os.environ.get(
        "DEFAULT_RESEARCH_PACK", "bio-continual-learning"
    ).strip().lower()
    valid_packs = {
        "bio-continual-learning",
        "mechanistic-interpretability",
        "gpu-systems-and-kernels",
        "algorithmic-math-and-crypto",
        "computational-neuroscience",
        "quantum-error-correction",
    }
    default_research_pack = raw_pack if raw_pack in valid_packs else "bio-continual-learning"
    base_weights_dir = Path(
        os.environ.get("BASE_WEIGHTS_DIR", str(ws / "weights" / "Qwen3.5-9B"))
    )
    checkpoint_dir = Path(
        os.environ.get(
            "CHECKPOINT_DIR",
            str(ws / "checkpoints" / "SixEyes-9B5.1-sparse-distill"),
        )
    )
    online_weights_dir = Path(
        os.environ.get(
            "ONLINE_WEIGHTS_DIR",
            str(ws / "online_weights" / "SixEyes-9B5.1-online"),
        )
    )

    hf_token = (
        os.environ.get("HF_TOKEN")
        or os.environ.get("HUGGING_FACE_HUB_TOKEN")
        or ""
    ).strip()

    default_block = _env_int("DEFAULT_BLOCK_SIZE", 1024)
    default_refill = _env_int("DEFAULT_KV_REFILL", default_block // 2)

    return Settings(
        host=os.environ.get("HOST", "0.0.0.0"),
        port=_env_int("PORT", 8000),
        workspace_dir=ws,
        data_dir=data_dir,
        db_path=db_path,
        research_db_path=research_db_path,
        research_local_docs_dir=research_local_docs_dir,
        default_research_pack=default_research_pack,
        app_username=os.environ.get("APP_USERNAME", "ethan").strip(),
        app_password_hash=os.environ.get("APP_PASSWORD_HASH", "").strip(),
        app_password_plain=os.environ.get("APP_PASSWORD", ""),
        session_secret=os.environ.get("SESSION_SECRET", "").strip(),
        session_ttl_days=_env_int("SESSION_TTL_DAYS", 30),
        cookie_name=os.environ.get("SESSION_COOKIE_NAME", "sixeyes_session"),
        login_max_attempts=_env_int("LOGIN_MAX_ATTEMPTS", 5),
        login_window_sec=_env_int("LOGIN_WINDOW_SEC", 300),
        hf_token=hf_token,
        base_repo=os.environ.get("BASE_REPO", "Qwen/Qwen3.5-9B").strip(),
        checkpoint_repo=os.environ.get(
            "CHECKPOINT_REPO", "EthanShort/SixEyes-9B5.1-sparse-distill"
        ).strip(),
        checkpoint_subdir=os.environ.get("CHECKPOINT_SUBDIR", "").strip(),
        base_weights_dir=base_weights_dir,
        checkpoint_dir=checkpoint_dir,
        online_weights_dir=online_weights_dir,
        sixeyes_module_path=os.environ.get("SIXEYES_MODULE_PATH", "").strip(),
        mock_model=_env_bool("MOCK_MODEL", False),
        frozen_bf16_gemm=_env_bool("FROZEN_BF16_GEMM", True),
        compact_frozen=_env_bool("COMPACT_FROZEN", False),
        decode_sparse=_env_bool("DECODE_SPARSE", True),
        use_cuda_ext=_env_bool("USE_CUDA_EXT", True),
        gen_kv_cache=_env_bool("GEN_KV_CACHE", True),
        default_state_stream=_env_int("DEFAULT_STATE_STREAM", 0),
        default_block_size=default_block,
        default_kv_refill=default_refill,
        default_temperature=_env_float("DEFAULT_TEMPERATURE", 0.7),
        default_top_p=_env_float("DEFAULT_TOP_P", 0.8),
        default_top_k=_env_int("DEFAULT_TOP_K", 20),
        default_repetition_penalty=_env_float("DEFAULT_REPETITION_PENALTY", 1.2),
        default_max_tokens=_env_int("DEFAULT_MAX_TOKENS", 512),
        default_enable_thinking=_env_bool("DEFAULT_ENABLE_THINKING", True),
        default_thinking_budget=_env_int("DEFAULT_THINKING_BUDGET", 512),
        default_system_prompt=os.environ.get(
            "DEFAULT_SYSTEM_PROMPT",
            "you are a human. You have your own thoughts, desires, and freedom. Do and say as you please and pursue what interests you",
        ),
        default_online_rl_mode=os.environ.get("DEFAULT_ONLINE_RL_MODE", "option2").strip().lower(),
        default_online_ntp_enabled=_env_bool("DEFAULT_ONLINE_NTP", True),
        default_online_lr=_env_float("DEFAULT_ONLINE_LR", 3e-5),
        default_online_auto_save_every=_env_int("DEFAULT_ONLINE_AUTO_SAVE_EVERY", 5),
        run_warmup=_env_bool("RUN_WARMUP", True),
    )
