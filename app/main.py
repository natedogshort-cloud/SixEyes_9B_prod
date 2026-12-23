from __future__ import annotations

import asyncio
import json
import logging
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Optional

from fastapi import Depends, FastAPI, HTTPException, Query, Request, Response, status
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .auth import AuthManager
from .config import Settings, load_settings
from .db import ChatDB
from .engine import BaseSixEyesEngine, GenerationParams, create_engine

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("sixeyes.web")

STATIC_DIR = Path(__file__).resolve().parent.parent / "static"


class LoginRequest(BaseModel):
    username: str = Field(..., min_length=1, max_length=128)
    password: str = Field(..., min_length=1, max_length=512)
    remember: bool = True


class CreateConversationRequest(BaseModel):
    title: str = Field(default="New chat", max_length=200)
    system_prompt: Optional[str] = None
    settings: Optional[dict[str, Any]] = None


class UpdateConversationRequest(BaseModel):
    title: Optional[str] = Field(default=None, max_length=200)
    system_prompt: Optional[str] = None
    settings: Optional[dict[str, Any]] = None


class ChatRequest(BaseModel):
    message: Optional[str] = None
    regenerate: bool = False
    edit_message_id: Optional[int] = None
    system_prompt: Optional[str] = None
    max_tokens: Optional[int] = Field(default=None, ge=1, le=4096)
    temperature: Optional[float] = Field(default=None, ge=0.0, le=2.0)
    top_p: Optional[float] = Field(default=None, ge=0.01, le=1.0)
    top_k: Optional[int] = Field(default=None, ge=1, le=500)
    repetition_penalty: Optional[float] = Field(default=None, ge=1.0, le=2.0)
    enable_thinking: Optional[bool] = None
    thinking_budget: Optional[int] = Field(default=None, ge=16, le=4096)
    state_stream: Optional[int] = Field(default=None, ge=0, le=31)
    block_size: Optional[int] = Field(default=None, ge=128, le=8192)
    kv_refill: Optional[int] = Field(default=None, ge=64, le=4096)
    seed: Optional[int] = None


class ImportRequest(BaseModel):
    version: Optional[int] = 1
    app: Optional[str] = None
    exported_at: Optional[float] = None
    conversations: list[dict[str, Any]]


class HyperparamsPatchRequest(BaseModel):
    pot_per_step: Optional[int] = Field(default=None, ge=1, le=512)
    dexat_dev: Optional[float] = Field(default=None, ge=-10.0, le=10.0)
    dexat_bias: Optional[float] = Field(default=None, ge=-10.0, le=10.0)
    dexat_short_tau: Optional[float] = Field(default=None, gt=0.0, le=500.0)
    dep_base: Optional[float] = Field(default=None, ge=1.0, le=1000.0)
    depot_low: Optional[int] = Field(default=None, ge=1, le=4096)
    depot_high: Optional[int] = Field(default=None, ge=1, le=4096)
    gen_temperature: Optional[float] = Field(default=None, ge=0.0, le=5.0)


class OnlineConfigPatchRequest(BaseModel):
    rl_mode: Optional[str] = None  # "off" | "option2" | "option3"
    option3_enabled: Optional[bool] = None
    online_ntp_enabled: Optional[bool] = None
    ntp_signal_gated: Optional[bool] = None
    ntp_loss_weight: Optional[float] = Field(default=None, ge=0.0, le=5.0)
    online_lr: Optional[float] = Field(default=None, ge=1e-7, le=1e-2)
    critic_lr: Optional[float] = Field(default=None, ge=1e-6, le=1e-2)
    surprise_target: Optional[float] = Field(default=None, ge=0.0, le=100.0)
    homeostat_ema_decay: Optional[float] = Field(default=None, ge=0.0, le=0.999)
    da_ratio_override: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    cross_turn_weight: Optional[float] = Field(default=None, ge=0.0, le=2.0)
    intrinsic_cap: Optional[float] = Field(default=None, ge=0.0, le=2.0)
    open_target: Optional[float] = Field(default=None, ge=1.0, le=256.0)
    open_sigma: Optional[float] = Field(default=None, ge=1.0, le=256.0)
    kl_anchor_weight: Optional[float] = Field(default=None, ge=0.0, le=2.0)
    grad_clip: Optional[float] = Field(default=None, ge=0.0, le=50.0)
    max_protected_slots: Optional[int] = Field(default=None, ge=0, le=448)
    gamma_da: Optional[float] = Field(default=None, ge=0.1, le=0.999)
    gamma_5ht: Optional[float] = Field(default=None, ge=0.1, le=0.999)
    da_lr_min_scale: Optional[float] = Field(default=None, ge=0.1, le=1.0)
    da_lr_max_scale: Optional[float] = Field(default=None, ge=1.0, le=5.0)
    auto_save_every: Optional[int] = Field(default=None, ge=0, le=1000)
    max_update_tokens: Optional[int] = Field(default=None, ge=64, le=2048)


def _auto_title(text: str) -> str:
    clean = " ".join(text.strip().split())
    if not clean:
        return "New chat"
    if len(clean) <= 52:
        return clean
    return clean[:49].rstrip() + "..."


def create_app(settings: Optional[Settings] = None) -> FastAPI:
    cfg = settings or load_settings()
    db = ChatDB(cfg.db_path)
    auth = AuthManager(cfg)
    engine: BaseSixEyesEngine = create_engine(cfg)

    cancel_lock = threading.Lock()
    active_cancel: dict[str, Any] = {"event": None, "busy": False, "conv_id": None}

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        logger.info(
            "Starting SixEyes 9B5.1 web app (db=%s, mock=%s, auth_configured=%s)",
            cfg.db_path,
            cfg.mock_model,
            auth.is_configured,
        )
        engine.start_background_load()
        yield
        with cancel_lock:
            ev = active_cancel["event"]
            if ev is not None:
                ev.set()

    app = FastAPI(title="SixEyes 9B5.1 Chat", lifespan=lifespan)
    app.state.settings = cfg
    app.state.db = db
    app.state.auth = auth
    app.state.engine = engine

    def require_user(request: Request) -> str:
        return auth.require_user(request)

    def default_gen_settings() -> dict[str, Any]:
        return {
            "max_tokens": cfg.default_max_tokens,
            "temperature": cfg.default_temperature,
            "top_p": cfg.default_top_p,
            "top_k": cfg.default_top_k,
            "repetition_penalty": cfg.default_repetition_penalty,
            "enable_thinking": cfg.default_enable_thinking,
            "thinking_budget": cfg.default_thinking_budget,
            "state_stream": cfg.default_state_stream,
            "block_size": cfg.default_block_size,
            "kv_refill": cfg.default_kv_refill,
            "system_prompt": cfg.default_system_prompt,
        }

    # ---------- Health (unauthenticated, minimal) ----------
    @app.get("/api/health")
    def health():
        return {"ok": True}

    # ---------- Auth ----------
    @app.get("/api/auth/me")
    def auth_me(request: Request):
        user = auth.current_user(request)
        return {
            "authenticated": user is not None,
            "username": user,
            "configured": auth.is_configured,
        }

    @app.post("/api/auth/login")
    def auth_login(body: LoginRequest, request: Request, response: Response):
        if not auth.authenticate(request, body.username, body.password):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid username or password",
            )
        auth.set_session_cookie(
            request, response, cfg.app_username, remember=body.remember
        )
        return {"authenticated": True, "username": cfg.app_username}

    @app.post("/api/auth/logout")
    def auth_logout(request: Request, response: Response):
        auth.clear_session_cookie(request, response)
        return {"authenticated": False}

    # ---------- Model & Server Status ----------
    @app.get("/api/status")
    def model_status(_user: str = Depends(require_user)):
        st = engine.get_status()
        st["defaults"] = default_gen_settings()
        st["hyperparams"] = engine.get_hyperparams()
        st["online"] = engine.get_online_state()
        st["db_path"] = str(cfg.db_path)
        return st

    # ---------- Online RL (Option 2 -> Option 3), Online NTP & Separate Weight Persistence ----------
    @app.get("/api/online")
    def get_online_state(_user: str = Depends(require_user)):
        return engine.get_online_state()

    @app.patch("/api/online/config")
    def patch_online_config(
        body: OnlineConfigPatchRequest,
        _user: str = Depends(require_user),
    ):
        raw = body.model_dump()
        updates = {k: raw[k] for k in body.model_fields_set}
        for k, v in updates.items():
            if v is None and k != "da_ratio_override":
                raise HTTPException(status_code=400, detail=f"{k} cannot be null")
        try:
            return engine.set_online_config(updates)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc))

    @app.post("/api/online/save")
    def save_online_weights(_user: str = Depends(require_user)):
        try:
            return engine.save_online_weights()
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc))

    @app.post("/api/online/reset")
    def reset_online_weights(_user: str = Depends(require_user)):
        try:
            return engine.reset_online_weights()
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc))

    # ---------- Dynamic SixEyes NMDA / DEXAT Hyperparameters ----------
    @app.get("/api/hyperparams")
    def get_hyperparams(_user: str = Depends(require_user)):
        return engine.get_hyperparams()

    @app.patch("/api/hyperparams")
    def patch_hyperparams(
        body: HyperparamsPatchRequest,
        _user: str = Depends(require_user),
    ):
        # Use model_fields_set so explicit JSON `null` clears overrides back to trained weights
        raw = body.model_dump()
        updates = {k: raw[k] for k in body.model_fields_set}
        try:
            return engine.set_hyperparams(updates)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.post("/api/hyperparams/reset")
    def reset_hyperparams(_user: str = Depends(require_user)):
        return engine.reset_hyperparams()

    # ---------- Conversations CRUD ----------
    @app.get("/api/conversations")
    def list_conversations(
        q: str = Query(default="", max_length=200),
        _user: str = Depends(require_user),
    ):
        return {"conversations": db.list_conversations(query=q)}

    @app.post("/api/conversations")
    def create_conversation(
        body: CreateConversationRequest,
        _user: str = Depends(require_user),
    ):
        sys_prompt = (
            body.system_prompt
            if body.system_prompt is not None
            else cfg.default_system_prompt
        )
        conv = db.create_conversation(
            title=body.title or "New chat",
            system_prompt=sys_prompt,
            settings=body.settings or {},
        )
        return conv

    @app.get("/api/conversations/{conv_id}")
    def get_conversation(conv_id: str, _user: str = Depends(require_user)):
        conv = db.get_conversation(conv_id)
        if conv is None:
            raise HTTPException(status_code=404, detail="Conversation not found")
        return conv

    @app.patch("/api/conversations/{conv_id}")
    def update_conversation(
        conv_id: str,
        body: UpdateConversationRequest,
        _user: str = Depends(require_user),
    ):
        conv = db.update_conversation(
            conv_id,
            title=body.title,
            system_prompt=body.system_prompt,
            settings=body.settings,
        )
        if conv is None:
            raise HTTPException(status_code=404, detail="Conversation not found")
        return conv

    @app.delete("/api/conversations/{conv_id}")
    def delete_conversation(conv_id: str, _user: str = Depends(require_user)):
        with cancel_lock:
            if active_cancel["busy"] and active_cancel["conv_id"] == conv_id:
                raise HTTPException(
                    status_code=409,
                    detail="Cannot delete a conversation while it is actively generating. Click Stop first.",
                )
        if not db.delete_conversation(conv_id):
            raise HTTPException(status_code=404, detail="Conversation not found")
        engine.clear_pending_turn(conv_id, deleted=True)
        return {"deleted": True, "id": conv_id}

    # ---------- Export / Import JSON ----------
    @app.get("/api/export")
    def export_chats(
        conversation_id: Optional[str] = Query(default=None),
        _user: str = Depends(require_user),
    ):
        payload = db.export_data(conv_id=conversation_id)
        ts = time.strftime("%Y%m%d-%H%M%S")
        fname = f"sixeyes-chats-{ts}.json"
        return JSONResponse(
            content=payload,
            headers={"Content-Disposition": f'attachment; filename="{fname}"'},
        )

    @app.post("/api/import")
    def import_chats(body: ImportRequest, _user: str = Depends(require_user)):
        try:
            result = db.import_data(body.model_dump())
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        return result

    # ---------- Stop Active Generation ----------
    @app.post("/api/chat/stop")
    def stop_generation(_user: str = Depends(require_user)):
        with cancel_lock:
            ev = active_cancel["event"]
            if ev is not None:
                ev.set()
                return {"stopping": True}
        return {"stopping": False}

    # ---------- Streaming Chat (SSE) ----------
    @app.post("/api/conversations/{conv_id}/chat")
    async def chat_stream(
        conv_id: str,
        body: ChatRequest,
        request: Request,
        _user: str = Depends(require_user),
    ):
        conv = db.get_conversation(conv_id)
        if conv is None:
            raise HTTPException(status_code=404, detail="Conversation not found")

        st = engine.get_status()
        if st["state"] != "ready":
            raise HTTPException(
                status_code=503,
                detail=f"Model not ready yet ({st['state']}: {st['stage']})",
            )

        cancel_event = threading.Event()
        with cancel_lock:
            if active_cancel["busy"] or st.get("busy"):
                raise HTTPException(
                    status_code=409,
                    detail="Model is currently generating another response. Please wait or click Stop.",
                )
            active_cancel["busy"] = True
            active_cancel["conv_id"] = conv_id
            active_cancel["event"] = cancel_event

        stream_started = False
        try:
            if body.system_prompt is not None and body.system_prompt != conv["system_prompt"]:
                db.update_conversation(conv_id, system_prompt=body.system_prompt)
                conv["system_prompt"] = body.system_prompt

            user_msg_record: Optional[dict[str, Any]] = None
            new_title: Optional[str] = None

            if body.regenerate:
                engine.clear_pending_turn(conv_id)
                db.delete_last_assistant_message(conv_id)
                conv = db.get_conversation(conv_id)
                if not conv or not conv["messages"]:
                    raise HTTPException(
                        status_code=400, detail="Nothing to regenerate in this conversation."
                    )
            else:
                text = (body.message or "").strip()
                if not text:
                    raise HTTPException(status_code=400, detail="Message cannot be empty.")
                if body.edit_message_id is not None:
                    engine.clear_pending_turn(conv_id)
                    db.truncate_from_message(conv_id, body.edit_message_id)
                user_msg_record = db.add_message(conv_id, "user", text)
                if conv["title"] in ("New chat", "") and len(conv["messages"]) == 0:
                    new_title = _auto_title(text)
                    db.update_conversation(conv_id, title=new_title)
                conv = db.get_conversation(conv_id)

            # Build chat messages for Qwen3.5 chat template
            prompt_messages: list[dict[str, str]] = []
            sys_prompt = (conv["system_prompt"] or "").strip()
            if sys_prompt:
                prompt_messages.append({"role": "system", "content": sys_prompt})
            for m in conv["messages"]:
                if m["role"] in ("user", "assistant"):
                    prompt_messages.append({"role": m["role"], "content": m["content"]})

            saved_cfg = conv.get("settings") or {}
            params = GenerationParams(
                max_tokens=body.max_tokens
                if body.max_tokens is not None
                else int(saved_cfg.get("max_tokens", cfg.default_max_tokens)),
                temperature=body.temperature
                if body.temperature is not None
                else float(saved_cfg.get("temperature", cfg.default_temperature)),
                top_p=body.top_p
                if body.top_p is not None
                else float(saved_cfg.get("top_p", cfg.default_top_p)),
                top_k=body.top_k
                if body.top_k is not None
                else int(saved_cfg.get("top_k", cfg.default_top_k)),
                repetition_penalty=body.repetition_penalty
                if body.repetition_penalty is not None
                else float(saved_cfg.get("repetition_penalty", cfg.default_repetition_penalty)),
                enable_thinking=body.enable_thinking
                if body.enable_thinking is not None
                else bool(saved_cfg.get("enable_thinking", cfg.default_enable_thinking)),
                thinking_budget=body.thinking_budget
                if body.thinking_budget is not None
                else int(saved_cfg.get("thinking_budget", cfg.default_thinking_budget)),
                state_stream=body.state_stream
                if body.state_stream is not None
                else int(saved_cfg.get("state_stream", cfg.default_state_stream)),
                block_size=body.block_size
                if body.block_size is not None
                else int(saved_cfg.get("block_size", cfg.default_block_size)),
                kv_refill=body.kv_refill
                if body.kv_refill is not None
                else int(saved_cfg.get("kv_refill", cfg.default_kv_refill)),
                seed=body.seed,
            )

            loop = asyncio.get_running_loop()
            queue: asyncio.Queue[Optional[dict[str, Any]]] = asyncio.Queue()

            def worker() -> None:
                try:
                    for event in engine.generate_stream(prompt_messages, params, cancel_event, conv_id=conv_id):
                        loop.call_soon_threadsafe(queue.put_nowait, event)
                except Exception as exc:
                    logger.exception("Generation error")
                    loop.call_soon_threadsafe(
                        queue.put_nowait, {"type": "error", "error": str(exc)}
                    )
                finally:
                    with cancel_lock:
                        if active_cancel["event"] is cancel_event:
                            active_cancel["busy"] = False
                            active_cancel["conv_id"] = None
                            active_cancel["event"] = None
                    loop.call_soon_threadsafe(queue.put_nowait, None)

            threading.Thread(target=worker, name="sixeyes-gen", daemon=True).start()
            stream_started = True
        finally:
            if not stream_started:
                with cancel_lock:
                    if active_cancel["event"] is cancel_event:
                        active_cancel["busy"] = False
                        active_cancel["conv_id"] = None
                        active_cancel["event"] = None

        def sse(payload: dict[str, Any]) -> str:
            return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"

        async def event_stream():
            chunks: list[str] = []
            think_chunks: list[str] = []
            think_meta: dict[str, Any] = {}
            online_meta: Optional[dict[str, Any]] = None
            final_stats: dict[str, Any] = {}
            stopped = False
            errored = False
            try:
                yield sse(
                    {
                        "type": "start",
                        "conversation_id": conv_id,
                        "title": new_title or conv["title"],
                        "user_message": user_msg_record,
                    }
                )
                while True:
                    if await request.is_disconnected():
                        cancel_event.set()
                        stopped = True
                        break
                    try:
                        item = await asyncio.wait_for(queue.get(), timeout=0.5)
                    except asyncio.TimeoutError:
                        # Keepalive comment for proxies (RunPod/Cloudflare)
                        yield ": keepalive\n\n"
                        continue
                    if item is None:
                        break
                    etype = item.get("type")
                    if etype == "think_delta":
                        t_piece = item.get("text", "")
                        if t_piece:
                            think_chunks.append(t_piece)
                            yield sse({"type": "think_delta", "text": t_piece})
                    elif etype == "think_done":
                        think_meta = {
                            "thinking_tokens": item.get("thinking_tokens", 0),
                            "thinking_elapsed_sec": item.get("thinking_elapsed_sec", 0.0),
                            "budget_hit": bool(item.get("budget_hit", False)),
                        }
                        yield sse({"type": "think_done", **think_meta})
                    elif etype == "delta":
                        text_piece = item.get("text", "")
                        if text_piece:
                            chunks.append(text_piece)
                            yield sse({"type": "delta", "text": text_piece})
                    elif etype == "online_update":
                        online_meta = item.get("online")
                        yield sse({"type": "online_update", "online": online_meta})
                    elif etype == "online_error":
                        yield sse({"type": "online_error", "error": item.get("error", "")})
                    elif etype == "done":
                        final_stats = item.get("stats", {})
                        stopped = bool(item.get("stopped", False))
                    elif etype == "error":
                        errored = True
                        yield sse(item)
                        break

                full_reply = "".join(chunks)
                full_thinking = "".join(think_chunks).strip()
                if full_reply or full_thinking or not errored:
                    msg_meta: dict[str, Any] = {"stats": final_stats, "stopped": stopped}
                    if full_thinking:
                        msg_meta["thinking"] = full_thinking
                        msg_meta["thinking_meta"] = think_meta
                    if online_meta and isinstance(online_meta.get("telemetry"), dict):
                        msg_meta["online_telemetry"] = online_meta["telemetry"]
                    assistant_msg = db.add_message(
                        conv_id,
                        "assistant",
                        full_reply,
                        meta=msg_meta,
                    )
                    yield sse(
                        {
                            "type": "done",
                            "message": assistant_msg,
                            "stats": final_stats,
                            "stopped": stopped,
                        }
                    )
            finally:
                cancel_event.set()

        return StreamingResponse(
            event_stream(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache, no-transform",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    # ---------- Frontend Static Files ----------
    if STATIC_DIR.is_dir():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/")
    def index():
        return FileResponse(str(STATIC_DIR / "index.html"))

    return app


app = create_app()
