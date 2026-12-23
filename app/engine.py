from __future__ import annotations

import gc
import importlib.util
import json
import logging
import math
import os
import re
import shutil
import sys
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Generator, Optional

from .config import Settings
from .online_rl import OnlineRLConfig, OnlineRLManager

logger = logging.getLogger("sixeyes.engine")

_THINK_TAG_RE = re.compile(r"<think>[\s\S]*?(?:</think>|$)", re.IGNORECASE)


def strip_thinking_blocks(text: str) -> str:
    """Strip historical <think>...</think> blocks from prior assistant turns (Qwen3/3.5 multi-turn convention)."""
    if not text:
        return ""
    return _THINK_TAG_RE.sub("", text).strip()


@dataclass
class GenerationParams:
    max_tokens: int = 512
    temperature: float = 0.7
    top_p: float = 0.8
    top_k: int = 20
    repetition_penalty: float = 1.2
    enable_thinking: bool = True
    thinking_budget: int = 512
    state_stream: int = 0
    block_size: int = 1024
    kv_refill: int = 512
    seed: Optional[int] = None


@dataclass
class EngineStatus:
    state: str = "initializing"  # initializing | downloading | loading | warming_up | ready | error
    stage: str = "Starting up"
    detail: str = ""
    progress: float = 0.0  # 0.0 .. 100.0
    error: Optional[str] = None
    model_name: str = "SixEyes-9B5.1-sparse-distill"
    base_repo: str = "Qwen/Qwen3.5-9B"
    checkpoint_repo: str = "EthanShort/SixEyes-9B5.1-sparse-distill"
    mock: bool = False
    device: str = "unknown"
    vram_allocated_gb: Optional[float] = None
    vram_reserved_gb: Optional[float] = None
    vram_total_gb: Optional[float] = None
    loaded_layers: int = 0
    total_layers: int = 32
    max_state_stream: int = 0
    busy: bool = False
    weights_source: str = "original"
    online_steps: int = 0
    online_rl_mode: str = "option2"
    online_ntp_enabled: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _resolve_sixeyes_module_path(settings: Settings) -> Path:
    candidates: list[Path] = []
    if settings.sixeyes_module_path:
        candidates.append(Path(settings.sixeyes_module_path))
    webapp_root = Path(__file__).resolve().parent.parent
    candidates.append(webapp_root / "SixEyes_9B5.1_prod.py")
    candidates.append(webapp_root.parent / "SixEyes_9B5.1_prod.py")
    candidates.append(webapp_root / "SixEyes_9B5.1.py")
    candidates.append(webapp_root.parent / "SixEyes_9B5.1.py")
    for c in candidates:
        if c.is_file():
            return c
    raise FileNotFoundError(
        "Could not locate SixEyes_9B5.1_prod.py (or SixEyes_9B5.1.py). Checked: "
        + ", ".join(str(c) for c in candidates)
    )


def _import_sixeyes_module(path: Path):
    mod_name = "sixeyes_9b51_runtime"
    if mod_name in sys.modules:
        return sys.modules[mod_name]
    spec = importlib.util.spec_from_file_location(mod_name, str(path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Failed to load module spec from {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _find_manifest_dir(checkpoint_dir: Path, subdir: str = "") -> Path:
    if subdir:
        candidate = checkpoint_dir / subdir
        if (candidate / "manifest.json").is_file():
            return candidate
        raise FileNotFoundError(
            f"manifest.json not found in requested subdir {candidate}"
        )

    if (checkpoint_dir / "manifest.json").is_file():
        return checkpoint_dir

    matches = sorted(
        checkpoint_dir.rglob("manifest.json"),
        key=lambda p: (
            1 if "stage1" in str(p).lower() else 0,
            len(p.parts),
            str(p),
        ),
    )
    for m in matches:
        try:
            data = json.loads(m.read_text(encoding="utf-8"))
            if isinstance(data, dict) and "layers" in data:
                return m.parent
        except Exception:
            continue

    raise FileNotFoundError(
        f"Could not find a valid manifest.json inside {checkpoint_dir}"
    )


class BaseSixEyesEngine:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._status_lock = threading.Lock()
        self._gen_lock = threading.Lock()
        self._status = EngineStatus(
            base_repo=settings.base_repo,
            checkpoint_repo=settings.checkpoint_repo,
            mock=settings.mock_model,
            online_rl_mode=settings.default_online_rl_mode
            if settings.default_online_rl_mode in ("off", "option2", "option3")
            else "option2",
            online_ntp_enabled=bool(settings.default_online_ntp_enabled),
        )

    def _update_status(self, **kwargs: Any) -> None:
        with self._status_lock:
            for k, v in kwargs.items():
                setattr(self._status, k, v)

    def get_status(self) -> dict[str, Any]:
        self._refresh_vram()
        with self._status_lock:
            self._status.busy = self._gen_lock.locked()
            return self._status.to_dict()

    def _refresh_vram(self) -> None:
        pass

    def start_background_load(self) -> None:
        t = threading.Thread(target=self._safe_load, name="sixeyes-loader", daemon=True)
        t.start()

    def _safe_load(self) -> None:
        try:
            self.load()
        except Exception as exc:
            logger.exception("Failed to initialize SixEyes engine")
            self._update_status(
                state="error",
                stage="Load failed",
                detail=str(exc),
                error=str(exc),
            )

    def load(self) -> None:
        raise NotImplementedError

    def get_hyperparams(self) -> dict[str, Any]:
        raise NotImplementedError

    def set_hyperparams(self, updates: dict[str, Any]) -> dict[str, Any]:
        raise NotImplementedError

    def reset_hyperparams(self) -> dict[str, Any]:
        raise NotImplementedError

    def get_online_state(self) -> dict[str, Any]:
        raise NotImplementedError

    def set_online_config(self, updates: dict[str, Any]) -> dict[str, Any]:
        raise NotImplementedError

    def save_online_weights(self, *, tag: str = "auto", healthy: Optional[bool] = None) -> dict[str, Any]:
        raise NotImplementedError

    def list_online_snapshots(self) -> list[dict[str, Any]]:
        return []

    def rollback_online_weights(self, snap_name: Optional[str] = None, *, preserve_config: bool = True) -> dict[str, Any]:
        raise NotImplementedError

    def reset_online_weights(self) -> dict[str, Any]:
        raise NotImplementedError

    def score_text_nll(self, prompt_text: str, target_text: str) -> dict[str, float]:
        raise NotImplementedError

    def clear_pending_turn(self, conv_id: Optional[str] = None, *, deleted: bool = False) -> None:
        pass

    def generate_stream(
        self,
        messages: list[dict[str, str]],
        params: GenerationParams,
        cancel_event: threading.Event,
        conv_id: str = "default",
        *,
        skip_ntp: bool = False,
        consolidate_slots: bool = True,
        reward_fn: Optional[Callable[[dict[str, Any]], Optional[float]]] = None,
    ) -> Generator[dict[str, Any], None, None]:
        raise NotImplementedError


class MockSixEyesEngine(BaseSixEyesEngine):
    """Lightweight mock engine for local UI/API/auth testing without a GPU."""

    def __init__(self, settings: Settings) -> None:
        super().__init__(settings)
        self._hp_defaults: dict[str, Any] = {
            "pot_per_step": 64,
            "dexat_dev": None,
            "dexat_bias": None,
            "dexat_short_tau": None,
            "dep_base": 30.0,
            "depot_low": 8,
            "depot_high": 16,
            "gen_temperature": float(settings.default_temperature),
        }
        self._hp_trained: dict[str, float] = {
            "dexat_dev": 0.1,
            "dexat_bias": 0.5,
            "dexat_short_tau": 2.0,
        }
        self._hp: dict[str, Any] = dict(self._hp_defaults)
        self._online_cfg = OnlineRLConfig(
            rl_mode=settings.default_online_rl_mode if settings.default_online_rl_mode in ("off", "option2", "option3") else "option2",
            online_ntp_enabled=bool(settings.default_online_ntp_enabled),
            online_lr=float(settings.default_online_lr),
            auto_save_every=int(settings.default_online_auto_save_every),
        )
        self._online_steps: int = 0
        self._online_unsaved: int = 0
        self._online_source: str = "original"
        self._online_saved_at: Optional[float] = None
        self._online_surprise_ema: float = float(self._online_cfg.surprise_target)
        self._online_w_da: float = float(self._online_cfg.da_ratio_override) if self._online_cfg.da_ratio_override is not None else 0.5
        self._online_w_5ht: float = float(1.0 - self._online_w_da)
        self._mock_pending_convs: dict[str, bool] = {}
        self._online_last: dict[str, Any] = {
            "r_da": 0.0,
            "r_5ht": 0.0,
            "r_int": 0.0,
            "r_ext": None,
            "ntp_gate": 1.0,
            "ntp_loss": 0.0,
            "rl_loss": 0.0,
            "critic_loss": 0.0,
            "t1_eval_ran": False,
            "t1_rl_loss": 0.0,
            "t1_ntp_loss": 0.0,
            "open_mean": float(self._online_cfg.open_target),
            "habituation": 1.0,
            "da_lr_scale": 1.0,
            "protected_slots_mean": 0.0,
            "user_surprisal": 0.0,
            "update_elapsed_sec": 0.0,
        }
        self._mock_online_file = settings.online_weights_dir / "online_meta.json"
        if self._mock_online_file.is_file():
            try:
                saved = json.loads(self._mock_online_file.read_text(encoding="utf-8"))
                self._online_steps = int(saved.get("online_steps", 0))
                self._online_source = "online"
                self._online_saved_at = saved.get("saved_at")
                if isinstance(saved.get("config"), dict):
                    self._online_cfg = self._online_cfg.validated_update(saved["config"])
                    if self._online_cfg.da_ratio_override is not None:
                        self._online_w_da = float(self._online_cfg.da_ratio_override)
                        self._online_w_5ht = float(1.0 - self._online_w_da)
            except Exception:
                pass
        self._sync_mock_status_online()

    def _sync_mock_status_online(self) -> None:
        self._update_status(
            weights_source=self._online_source,
            online_steps=self._online_steps,
            online_rl_mode=self._online_cfg.rl_mode,
            online_ntp_enabled=self._online_cfg.online_ntp_enabled,
        )

    def get_online_state(self) -> dict[str, Any]:
        with self._status_lock:
            return {
                "config": {
                    **self._online_cfg.to_dict(),
                    "option3_enabled": self._online_cfg.rl_mode == "option3",
                },
                "telemetry": {
                    "weights_source": self._online_source,
                    "online_dir": str(self.settings.online_weights_dir),
                    "online_steps": self._online_steps,
                    "unsaved_steps": self._online_unsaved,
                    "last_saved_at": self._online_saved_at,
                    "optimizer": "AdamW8bit (mock)",
                    "surprise_ema": round(self._online_surprise_ema, 6),
                    "w_da": round(self._online_w_da, 4),
                    "w_5ht": round(self._online_w_5ht, 4),
                    "da_ratio_mode": "manual" if self._online_cfg.da_ratio_override is not None else "auto",
                    **self._online_last,
                },
            }

    def clear_pending_turn(self, conv_id: Optional[str] = None, *, deleted: bool = False) -> None:
        with self._status_lock:
            if conv_id is None:
                self._mock_pending_convs.clear()
            else:
                self._mock_pending_convs.pop(str(conv_id), None)

    def set_online_config(self, updates: dict[str, Any]) -> dict[str, Any]:
        if not self._gen_lock.acquire(timeout=1.5):
            raise RuntimeError("Model is busy generating — please wait for the current reply to finish.")
        try:
            with self._status_lock:
                self._online_cfg = self._online_cfg.validated_update(updates)
                if self._online_cfg.da_ratio_override is not None:
                    self._online_w_da = float(self._online_cfg.da_ratio_override)
                    self._online_w_5ht = float(1.0 - self._online_w_da)
                else:
                    stress = max(-0.7, min(0.7, (self._online_surprise_ema - self._online_cfg.surprise_target) * 0.4))
                    self._online_w_5ht = round(0.5 * (1.0 + stress), 4)
                    self._online_w_da = round(1.0 - self._online_w_5ht, 4)
            self._sync_mock_status_online()
            return self.get_online_state()
        finally:
            self._gen_lock.release()

    def _save_mock_snapshot_unlocked(self, *, tag: str = "auto", healthy: Optional[bool] = None) -> dict[str, Any]:
        self.settings.online_weights_dir.mkdir(parents=True, exist_ok=True)
        now = time.time()
        is_healthy = bool(healthy) if healthy is not None else (str(tag) in ("watchdog_healthy", "watchdog_baseline", "manual"))
        snap_name = f"snap_{int(self._online_steps):06d}_{int(now * 1000)}"
        snap_dir = self.settings.online_weights_dir / snap_name
        snap_dir.mkdir(parents=True, exist_ok=True)
        snap_meta = {
            "snapshot_dir": snap_name,
            "online_steps": self._online_steps,
            "config": self._online_cfg.to_dict(),
            "saved_at": now,
            "rl_mode": self._online_cfg.rl_mode,
            "healthy": is_healthy,
            "tag": str(tag or "auto"),
        }
        (snap_dir / "snap_meta.json").write_text(json.dumps(snap_meta, indent=2), encoding="utf-8")
        payload = {
            "format": "sixeyes-online-v1-mock",
            "snapshot_dir": snap_name,
            "online_steps": self._online_steps,
            "config": self._online_cfg.to_dict(),
            "saved_at": now,
            "healthy": is_healthy,
            "tag": str(tag or "auto"),
        }
        tmp = Path(str(self._mock_online_file) + ".tmp")
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        os.replace(tmp, self._mock_online_file)
        keep_n = max(1, int(self._online_cfg.keep_rollback_snapshots))
        valid_snaps = self.list_online_snapshots()
        keep_names = {snap_name}
        for s in valid_snaps:
            if len(keep_names) >= keep_n:
                break
            keep_names.add(s["snapshot_dir"])
        for s in valid_snaps:
            if s["healthy"]:
                keep_names.add(s["snapshot_dir"])
                break
        for child in list(self.settings.online_weights_dir.iterdir()):
            if child.is_dir() and child.name.startswith("snap_") and child.name not in keep_names:
                shutil.rmtree(child, ignore_errors=True)
        with self._status_lock:
            self._online_unsaved = 0
            self._online_saved_at = now
            self._online_source = "online"
        self._sync_mock_status_online()
        return self.get_online_state()

    def save_online_weights(self, *, tag: str = "auto", healthy: Optional[bool] = None) -> dict[str, Any]:
        with self._status_lock:
            is_ready = self._status.state == "ready"
        if not is_ready:
            raise RuntimeError("Model is not loaded yet.")
        if not self._gen_lock.acquire(timeout=1.5):
            raise RuntimeError("Model is busy generating — wait for the current reply to finish before saving.")
        try:
            return self._save_mock_snapshot_unlocked(tag=tag, healthy=healthy)
        finally:
            self._gen_lock.release()

    def list_online_snapshots(self) -> list[dict[str, Any]]:
        if not self.settings.online_weights_dir.is_dir():
            return []
        active_snap = None
        if self._mock_online_file.is_file():
            try:
                active_snap = json.loads(self._mock_online_file.read_text(encoding="utf-8")).get("snapshot_dir")
            except Exception:
                active_snap = None
        out: list[dict[str, Any]] = []
        for child in self.settings.online_weights_dir.iterdir():
            if not (child.is_dir() and child.name.startswith("snap_")):
                continue
            sm = child / "snap_meta.json"
            if not sm.is_file():
                continue
            try:
                info = json.loads(sm.read_text(encoding="utf-8"))
            except Exception:
                continue
            out.append(
                {
                    "snapshot_dir": child.name,
                    "online_steps": int(info.get("online_steps", 0)),
                    "saved_at": float(info.get("saved_at", child.stat().st_mtime)),
                    "rl_mode": str(info.get("rl_mode", self._online_cfg.rl_mode)),
                    "healthy": bool(info.get("healthy", True)),
                    "tag": str(info.get("tag", "auto")),
                    "active": child.name == active_snap,
                }
            )
        out.sort(key=lambda x: (x["saved_at"], x["snapshot_dir"]), reverse=True)
        return out

    def rollback_online_weights(self, snap_name: Optional[str] = None, *, preserve_config: bool = True) -> dict[str, Any]:
        with self._status_lock:
            is_ready = self._status.state == "ready"
        if not is_ready:
            raise RuntimeError("Model is not loaded yet.")
        if not self._gen_lock.acquire(timeout=1.5):
            raise RuntimeError("Model is busy generating — wait for the current reply to finish before rolling back.")
        try:
            snaps = self.list_online_snapshots()
            if not snaps:
                raise RuntimeError("No saved mock snapshots available to roll back to.")
            active_snap = next((s for s in snaps if s["active"]), None)
            target = None
            if snap_name:
                for s in snaps:
                    if s["snapshot_dir"] == snap_name:
                        target = s
                        break
                if target is None:
                    raise ValueError(f"Snapshot not found: {snap_name}")
            else:
                if active_snap is not None and active_snap["healthy"] and self._online_unsaved > 0:
                    target = active_snap
                else:
                    cur_step = active_snap["online_steps"] if active_snap is not None else self._online_steps
                    older_h = [s for s in snaps if (not s["active"]) and s["healthy"] and int(s["online_steps"]) <= int(cur_step)]
                    any_h = [s for s in snaps if s["healthy"] and not s["active"]]
                    act_h = [s for s in snaps if s["healthy"]]
                    target = (older_h or any_h or act_h or snaps)[0]

            if active_snap is not None and active_snap["snapshot_dir"] != target["snapshot_dir"]:
                bad_sm = self.settings.online_weights_dir / active_snap["snapshot_dir"] / "snap_meta.json"
                if bad_sm.is_file():
                    try:
                        binfo = json.loads(bad_sm.read_text(encoding="utf-8"))
                        binfo["healthy"] = False
                        bad_sm.write_text(json.dumps(binfo, indent=2), encoding="utf-8")
                    except Exception:
                        pass

            sm = json.loads((self.settings.online_weights_dir / target["snapshot_dir"] / "snap_meta.json").read_text(encoding="utf-8"))
            with self._status_lock:
                self._online_steps = int(sm.get("online_steps", 0))
                self._online_unsaved = 0
                self._online_saved_at = sm.get("saved_at")
                self._online_source = "online"
                if (not preserve_config) and isinstance(sm.get("config"), dict):
                    self._online_cfg = self._online_cfg.validated_update(sm["config"])
                if self._online_cfg.da_ratio_override is not None:
                    self._online_w_da = float(self._online_cfg.da_ratio_override)
                    self._online_w_5ht = float(1.0 - self._online_w_da)
                self._mock_pending_convs.clear()
            tmp = Path(str(self._mock_online_file) + ".tmp")
            tmp.write_text(json.dumps({**sm, "format": "sixeyes-online-v1-mock"}, indent=2), encoding="utf-8")
            os.replace(tmp, self._mock_online_file)
            self._sync_mock_status_online()
            return {
                "snapshot_dir": target["snapshot_dir"],
                "online_steps": self._online_steps,
                "online": self.get_online_state(),
            }
        finally:
            self._gen_lock.release()

    def _score_text_nll_unlocked(self, prompt_text: str, target_text: str) -> dict[str, float]:
        # Deterministic lexical-overlap heuristic in mock mode so frontier & held-out prediction tests behave meaningfully
        p_words = set(re.findall(r"[a-z0-9]{3,}", (prompt_text or "").lower()))
        t_words = re.findall(r"[a-z0-9]{3,}", (target_text or "").lower())
        if not t_words:
            return {"nll": 2.0, "tokens": 0, "open_mean": float(self._online_cfg.open_target)}
        overlap = sum(1 for w in t_words if w in p_words) / max(len(t_words), 1)
        nll = max(0.4, 2.4 - 1.1 * overlap)
        open_mean = max(16.0, float(self._online_cfg.open_target) - 8.0 * (1.0 - overlap))
        return {"nll": round(nll, 4), "tokens": len(t_words), "open_mean": round(open_mean, 2)}

    def score_text_nll(self, prompt_text: str, target_text: str) -> dict[str, float]:
        with self._status_lock:
            if self._status.state != "ready":
                raise RuntimeError("Model is not loaded yet.")
        if not self._gen_lock.acquire(timeout=2.0):
            raise RuntimeError("Model is busy generating.")
        try:
            return self._score_text_nll_unlocked(prompt_text, target_text)
        finally:
            self._gen_lock.release()

    def reset_online_weights(self) -> dict[str, Any]:
        with self._status_lock:
            is_ready = self._status.state == "ready"
        if not is_ready:
            raise RuntimeError("Model is not loaded yet.")
        if not self._gen_lock.acquire(timeout=1.5):
            raise RuntimeError("Model is busy generating — wait for the current reply to finish before resetting.")
        try:
            if self.settings.online_weights_dir.exists():
                shutil.rmtree(self.settings.online_weights_dir)
            with self._status_lock:
                self._online_steps = 0
                self._online_unsaved = 0
                self._online_source = "original"
                self._online_saved_at = None
                self._online_surprise_ema = float(self._online_cfg.surprise_target)
                self._online_w_da = float(self._online_cfg.da_ratio_override) if self._online_cfg.da_ratio_override is not None else 0.5
                self._online_w_5ht = float(1.0 - self._online_w_da)
                self._mock_pending_convs.clear()
                self._online_last = {
                    "r_da": 0.0,
                    "r_5ht": 0.0,
                    "r_int": 0.0,
                    "r_ext": None,
                    "ntp_gate": 1.0,
                    "ntp_loss": 0.0,
                    "rl_loss": 0.0,
                    "critic_loss": 0.0,
                    "t1_eval_ran": False,
                    "t1_rl_loss": 0.0,
                    "t1_ntp_loss": 0.0,
                    "open_mean": float(self._online_cfg.open_target),
                    "habituation": 1.0,
                    "da_lr_scale": 1.0,
                    "protected_slots_mean": 0.0,
                    "user_surprisal": 0.0,
                    "update_elapsed_sec": 0.0,
                }
            self._sync_mock_status_online()
            return self.get_online_state()
        finally:
            self._gen_lock.release()

    def get_hyperparams(self) -> dict[str, Any]:
        with self._status_lock:
            return {
                **self._hp,
                "trained_defaults": dict(self._hp_trained),
                "defaults": dict(self._hp_defaults),
            }

    def set_hyperparams(self, updates: dict[str, Any]) -> dict[str, Any]:
        with self._status_lock:
            cand = dict(self._hp)
            if "pot_per_step" in updates and updates["pot_per_step"] is not None:
                v = int(updates["pot_per_step"])
                if not 1 <= v <= 512:
                    raise ValueError(f"pot_per_step must be in [1, 512], got {v}")
                cand["pot_per_step"] = v
            for key in ("dexat_dev", "dexat_bias"):
                if key in updates:
                    cand[key] = None if updates[key] is None else float(updates[key])
            if "dexat_short_tau" in updates:
                if updates["dexat_short_tau"] is None:
                    cand["dexat_short_tau"] = None
                else:
                    v = float(updates["dexat_short_tau"])
                    if v <= 0.0:
                        raise ValueError("dexat_short_tau must be > 0")
                    cand["dexat_short_tau"] = v
            if "dep_base" in updates and updates["dep_base"] is not None:
                v = float(updates["dep_base"])
                if v < 1.0:
                    raise ValueError("dep_base must be >= 1.0")
                cand["dep_base"] = v
            low = cand["depot_low"] if ("depot_low" not in updates or updates["depot_low"] is None) else int(updates["depot_low"])
            high = cand["depot_high"] if ("depot_high" not in updates or updates["depot_high"] is None) else int(updates["depot_high"])
            if "depot_low" in updates or "depot_high" in updates:
                if low < 1 or high < low or high > 4096:
                    raise ValueError(f"depot_low/depot_high must satisfy 1 <= low <= high <= 4096, got ({low}, {high})")
                cand["depot_low"] = low
                cand["depot_high"] = high
            if "gen_temperature" in updates and updates["gen_temperature"] is not None:
                v = float(updates["gen_temperature"])
                if not 0.0 <= v <= 5.0:
                    raise ValueError("gen_temperature must be in [0.0, 5.0]")
                cand["gen_temperature"] = v
            self._hp = cand
            return {
                **self._hp,
                "trained_defaults": dict(self._hp_trained),
                "defaults": dict(self._hp_defaults),
            }

    def reset_hyperparams(self) -> dict[str, Any]:
        with self._status_lock:
            self._hp = dict(self._hp_defaults)
            return {
                **self._hp,
                "trained_defaults": dict(self._hp_trained),
                "defaults": dict(self._hp_defaults),
            }

    def load(self) -> None:
        self._update_status(
            state="loading",
            stage="Initializing mock engine",
            detail="MOCK_MODEL=1 enabled — skipping GPU weights",
            progress=50.0,
            device="cpu (mock)",
            loaded_layers=32,
            total_layers=32,
        )
        time.sleep(0.15)
        self._update_status(
            state="ready",
            stage="Ready (Mock Mode)",
            detail="Simulated SixEyes-9B5.1_prod responses for local testing",
            progress=100.0,
            error=None,
        )

    def generate_stream(
        self,
        messages: list[dict[str, str]],
        params: GenerationParams,
        cancel_event: threading.Event,
        conv_id: str = "default",
        *,
        skip_ntp: bool = False,
        consolidate_slots: bool = True,
        reward_fn: Optional[Callable[[dict[str, Any]], Optional[float]]] = None,
    ) -> Generator[dict[str, Any], None, None]:
        with self._status_lock:
            if self._status.state != "ready":
                raise RuntimeError(f"Model is not ready yet (current state: {self._status.state}).")
        if not self._gen_lock.acquire(blocking=False):
            raise RuntimeError("Model is currently generating another response.")
        try:
            last_user = ""
            for m in reversed(messages):
                if m.get("role") == "user":
                    last_user = m.get("content", "")
                    break

            hp = self.get_hyperparams()
            dex_dev = hp["dexat_dev"] if hp["dexat_dev"] is not None else f"trained ({hp['trained_defaults']['dexat_dev']})"
            dex_bias = hp["dexat_bias"] if hp["dexat_bias"] is not None else f"trained ({hp['trained_defaults']['dexat_bias']})"
            dex_tau = hp["dexat_short_tau"] if hp["dexat_short_tau"] is not None else f"trained ({hp['trained_defaults']['dexat_short_tau']})"

            t0 = time.time()
            think_emitted = 0
            think_elapsed = 0.0
            budget_hit = False
            think_text_acc = ""
            with self._status_lock:
                cfg_snap = self._online_cfg
                online_src_snap = self._online_source
            if params.enable_thinking:
                think_t0 = time.time()
                think_text = (
                    f"Analyzing the task ({len(messages)} turns in context): "
                    f"formulating a direct, verifiable response using SixEyes 1-stream split weights "
                    f"({cfg_snap.rl_mode}, NTP={'on' if cfg_snap.online_ntp_enabled else 'off'})."
                )
                think_words = think_text.split(" ")
                budget = max(16, int(params.thinking_budget))
                for idx, tok in enumerate(think_words):
                    if cancel_event.is_set() or think_emitted >= budget:
                        budget_hit = think_emitted >= budget
                        break
                    piece = tok if idx == 0 else " " + tok
                    think_emitted += 1
                    think_text_acc += piece
                    yield {"type": "think_delta", "text": piece}
                    time.sleep(0.004)
                think_elapsed = round(max(time.time() - think_t0, 0.01), 2)
                yield {
                    "type": "think_done",
                    "thinking_tokens": think_emitted,
                    "thinking_elapsed_sec": think_elapsed,
                    "budget_hit": budget_hit,
                }

            sys_joined = " ".join(m.get("content", "") for m in messages if m.get("role") == "system")
            if "[SIXEYES_RESEARCH_STEP1]" in sys_joined or "[SIXEYES_RESEARCH_STEP1]" in last_user:
                q_line = ""
                for ln in last_user.splitlines():
                    if ln.strip().upper().startswith("QUESTION:"):
                        q_line = ln.split(":", 1)[1].strip()
                        break
                q_clean = q_line or last_user.strip()[:120]
                _skip = {"what", "when", "where", "which", "does", "that", "this", "with", "from", "into", "compared", "without", "role", "play"}
                kw_terms = [w for w in re.findall(r"[A-Za-z0-9]+", q_clean) if len(w) >= 4 and w.lower() not in _skip]
                query_terms = " ".join(kw_terms[:5]) or " ".join(re.findall(r"[A-Za-z0-9-]+", q_clean)[:5])
                has_non_py = any(t in last_user for t in ("ARXIV(", "LOCAL(", "WIKI(", "SEARCH("))
                if "PYTHON(" in last_user and (
                    (not has_non_py)
                    or "numeric" in q_clean.lower()
                    or "bound" in q_clean.lower()
                    or "code" in q_clean.lower()
                    or "algorithm" in q_clean.lower()
                ):
                    reply = (
                        f"PREDICTION: Bounded plasticity with exponential consolidation decay preserves stability while keeping variance below 0.25.\n"
                        f"ACTION: PYTHON(import math; vals = [math.exp(-0.2*k) for k in range(10)]; "
                        f"assert vals[0] == 1.0 and vals[-1] < 0.2; print(f'decay_sum={{sum(vals):.4f}}'))"
                    )
                elif "ARXIV(" in last_user:
                    reply = (
                        f"PREDICTION: Selective gating and consolidation mechanisms improve continual adaptation by protecting high-utility representations from interference.\n"
                        f"ACTION: ARXIV({query_terms})"
                    )
                elif "LOCAL(" in last_user:
                    reply = (
                        f"PREDICTION: Local documentation specifies exact gating and continual-learning invariants for this mechanism.\n"
                        f"ACTION: LOCAL({query_terms})"
                    )
                elif "WIKI(" in last_user:
                    reply = (
                        f"PREDICTION: Core domain literature defines concrete stability-plasticity bounds for this mechanism.\n"
                        f"ACTION: WIKI({query_terms})"
                    )
                else:
                    reply = (
                        f"PREDICTION: Core domain literature defines concrete stability-plasticity bounds for this mechanism.\n"
                        f"ACTION: SEARCH({query_terms})"
                    )
            elif "[SIXEYES_RESEARCH_STEP2]" in sys_joined or "[SIXEYES_RESEARCH_STEP2]" in last_user:
                ev_words = re.findall(r"[A-Za-z][A-Za-z0-9_-]{3,}", last_user)
                key_terms = []
                for w in ev_words:
                    wl = w.lower()
                    if wl not in ("evidence", "source", "result", "question", "prediction", "direct", "verdict", "next") and wl not in key_terms:
                        key_terms.append(w)
                    if len(key_terms) >= 8:
                        break
                summary_terms = ", ".join(key_terms[:6]) if key_terms else "gated consolidation"
                reply = (
                    f"VERDICT: REFINED\n"
                    f"DIRECT_RESULT: Retrieved evidence establishes that {summary_terms} govern the trade-off between rapid adaptation and catastrophic forgetting under constrained capacity.\n"
                    f"NEXT_QUESTION: How do quantitative stability bounds on {key_terms[0] if key_terms else 'synaptic gating'} scale as protected capacity approaches 60%?"
                )
            else:
                reply = (
                    f"**[Mock SixEyes-9B5.1_prod]** Received your message ({len(messages)} turns in context):\n\n"
                    f"> {last_user[:200]}\n\n"
                    f"**Active Runtime Hyperparams:** `gen_temperature={params.temperature}`, "
                    f"`pot_per_step={hp['pot_per_step']}`, `dep_base={hp['dep_base']}`, "
                    f"`depot=[{hp['depot_low']}, {hp['depot_high']}]`, "
                    f"`dexat_dev={dex_dev}`, `dexat_bias={dex_bias}`, `dexat_short_tau={dex_tau}`\n\n"
                    f"**Online Learning:** `rl_mode={cfg_snap.rl_mode}`, "
                    f"`online_ntp={cfg_snap.online_ntp_enabled}`, `weights={online_src_snap}`\n\n"
                    "```python\n"
                    "def sixeyes_prod_ready():\n"
                    "    return '1-stream split bf16/fp32, Option 2/3 RL, NTP, and thinking stage are live!'\n"
                    "```\n"
                )
            tokens = reply.split(" ")
            emitted = 0
            emitted_answer = ""
            for idx, tok in enumerate(tokens):
                if cancel_event.is_set() or emitted >= params.max_tokens:
                    break
                piece = tok if idx == 0 else " " + tok
                emitted += 1
                emitted_answer += piece
                yield {"type": "delta", "text": piece}
                time.sleep(0.004)

            r_ext_val: Optional[float] = None
            if reward_fn is not None and not cancel_event.is_set():
                try:
                    raw_r = reward_fn(
                        {
                            "answer": emitted_answer,
                            "thinking": think_text_acc,
                            "score_fn": self._score_text_nll_unlocked,
                        }
                    )
                    if raw_r is not None:
                        fv = float(raw_r)
                        if math.isfinite(fv):
                            r_ext_val = max(-1.0, min(1.0, fv))
                except Exception as exc:
                    logger.warning("Mock reward_fn failed (non-fatal): %s", exc)

            online_state = None
            with self._status_lock:
                can_learn = self._online_cfg.rl_mode != "off" or (
                    (not skip_ntp) and self._online_cfg.online_ntp_enabled and self._online_cfg.ntp_loss_weight > 0.0
                )
            if not cancel_event.is_set() and can_learn:
                with self._status_lock:
                    self._online_steps += 1
                    self._online_unsaved += 1
                    self._online_source = "online"
                    surp = min(5.0, max(0.6, 1.4 + 0.02 * len(last_user.split())))
                    d_ema = float(self._online_cfg.homeostat_ema_decay)
                    self._online_surprise_ema = d_ema * self._online_surprise_ema + (1.0 - d_ema) * surp
                    if self._online_cfg.da_ratio_override is not None:
                        self._online_w_da = round(float(self._online_cfg.da_ratio_override), 4)
                        self._online_w_5ht = round(1.0 - self._online_w_da, 4)
                    else:
                        stress = max(-0.7, min(0.7, (self._online_surprise_ema - self._online_cfg.surprise_target) * 0.4))
                        self._online_w_5ht = round(0.5 * (1.0 + stress), 4)
                        self._online_w_da = round(1.0 - self._online_w_5ht, 4)
                    r_da = 0.42
                    r_5ht = 0.78
                    r_int = round(self._online_w_da * r_da + self._online_w_5ht * r_5ht, 4)
                    ntp_gate = r_int if self._online_cfg.ntp_signal_gated else 1.0
                    conv_key = str(conv_id or "default")
                    ct_w = float(self._online_cfg.cross_turn_weight)
                    prev_allow_ntp = self._mock_pending_convs.get(conv_key)
                    t1_ran = (prev_allow_ntp is not None) and ct_w > 0.0
                    self._mock_pending_convs[conv_key] = bool(not skip_ntp)
                    do_ntp_now = (not skip_ntp) and self._online_cfg.online_ntp_enabled
                    ntp_val = round(1.35 * self._online_cfg.ntp_loss_weight * ntp_gate if do_ntp_now else 0.0, 4)
                    t1_ntp_val = round(1.35 * self._online_cfg.ntp_loss_weight * ntp_gate * ct_w if (t1_ran and prev_allow_ntp and self._online_cfg.online_ntp_enabled) else 0.0, 4)
                    rl_val = round(-0.012 * (1.0 + (r_ext_val or 0.0)) if self._online_cfg.rl_mode != "off" else 0.0, 4)
                    self._online_last = {
                        "r_da": round(r_da, 4),
                        "r_5ht": round(r_5ht, 4),
                        "r_int": r_int,
                        "r_ext": None if r_ext_val is None else round(r_ext_val, 4),
                        "ntp_gate": round(ntp_gate, 4),
                        "ntp_loss": ntp_val,
                        "rl_loss": rl_val,
                        "critic_loss": round(0.045 if self._online_cfg.rl_mode != "off" else 0.0, 4),
                        "t1_eval_ran": t1_ran,
                        "t1_rl_loss": round(rl_val * ct_w if t1_ran else 0.0, 4),
                        "t1_ntp_loss": t1_ntp_val,
                        "open_mean": round(float(self._online_cfg.open_target) - 1.2, 2),
                        "habituation": 0.96,
                        "da_lr_scale": 1.15 if self._online_cfg.rl_mode == "option3" else 1.0,
                        "protected_slots_mean": float(min(self._online_cfg.max_protected_slots, 48 + self._online_steps * 6)) if (self._online_cfg.rl_mode == "option3" and consolidate_slots) else 0.0,
                        "user_surprisal": round(surp, 4),
                        "update_elapsed_sec": 0.02,
                    }
                self._sync_mock_status_online()
                with self._status_lock:
                    should_save = self._online_cfg.auto_save_every > 0 and self._online_unsaved >= self._online_cfg.auto_save_every
                if should_save:
                    self._save_mock_snapshot_unlocked(tag="auto", healthy=False)
                online_state = self.get_online_state()
                yield {"type": "online_update", "online": online_state}
            else:
                self.clear_pending_turn(conv_id)

            elapsed = max(time.time() - t0, 1e-6)
            total_gen = emitted + think_emitted
            yield {
                "type": "done",
                "stopped": cancel_event.is_set(),
                "stats": {
                    "prompt_tokens": sum(len(m.get("content", "").split()) for m in messages),
                    "tokens_generated": total_gen,
                    "thinking_tokens": think_emitted,
                    "thinking_elapsed_sec": think_elapsed,
                    "elapsed_sec": round(elapsed, 2),
                    "tokens_per_sec": round(total_gen / elapsed, 2),
                    "state_stream": 0,
                    "r_ext": r_ext_val,
                    "mock": True,
                },
            }
        finally:
            self._gen_lock.release()


class SixEyesEngine(BaseSixEyesEngine):
    """SixEyes-only inference engine using the exact SixEyes_9B5.1.py setup."""

    def __init__(self, settings: Settings) -> None:
        super().__init__(settings)
        self.se = None
        self.torch = None
        self.tokenizer = None
        self.outer = None
        self.text_model = None
        self.lm_head = None
        self.slots: dict[int, Any] = {}
        self.dev = None
        self.stop_ids: set[int] = set()
        self.think_start_id: Optional[int] = None
        self.think_end_id: Optional[int] = None
        self.think_close_ids: list[int] = []
        self.n_gate_seq: int = 1
        self._pending_hp: dict[str, Any] = {}
        self._pending_online_cfg: dict[str, Any] = {}
        self._manifest_dir: Optional[Path] = None
        self._manifest_layers: dict[str, Any] = {}
        self.online_rl: Optional[OnlineRLManager] = None

    def _sync_online_status(self) -> None:
        if self.online_rl is None:
            return
        self._update_status(
            weights_source=self.online_rl.weights_source,
            online_steps=self.online_rl.online_steps,
            online_rl_mode=self.online_rl.cfg.rl_mode,
            online_ntp_enabled=self.online_rl.cfg.online_ntp_enabled,
        )

    def get_online_state(self) -> dict[str, Any]:
        if self.online_rl is not None:
            return self.online_rl.get_state()
        cfg = OnlineRLConfig(
            rl_mode=self.settings.default_online_rl_mode if self.settings.default_online_rl_mode in ("off", "option2", "option3") else "option2",
            online_ntp_enabled=bool(self.settings.default_online_ntp_enabled),
            online_lr=float(self.settings.default_online_lr),
            auto_save_every=int(self.settings.default_online_auto_save_every),
        )
        with self._status_lock:
            pending_copy = dict(self._pending_online_cfg)
        if pending_copy:
            cfg = cfg.validated_update(pending_copy)
        return {
            "config": {**cfg.to_dict(), "option3_enabled": cfg.rl_mode == "option3"},
            "telemetry": {
                "weights_source": "original",
                "online_dir": str(self.settings.online_weights_dir),
                "online_steps": 0,
                "unsaved_steps": 0,
                "last_saved_at": None,
                "optimizer": "initializing",
                "surprise_ema": float(cfg.surprise_target),
                "w_da": float(cfg.da_ratio_override) if cfg.da_ratio_override is not None else 0.5,
                "w_5ht": float(1.0 - cfg.da_ratio_override) if cfg.da_ratio_override is not None else 0.5,
                "da_ratio_mode": "manual" if cfg.da_ratio_override is not None else "auto",
                "r_da": 0.0,
                "r_5ht": 0.0,
                "r_int": 0.0,
                "r_ext": None,
                "ntp_gate": 1.0,
                "ntp_loss": 0.0,
                "rl_loss": 0.0,
                "critic_loss": 0.0,
                "t1_eval_ran": False,
                "t1_rl_loss": 0.0,
                "t1_ntp_loss": 0.0,
                "open_mean": float(cfg.open_target),
                "habituation": 1.0,
                "da_lr_scale": 1.0,
                "protected_slots_mean": 0.0,
                "user_surprisal": 0.0,
                "update_elapsed_sec": 0.0,
            },
        }

    def clear_pending_turn(self, conv_id: Optional[str] = None, *, deleted: bool = False) -> None:
        if self.online_rl is not None:
            self.online_rl.clear_pending_turn(conv_id, deleted=deleted)

    def set_online_config(self, updates: dict[str, Any]) -> dict[str, Any]:
        if self.online_rl is None:
            with self._status_lock:
                base_cfg = OnlineRLConfig(
                    rl_mode=self.settings.default_online_rl_mode
                    if self.settings.default_online_rl_mode in ("off", "option2", "option3")
                    else "option2",
                    online_ntp_enabled=bool(self.settings.default_online_ntp_enabled),
                    online_lr=float(self.settings.default_online_lr),
                    auto_save_every=int(self.settings.default_online_auto_save_every),
                )
                if self._pending_online_cfg:
                    base_cfg = base_cfg.validated_update(self._pending_online_cfg)
                merged = base_cfg.validated_update(updates)
                # Store ONLY explicitly patched keys so applying after try_load_online_weights preserves saved snapshot fields
                self._pending_online_cfg.update(updates)
                self._status.online_rl_mode = merged.rl_mode
                self._status.online_ntp_enabled = merged.online_ntp_enabled
            return self.get_online_state()
        if not self._gen_lock.acquire(timeout=1.5):
            raise RuntimeError("Model is busy generating — please wait for the current reply to finish.")
        try:
            out = self.online_rl.update_config(updates)
            self._sync_online_status()
            return out
        finally:
            self._gen_lock.release()

    def save_online_weights(self, *, tag: str = "auto", healthy: Optional[bool] = None) -> dict[str, Any]:
        with self._status_lock:
            is_ready = self._status.state == "ready"
        if not is_ready or self.online_rl is None:
            raise RuntimeError("Model is not loaded yet.")
        if not self._gen_lock.acquire(timeout=1.5):
            raise RuntimeError("Model is busy generating — wait for the current reply to finish before saving.")
        try:
            out = self.online_rl.save_online_weights(tag=tag, healthy=healthy)
            self._sync_online_status()
            return out
        finally:
            self._gen_lock.release()

    def list_online_snapshots(self) -> list[dict[str, Any]]:
        if self.online_rl is None:
            return []
        return self.online_rl.list_snapshots()

    def rollback_online_weights(self, snap_name: Optional[str] = None, *, preserve_config: bool = True) -> dict[str, Any]:
        with self._status_lock:
            is_ready = self._status.state == "ready"
        if not is_ready or self.online_rl is None:
            raise RuntimeError("Model is not loaded yet.")
        if not self._gen_lock.acquire(timeout=1.5):
            raise RuntimeError("Model is busy generating — wait for the current reply to finish before rolling back.")
        try:
            out = self.online_rl.rollback_to_snapshot(snap_name=snap_name, preserve_config=preserve_config)
            if self.se is not None and hasattr(self.se, "get_runtime_hyperparams") and hasattr(self.se, "set_runtime_hyperparams"):
                cur_hp = self.se.get_runtime_hyperparams(self.slots)
                self.se.set_runtime_hyperparams(
                    self.slots,
                    depot_low=cur_hp.get("depot_low"),
                    depot_high=cur_hp.get("depot_high"),
                )
            self._sync_online_status()
            self._refresh_vram()
            return out
        finally:
            self._gen_lock.release()

    def _score_text_nll_unlocked(self, prompt_text: str, target_text: str) -> dict[str, float]:
        """Read-only no-grad NLL & open-gate telemetry over `target_text` conditioned on `prompt_text`."""
        torch = self.torch
        if torch is None or self.tokenizer is None or self.text_model is None or self.lm_head is None:
            raise RuntimeError("Model is not loaded yet.")
        p_ids = self.tokenizer(prompt_text or "", add_special_tokens=False)["input_ids"]
        t_ids = self.tokenizer(target_text or "", add_special_tokens=False)["input_ids"]
        if not t_ids:
            return {"nll": 0.0, "tokens": 0, "open_mean": float(self.online_rl.cfg.open_target if self.online_rl else 72.0)}
        t_ids = t_ids[:512]
        if not p_ids:
            bos = self.tokenizer.bos_token_id
            if isinstance(bos, int) and bos >= 0:
                p_ids = [bos]
            elif len(t_ids) >= 2:
                p_ids = t_ids[:1]
                t_ids = t_ids[1:]
            else:
                return {"nll": 0.0, "tokens": 0, "open_mean": float(self.online_rl.cfg.open_target if self.online_rl else 72.0)}
        max_p = max(1, 1024 - len(t_ids))
        p_ids = p_ids[-max_p:]
        full_ids = p_ids + t_ids
        if len(full_ids) < 2:
            return {"nll": 0.0, "tokens": 0, "open_mean": float(self.online_rl.cfg.open_target if self.online_rl else 72.0)}

        active_layers = [l for l, s in self.slots.items() if s.branch is not None]
        self._set_state_stream(0)
        self._stream_dexat(False)
        for l in active_layers:
            br = self.slots[l].branch
            br.eval()
            br.linear1.collect_open = True
            br.linear1.open_stats = None
        try:
            with torch.no_grad():
                inp = torch.tensor([full_ids[:-1]], dtype=torch.long, device=self.dev)
                tgt = torch.tensor(full_ids[1:], dtype=torch.long, device=self.dev)
                out = self.text_model(input_ids=inp, use_cache=False)
                hs = out.last_hidden_state[0]
                t_start = max(0, len(p_ids) - 1)
                t_end = len(full_ids) - 1
                hs_slice = hs[t_start:t_end]
                tgt_slice = tgt[t_start:t_end]
                nll_chunks = []
                for i0 in range(0, hs_slice.size(0), 256):
                    i1 = min(i0 + 256, hs_slice.size(0))
                    logits = self.lm_head(hs_slice[i0:i1]).float()
                    nll_chunks.append(torch.nn.functional.cross_entropy(logits, tgt_slice[i0:i1], reduction="none"))
                    del logits
                nll_val = float(torch.cat(nll_chunks, dim=0).mean().item()) if nll_chunks else 0.0
                open_vals: list[float] = []
                for l in active_layers:
                    st = self.slots[l].branch.linear1.open_stats
                    if st is not None and float(st[1]) > 0:
                        open_vals.append(float(st[0] / st[1]))
                default_open = float(self.online_rl.cfg.open_target) if self.online_rl is not None else 72.0
                open_mean = sum(open_vals) / len(open_vals) if open_vals else default_open
                del out, hs, hs_slice, tgt_slice, inp, tgt, nll_chunks
                return {"nll": round(nll_val, 4), "tokens": int(t_end - t_start), "open_mean": round(open_mean, 2)}
        finally:
            for l in active_layers:
                br = self.slots[l].branch
                br.linear1.collect_open = False
                br.linear1.open_stats = None
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def score_text_nll(self, prompt_text: str, target_text: str) -> dict[str, float]:
        with self._status_lock:
            if self._status.state != "ready":
                raise RuntimeError("Model is not loaded yet.")
        if not self._gen_lock.acquire(timeout=2.0):
            raise RuntimeError("Model is busy generating.")
        try:
            return self._score_text_nll_unlocked(prompt_text, target_text)
        finally:
            self._gen_lock.release()

    def reset_online_weights(self) -> dict[str, Any]:
        with self._status_lock:
            is_ready = self._status.state == "ready"
        if not is_ready or self.online_rl is None or self._manifest_dir is None:
            raise RuntimeError("Model is not loaded yet.")
        if not self._gen_lock.acquire(timeout=1.5):
            raise RuntimeError("Model is busy generating — wait for the current reply to finish before resetting.")
        try:
            out = self.online_rl.reset_to_original(self._manifest_dir, self._manifest_layers)
            # Re-apply active depot_low/depot_high runtime overrides if any were set
            if self.se is not None and hasattr(self.se, "get_runtime_hyperparams") and hasattr(self.se, "set_runtime_hyperparams"):
                cur_hp = self.se.get_runtime_hyperparams(self.slots)
                self.se.set_runtime_hyperparams(
                    self.slots,
                    depot_low=cur_hp.get("depot_low"),
                    depot_high=cur_hp.get("depot_high"),
                )
            self._sync_online_status()
            self._refresh_vram()
            return out
        finally:
            self._gen_lock.release()

    def get_hyperparams(self) -> dict[str, Any]:
        if self.se is not None and hasattr(self.se, "get_runtime_hyperparams"):
            return self.se.get_runtime_hyperparams(self.slots)
        defaults = {
            "pot_per_step": 64,
            "dexat_dev": None,
            "dexat_bias": None,
            "dexat_short_tau": None,
            "dep_base": 30.0,
            "depot_low": 8,
            "depot_high": 16,
            "gen_temperature": float(self.settings.default_temperature),
        }
        cur = {**defaults, **self._pending_hp}
        return {
            **cur,
            "trained_defaults": {
                "dexat_dev": 0.1,
                "dexat_bias": 0.5,
                "dexat_short_tau": 2.0,
            },
            "defaults": defaults,
        }

    def set_hyperparams(self, updates: dict[str, Any]) -> dict[str, Any]:
        if self.se is None or not hasattr(self.se, "set_runtime_hyperparams"):
            self._pending_hp.update(updates)
            return self.get_hyperparams()
        with self._gen_lock:
            return self.se.set_runtime_hyperparams(self.slots, **updates)

    def reset_hyperparams(self) -> dict[str, Any]:
        self._pending_hp.clear()
        if self.se is None or not hasattr(self.se, "reset_runtime_hyperparams"):
            return self.get_hyperparams()
        with self._gen_lock:
            return self.se.reset_runtime_hyperparams(self.slots)

    def _refresh_vram(self) -> None:
        torch = self.torch
        if torch is None or not torch.cuda.is_available():
            return
        try:
            dev_idx = self.dev.index if (self.dev is not None and self.dev.index is not None) else 0
            alloc = torch.cuda.memory_allocated(dev_idx) / (1024 ** 3)
            resv = torch.cuda.memory_reserved(dev_idx) / (1024 ** 3)
            total = torch.cuda.get_device_properties(dev_idx).total_memory / (1024 ** 3)
            with self._status_lock:
                self._status.vram_allocated_gb = round(alloc, 2)
                self._status.vram_reserved_gb = round(resv, 2)
                self._status.vram_total_gb = round(total, 2)
        except Exception:
            pass

    def _download_hf_repo(
        self,
        repo_id: str,
        target_dir: Path,
        token: str,
        require_token: bool,
        progress_start: float,
        progress_span: float,
        label: str,
    ) -> None:
        """
        Reliable RunPod-safe Hugging Face downloader (mirrors SixEyes_9B5.1.py):
        avoids snapshot_download chmod/0-byte-cache pitfalls on network volumes by
        streaming each file to .part, verifying exact size, and atomically renaming.
        """
        target_dir.mkdir(parents=True, exist_ok=True)
        done_marker = target_dir / ".download_complete"
        force_redownload = os.environ.get("FORCE_REDOWNLOAD", "0").strip().lower() in (
            "1",
            "true",
            "yes",
        )
        if done_marker.is_file() and not force_redownload:
            logger.info("Using cached %s from %s", repo_id, target_dir)
            self._update_status(
                state="downloading",
                stage=f"Cached {label}",
                detail=f"Found completed download in {target_dir}",
                progress=progress_start + progress_span,
            )
            return

        import requests
        from huggingface_hub import HfApi, get_token, hf_hub_url
        from huggingface_hub.constants import HF_HUB_CACHE

        effective_token = token or (get_token() or "")
        if require_token and not effective_token:
            raise RuntimeError(
                f"HF_TOKEN is not set. A Hugging Face access token with read access "
                f"to private repo '{repo_id}' is required."
            )

        self._update_status(
            state="downloading",
            stage=f"Fetching file list for {label}",
            detail=repo_id,
            progress=progress_start,
        )

        api = HfApi(token=effective_token or None)
        info = api.model_info(repo_id, files_metadata=True)
        blobs_dir = Path(HF_HUB_CACHE) / ("models--" + repo_id.replace("/", "--")) / "blobs"
        siblings = [f for f in info.siblings if not f.rfilename.endswith("/")]
        total_bytes = sum((f.lfs.size if f.lfs else f.size) or 0 for f in siblings)
        done_bytes = 0

        headers = {"Authorization": f"Bearer {effective_token}"} if effective_token else {}

        for idx, f in enumerate(siblings, start=1):
            dst = target_dir / f.rfilename
            want = (f.lfs.size if f.lfs else f.size)
            if dst.is_file() and (want is None or dst.stat().st_size == want):
                done_bytes += want or dst.stat().st_size
                pct = progress_start + progress_span * (
                    (done_bytes / total_bytes) if total_bytes > 0 else (idx / max(len(siblings), 1))
                )
                self._update_status(
                    state="downloading",
                    stage=f"Verifying {label} ({idx}/{len(siblings)})",
                    detail=f.rfilename,
                    progress=round(pct, 1),
                )
                continue

            dst.parent.mkdir(parents=True, exist_ok=True)
            part = Path(str(dst) + ".part")
            blob_key = f.lfs.sha256 if f.lfs else f.blob_id
            cached_blob = blobs_dir / blob_key if blob_key else None

            if cached_blob and cached_blob.is_file() and (want is None or cached_blob.stat().st_size == want):
                self._update_status(
                    state="downloading",
                    stage=f"Copying {label} from HF cache ({idx}/{len(siblings)})",
                    detail=f.rfilename,
                    progress=round(
                        progress_start
                        + progress_span * ((done_bytes / total_bytes) if total_bytes > 0 else (idx / len(siblings))),
                        1,
                    ),
                )
                shutil.copyfile(cached_blob, part)
                done_bytes += want or part.stat().st_size
            else:
                size_gb = (want / 1e9) if want else 0.0
                logger.info("Downloading %s/%s (%.2f GB)", repo_id, f.rfilename, size_gb)
                url = hf_hub_url(repo_id, f.rfilename, revision=info.sha)
                file_done = 0
                last_ui_update = 0.0
                with requests.get(
                    url,
                    stream=True,
                    timeout=120,
                    allow_redirects=True,
                    headers=headers,
                ) as resp:
                    resp.raise_for_status()
                    with open(part, "wb") as out:
                        for chunk in resp.iter_content(chunk_size=1 << 23):  # 8 MB chunks
                            if not chunk:
                                continue
                            out.write(chunk)
                            file_done += len(chunk)
                            now = time.time()
                            if now - last_ui_update >= 0.5:
                                last_ui_update = now
                                cur_total = done_bytes + file_done
                                pct = progress_start + progress_span * (
                                    (cur_total / total_bytes) if total_bytes > 0 else (idx / len(siblings))
                                )
                                detail_str = (
                                    f"{f.rfilename} ({file_done / 1e9:.2f} / {size_gb:.2f} GB)"
                                    if want
                                    else f.rfilename
                                )
                                self._update_status(
                                    state="downloading",
                                    stage=f"Downloading {label} ({idx}/{len(siblings)})",
                                    detail=detail_str,
                                    progress=round(min(pct, progress_start + progress_span), 1),
                                )
                done_bytes += want or file_done

            if want is not None and part.stat().st_size != want:
                raise RuntimeError(
                    f"Download size mismatch for {repo_id}/{f.rfilename}: "
                    f"got {part.stat().st_size} of {want} bytes"
                )
            os.replace(part, dst)

        done_marker.write_text(f"{info.sha}\n", encoding="utf-8")
        self._update_status(
            state="downloading",
            stage=f"Downloaded {label}",
            detail=f"Ready at {target_dir}",
            progress=round(progress_start + progress_span, 1),
        )

    def load(self) -> None:
        self._update_status(
            state="initializing",
            stage="Importing SixEyes 9B5.1 runtime",
            detail="Loading PyTorch, Transformers, and SixEyes_9B5.1.py",
            progress=2.0,
        )

        import torch
        import transformers
        from transformers import AutoConfig, AutoModelForImageTextToText, AutoTokenizer

        self.torch = torch

        if int(transformers.__version__.split(".")[0]) < 5:
            raise RuntimeError(
                f"Qwen3.5 (qwen3_5) requires transformers >= 5.2, found {transformers.__version__}"
            )
        if not torch.cuda.is_available():
            raise RuntimeError(
                "No CUDA GPU detected. Run on a CUDA GPU pod, or set MOCK_MODEL=1 for local CPU UI testing."
            )

        mod_path = _resolve_sixeyes_module_path(self.settings)
        se = _import_sixeyes_module(mod_path)
        self.se = se

        # Apply configured 5.1 inference knobs
        se.decode_sparse = self.settings.decode_sparse
        se.use_cuda_ext = self.settings.use_cuda_ext
        se.frozen_bf16_gemm = self.settings.frozen_bf16_gemm
        se.compact_frozen = self.settings.compact_frozen

        gpu_name = torch.cuda.get_device_name(0)
        self._update_status(device=f"cuda:0 ({gpu_name})")

        # 1. Download base Qwen3.5-9B weights (if not already cached on /workspace)
        self._download_hf_repo(
            repo_id=self.settings.base_repo,
            target_dir=self.settings.base_weights_dir,
            token=self.settings.hf_token,
            require_token=False,
            progress_start=5.0,
            progress_span=30.0,
            label="base model (Qwen3.5-9B)",
        )

        # 2. Download private SixEyes-9B5.1-sparse-distill checkpoint
        self._download_hf_repo(
            repo_id=self.settings.checkpoint_repo,
            target_dir=self.settings.checkpoint_dir,
            token=self.settings.hf_token,
            require_token=True,
            progress_start=35.0,
            progress_span=25.0,
            label="SixEyes checkpoint",
        )

        manifest_dir = _find_manifest_dir(
            self.settings.checkpoint_dir, self.settings.checkpoint_subdir
        )
        manifest = json.loads((manifest_dir / "manifest.json").read_text(encoding="utf-8"))
        manifest_layers: dict[str, Any] = manifest.get("layers", {})
        if not manifest_layers:
            raise RuntimeError(f"manifest.json in {manifest_dir} has no layers.")

        # 3. Load tokenizer & base model skeleton onto GPU 0
        base_path = str(self.settings.base_weights_dir)
        self._update_status(
            state="loading",
            stage="Loading base Qwen3.5-9B backbone",
            detail=f"From {base_path} onto {gpu_name}",
            progress=62.0,
        )

        tokenizer = AutoTokenizer.from_pretrained(base_path)
        tokenizer.model_max_length = 1 << 30
        self.tokenizer = tokenizer

        eos_id = tokenizer.convert_tokens_to_ids("<|endoftext|>")
        im_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
        im_start_id = tokenizer.convert_tokens_to_ids("<|im_start|>")
        self.stop_ids = {
            tid
            for tid in (eos_id, im_end_id, im_start_id, tokenizer.eos_token_id)
            if isinstance(tid, int) and tid >= 0
        }
        # Detect Qwen3/3.5 <think> / </think> token IDs explicitly so decoding never strips them
        ts_id = tokenizer.convert_tokens_to_ids("<think>")
        te_id = tokenizer.convert_tokens_to_ids("</think>")
        unk_id = tokenizer.unk_token_id
        self.think_start_id = int(ts_id) if isinstance(ts_id, int) and ts_id >= 0 and ts_id != unk_id else None
        self.think_end_id = int(te_id) if isinstance(te_id, int) and te_id >= 0 and te_id != unk_id else None
        close_ids = tokenizer("\n</think>\n\n", add_special_tokens=False)["input_ids"]
        if not close_ids and self.think_end_id is not None:
            close_ids = [self.think_end_id]
        self.think_close_ids = list(close_ids)
        self._manifest_dir = manifest_dir
        self._manifest_layers = manifest_layers

        cfg_outer = AutoConfig.from_pretrained(base_path)
        cfg_text = getattr(cfg_outer, "text_config", cfg_outer)
        replaceable = [
            i for i, t in enumerate(cfg_text.layer_types) if t in se.replace_layer_types
        ]
        full_layers = [
            i for i, t in enumerate(cfg_text.layer_types) if t == "full_attention"
        ]
        self._update_status(total_layers=len(replaceable))

        outer = AutoModelForImageTextToText.from_pretrained(
            base_path,
            dtype=torch.bfloat16,
            device_map={"": 0},
        )
        offloaded = {
            k: v
            for k, v in (getattr(outer, "hf_device_map", None) or {}).items()
            if str(v) in ("cpu", "disk")
        }
        if offloaded:
            raise RuntimeError(
                f"Base model was partially offloaded ({offloaded}); SixEyes requires all layers on GPU 0."
            )
        for p in outer.parameters():
            p.requires_grad_(False)
        outer.eval()

        # Drop vision encoder (~0.9 GB freed)
        if getattr(outer.model, "visual", None) is not None:
            outer.model.visual = None
            torch.cuda.empty_cache()

        text_model = (
            outer.model.language_model
            if hasattr(outer.model, "language_model")
            else outer.model
        )
        lm_head = outer.lm_head
        cfg = getattr(outer.config, "text_config", outer.config)
        dev = text_model.embed_tokens.weight.device
        hidden = cfg.hidden_size

        self.outer = outer
        self.text_model = text_model
        self.lm_head = lm_head
        self.dev = dev

        if full_layers:
            attn0 = text_model.layers[full_layers[0]].self_attn
            rope_fn = getattr(
                sys.modules[type(attn0).__module__],
                "apply_rotary_pos_emb",
                se._apply_rotary_fallback,
            )
        else:
            rope_fn = se._apply_rotary_fallback

        slots = {l: se.SwappableMLP(l, text_model.layers[l], rope_fn) for l in replaceable}
        self.slots = slots

        # 4. Load all 32 SixEyes 5.1 branches and drop original Qwen MLP weights (SixEyes-only)
        loaded_count = 0
        n_total = len(replaceable)
        for idx, l in enumerate(replaceable, start=1):
            entry = manifest_layers.get(str(l))
            if entry is None:
                logger.warning(
                    "Layer %d missing from manifest.json — keeping base MLP for this layer",
                    l,
                )
                continue

            layer_file = manifest_dir / entry["file"]
            if not layer_file.is_file():
                raise FileNotFoundError(
                    f"Manifest references layer {l} file {layer_file}, but it does not exist."
                )

            pct = 68.0 + 27.0 * (idx / max(n_total, 1))
            self._update_status(
                state="loading",
                stage=f"Loading SixEyes layer {idx}/{n_total}",
                detail=f"Layer {l} ({entry['file']})",
                progress=round(pct, 1),
                loaded_layers=loaded_count,
            )

            br = self._load_single_branch(se, l, layer_file, hidden, dev)
            slots[l].set_branch(br)
            slots[l].mode = "student"
            # SixEyes-only mode: free original Qwen MLP weights (~340 MB per layer, ~11 GB total)
            slots[l].orig = None
            loaded_count += 1
            self.n_gate_seq = br.n_gate_seq

            if idx % 4 == 0:
                torch.cuda.empty_cache()

        gc.collect()
        torch.cuda.empty_cache()
        self._refresh_vram()
        self._update_status(
            loaded_layers=loaded_count,
            max_state_stream=max(0, self.n_gate_seq - 1),
        )
        logger.info(
            "Loaded %d/%d SixEyes 5.1 layers in 1-stream split bf16-general / fp32-gated mode",
            loaded_count,
            n_total,
        )

        # 4b. Initialize Option 2 -> Option 3 Online RL + 8-bit AdamW manager and auto-load online weights if present
        self._update_status(
            state="loading",
            stage="Initializing 8-bit AdamW & Online RL",
            detail=f"Checking {self.settings.online_weights_dir}",
            progress=95.5,
        )
        init_rl_cfg = OnlineRLConfig(
            rl_mode=self.settings.default_online_rl_mode if self.settings.default_online_rl_mode in ("off", "option2", "option3") else "option2",
            online_ntp_enabled=bool(self.settings.default_online_ntp_enabled),
            online_lr=float(self.settings.default_online_lr),
            auto_save_every=int(self.settings.default_online_auto_save_every),
        )
        # Construct locally & finish load + pre-load config overlay + warmup BEFORE publishing self.online_rl
        mgr = OnlineRLManager(
            outer=self.outer,
            text_model=self.text_model,
            lm_head=self.lm_head,
            slots=self.slots,
            hidden_size=hidden,
            dev=dev,
            online_dir=self.settings.online_weights_dir,
            base_repo=self.settings.base_repo,
            checkpoint_repo=self.settings.checkpoint_repo,
            stream_idx=self.settings.default_state_stream,
            config=init_rl_cfg,
        )
        loaded_online = mgr.try_load_online_weights()
        with self._status_lock:
            pending_online = dict(self._pending_online_cfg)
            self._pending_online_cfg.clear()
        if pending_online:
            mgr.update_config(pending_online)
        logger.info(
            "Online RL ready (weights_source=%s, optimizer=%s, rl_mode=%s, ntp=%s)",
            mgr.weights_source,
            mgr.optimizer_name,
            mgr.cfg.rl_mode,
            mgr.cfg.online_ntp_enabled,
        )

        if self._pending_hp and hasattr(se, "set_runtime_hyperparams"):
            se.set_runtime_hyperparams(self.slots, **self._pending_hp)
            self._pending_hp.clear()

        # 5. Optional tiny warmup so CUDA/Triton JIT + SwappableMLP self-checks finish before first user prompt
        if self.settings.run_warmup:
            self._update_status(
                state="warming_up",
                stage="Compiling kernels & running self-checks",
                detail="One-time CUDA/Triton warmup pass",
                progress=97.0,
            )
            self._warmup()

        self.online_rl = mgr
        self._sync_online_status()
        self._refresh_vram()
        src_tag = f"online ({self.online_rl.online_steps} steps)" if loaded_online else "original"
        self._update_status(
            state="ready",
            stage="Ready",
            detail=f"SixEyes 9B5.1 1-stream split ({loaded_count}/{n_total} layers, weights: {src_tag})",
            progress=100.0,
            error=None,
        )

    def _load_single_branch(self, se, l: int, layer_file: Path, hidden: int, dev):
        torch = self.torch
        ck = torch.load(str(layer_file), map_location=dev, weights_only=True)
        c = ck["config"]
        fmt = c.get("branch_format")
        if fmt not in (se.BRANCH_FORMAT, "9B3.8w-1h"):
            raise ValueError(
                f"Layer {l} ({layer_file.name}) has unsupported branch_format {fmt!r}"
            )
        for key, want in (
            ("layer", l),
            ("base_repo", se.base_repo),
            ("hidden_size", hidden),
            ("batch_size", se.batch_size),
            ("gate_slots", se.gate_slots),
        ):
            if c[key] != want:
                raise ValueError(
                    f"Layer {l} saved with {key}={c[key]!r}, expected {want!r}"
                )

        layer_nmda_slots = int(c["nmda_slots"])
        layer_pot_cand = c.get("pot_cand", se.pot_cand)
        layer_pot_per_step = int(se.pot_per_step)
        sg_flag = c.get("shared_gates", se.shared_gates) if fmt == se.BRANCH_FORMAT else se.shared_gates

        br = se.GatedBranch(
            hidden,
            c["branch_inter"],
            se.batch_size,
            shared_gates_flag=sg_flag,
            nmda_slots_n=layer_nmda_slots,
            pot_cand_range=layer_pot_cand,
            pot_per_step_n=layer_pot_per_step,
        ).to(dev)

        if fmt == "9B3.8w-1h":
            br.load_from_legacy_state_dict(ck["state_dict"])
        else:
            sd = ck["state_dict"]
            if "linear1.pot_cand_len" not in sd:
                sd = dict(sd)
                sd["linear1.pot_cand_len"] = br.linear1.pot_cand_len
            br.load_state_dict(sd)

        del ck
        br.requires_grad_(False)
        br.eval()
        br.nmda_live = False

        if "unit_active_frac" in c:
            br.__dict__["unit_active_frac"] = c["unit_active_frac"]
        elif se.unit_sparse:
            br.__dict__["unit_active_frac"] = se._LEGACY_UNIT_ACTIVE_FRAC.get(l)

        for k_c in ("_pot_cand", "_pot_cand_stale", "_pot_donors", "_cand_max", "_pot_cand_aux_cache"):
            br.linear1.__dict__.pop(k_c, None)

        # Slice to 1 stream & split into frozen bf16 general + trainable fp32 gated weights
        # (precomputes fp32 _pot_cand before casting general rows to bf16)
        br.enable_split_online_(stream_idx=self.settings.default_state_stream)

        br._rows_ready = {i for i in range(br.n_gate_seq) if bool(br.rows_init[i])}
        br.__dict__["_scale_seen"] = bool(br.scale_set)
        br.__dict__["_out_seen"] = bool(br.out_set)
        gsc = br.__dict__.get("_gate_sort_cache")
        if gsc is not None:
            gsc.invalidate()

        br.state_rows = [0]
        return br

    def _stream_dexat(self, on: bool) -> None:
        for sl in self.slots.values():
            if sl.branch is not None:
                sl.branch.dexat.stream = {} if on else None

    def _set_state_stream(self, stream_idx: int) -> int:
        clamped = min(max(0, int(stream_idx)), max(0, self.n_gate_seq - 1))
        for sl in self.slots.values():
            if sl.branch is not None:
                sl.branch.state_rows = [clamped]
        return clamped

    def _warmup(self) -> None:
        torch = self.torch
        ids = self.tokenizer("Hello", add_special_tokens=False)["input_ids"]
        if not ids:
            ids = [1]
        inp = torch.tensor([ids], dtype=torch.long)
        with torch.no_grad():
            try:
                self._stream_dexat(True)
                out = self.text_model(input_ids=inp.to(self.dev), use_cache=True)
                nxt = self.lm_head(out.last_hidden_state[:, -1]).argmax(dim=-1, keepdim=True)
                _ = self.text_model(
                    input_ids=nxt.to(self.dev),
                    past_key_values=out.past_key_values,
                    use_cache=True,
                )
                del out
            finally:
                self._stream_dexat(False)
                torch.cuda.synchronize()
                torch.cuda.empty_cache()

    def _collect_prior_assistant_token_positions(
        self,
        clean_messages: list[dict[str, str]],
        prompt_ids: list[int],
        block_size: int,
    ) -> list[tuple[int, int]]:
        """Return (prompt_pos, token_id) for prior assistant responses within the context window."""
        if not prompt_ids:
            return []
        min_pos = max(0, len(prompt_ids) - block_size)
        out: list[tuple[int, int]] = []
        asst_hdr = self.tokenizer("<|im_start|>assistant\n", add_special_tokens=False)["input_ids"]
        im_end = self.tokenizer.convert_tokens_to_ids("<|im_end|>")
        if asst_hdr and isinstance(im_end, int) and im_end >= 0:
            hlen = len(asst_hdr)
            n = len(prompt_ids)
            i = 0
            while i <= n - hlen:
                if prompt_ids[i : i + hlen] == asst_hdr:
                    start = i + hlen
                    end = start
                    while end < n and prompt_ids[end] != im_end:
                        end += 1
                    if end < n:  # Completed prior assistant turn (not trailing generation prompt)
                        s = max(start, min_pos)
                        for pos in range(s, end):
                            out.append((pos, int(prompt_ids[pos])))
                    i = end + 1
                else:
                    i += 1
            return out

        # Fallback for non-ChatML templates: tokenize prior assistant replies directly
        fallback_toks: list[int] = []
        for m in clean_messages:
            if m.get("role") == "assistant" and m.get("content"):
                fallback_toks.extend(
                    self.tokenizer(m["content"], add_special_tokens=False)["input_ids"]
                )
        fallback_toks = fallback_toks[-block_size:]
        base = max(min_pos, len(prompt_ids) - len(fallback_toks))
        return [(base + idx, int(tid)) for idx, tid in enumerate(fallback_toks)]

    def _sample_next(
        self,
        hs,
        penalized_ids: list[int],
        params: GenerationParams,
        ban_ids: Optional[set[int]] = None,
    ):
        torch = self.torch
        logits = self.lm_head(hs).float()  # (1, vocab)
        log_probs_raw = torch.log_softmax(logits, dim=-1)

        if ban_ids:
            vocab_n = logits.size(-1)
            valid_ban = [tid for tid in ban_ids if 0 <= tid < vocab_n]
            if valid_ban:
                logits[:, valid_ban] = float("-inf")

        if params.repetition_penalty != 1.0 and penalized_ids:
            vocab_n = logits.size(-1)
            skip_ids = set(self.stop_ids)
            if self.think_start_id is not None:
                skip_ids.add(self.think_start_id)
            if self.think_end_id is not None:
                skip_ids.add(self.think_end_id)
            unique_ids = sorted(
                {int(tid) for tid in penalized_ids if 0 <= int(tid) < vocab_n and int(tid) not in skip_ids}
            )
            if unique_ids:
                seen = torch.tensor(
                    unique_ids,
                    dtype=torch.long,
                    device=logits.device,
                )
                vals = logits.index_select(-1, seen)
                vals = torch.where(
                    vals < 0,
                    vals * params.repetition_penalty,
                    vals / params.repetition_penalty,
                )
                logits.index_copy_(-1, seen, vals)

        if params.temperature <= 0.0:
            nxt = logits.argmax(dim=-1, keepdim=True)
            lp = float(log_probs_raw[0, nxt[0, 0]].item())
            return nxt.cpu(), lp

        logits = logits / max(params.temperature, 1e-5)
        k = min(max(1, int(params.top_k)), logits.size(-1))
        top = torch.topk(logits, k, dim=-1)
        probs = torch.softmax(top.values, dim=-1)
        sp, si = torch.sort(probs, descending=True, dim=-1)
        keep = (sp.cumsum(-1) - sp) < max(min(params.top_p, 1.0), 1e-5)
        keep[..., 0] = True
        sp = sp * keep
        sp = sp / sp.sum(-1, keepdim=True).clamp(min=1e-12)
        choice = si.gather(-1, torch.multinomial(sp, 1))
        nxt = top.indices.gather(-1, choice)
        lp = float(log_probs_raw[0, nxt[0, 0]].item())
        return nxt.cpu(), lp

    def _clean_messages_for_template(self, messages: list[dict[str, str]]) -> list[dict[str, str]]:
        cleaned: list[dict[str, str]] = []
        for m in messages:
            role = m.get("role", "")
            content = m.get("content", "")
            if role == "assistant":
                content = strip_thinking_blocks(content)
                # Drop empty assistant stubs (e.g. stopped during <think> or 0-token turns)
                # so `<|im_start|>assistant\n<|im_end|>` never poisons subsequent turns.
                if not content.strip():
                    continue
            cleaned.append({"role": role, "content": content})
        return cleaned

    def _locate_last_user_span(
        self,
        clean_messages: list[dict[str, str]],
        prompt_text: str,
        prompt_ids: list[int],
    ) -> tuple[int, int]:
        """Find exact token span [u0, u1) of the incoming external user message inside prompt_ids.
        Returns (0, 0) on any mismatch so Online NTP never trains on template/system/assistant tokens.
        """
        last_u_idx = -1
        for i in range(len(clean_messages) - 1, -1, -1):
            if clean_messages[i].get("role") == "user":
                last_u_idx = i
                break
        if last_u_idx < 0:
            return (0, 0)
        u_text = clean_messages[last_u_idx].get("content", "")
        if not u_text:
            return (0, 0)

        try:
            # 1. Exact character-span mapping on the rendered prompt_text (immune to Qwen3.5 template changes & BPE merges)
            char_start = -1
            char_end = -1
            marker = "<|im_start|>user\n"
            m_pos = prompt_text.rfind(marker)
            if m_pos >= 0:
                body_start = m_pos + len(marker)
                end_pos = prompt_text.find("<|im_end|>", body_start)
                if end_pos < 0:
                    end_pos = len(prompt_text)
                rel = prompt_text.find(u_text, body_start, end_pos)
                if rel >= 0:
                    char_start, char_end = rel, rel + len(u_text)
            if char_start < 0:
                # Fallback for non-ChatML templates: last exact occurrence of u_text inside prompt_text
                pos = prompt_text.rfind(u_text)
                if pos >= 0:
                    char_start, char_end = pos, pos + len(u_text)

            if char_start >= 0 and char_end > char_start:
                try:
                    enc = self.tokenizer(
                        prompt_text, add_special_tokens=False, return_offsets_mapping=True
                    )
                    offsets = enc.get("offset_mapping")
                    if offsets and len(offsets) == len(prompt_ids):
                        tok_idxs = [
                            idx
                            for idx, (s, e) in enumerate(offsets)
                            if e > s and s < char_end and e > char_start
                        ]
                        if tok_idxs:
                            return (tok_idxs[0], tok_idxs[-1] + 1)
                except (NotImplementedError, TypeError, ValueError):
                    pass

                # Slow-tokenizer fallback: tokenize prefix up to char_start and up to char_end
                u0 = len(self.tokenizer(prompt_text[:char_start], add_special_tokens=False)["input_ids"])
                u1 = len(self.tokenizer(prompt_text[:char_end], add_special_tokens=False)["input_ids"])
                u0 = max(0, min(u0, len(prompt_ids)))
                u1 = max(u0, min(u1, len(prompt_ids)))
                if u1 > u0:
                    return (u0, u1)
            return (0, 0)
        except Exception:
            return (0, 0)

    def _decode_visible(self, tok_ids: list[int]) -> str:
        if not tok_ids:
            return ""
        return self.tokenizer.decode(tok_ids, skip_special_tokens=True)

    def generate_stream(
        self,
        messages: list[dict[str, str]],
        params: GenerationParams,
        cancel_event: threading.Event,
        conv_id: str = "default",
        *,
        skip_ntp: bool = False,
        consolidate_slots: bool = True,
        reward_fn: Optional[Callable[[dict[str, Any]], Optional[float]]] = None,
    ) -> Generator[dict[str, Any], None, None]:
        with self._status_lock:
            if self._status.state != "ready":
                raise RuntimeError(
                    f"Model is not ready yet (current state: {self._status.state} — {self._status.stage})."
                )

        if not self._gen_lock.acquire(blocking=False):
            raise RuntimeError("Model is currently generating another response. Please wait or click Stop.")

        torch = self.torch
        past = None
        try:
            stream_idx = self._set_state_stream(0)
            if params.seed is not None:
                torch.manual_seed(int(params.seed))

            clean_messages = self._clean_messages_for_template(messages)
            try:
                prompt_text = self.tokenizer.apply_chat_template(
                    clean_messages,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=params.enable_thinking,
                )
            except TypeError:
                prompt_text = self.tokenizer.apply_chat_template(
                    clean_messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )

            prompt_ids = self.tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
            if not prompt_ids:
                raise ValueError("Formatted prompt produced 0 tokens.")

            user_span = self._locate_last_user_span(clean_messages, prompt_text, prompt_ids)
            block_size = max(128, int(params.block_size))
            kv_refill = min(max(64, int(params.kv_refill)), block_size - 1)
            max_answer_tokens = max(1, min(int(params.max_tokens), 4096))
            thinking_budget = max(16, min(int(params.thinking_budget), 4096))
            total_step_cap = max_answer_tokens + (thinking_budget if params.enable_thinking else 0)

            # Detect if Qwen3/3.5 chat template pre-opened <think> at the end of prompt_text
            in_thinking = bool(params.enable_thinking and prompt_text.rstrip().endswith("<think>"))
            think_started = in_thinking
            think_done_emitted = False
            think_t0 = time.time() if in_thinking else 0.0
            think_elapsed = 0.0
            think_budget_hit = False

            ids = torch.tensor([prompt_ids], dtype=torch.long)
            prompt_len = ids.size(1)
            prior_asst_pos_ids = self._collect_prior_assistant_token_positions(
                clean_messages, prompt_ids, block_size
            )
            generated_ids: list[int] = []
            gen_logprobs: list[float] = []
            think_ids: list[int] = []
            answer_ids: list[int] = []
            think_prefix = ""
            answer_prefix = ""
            emitted_think = ""
            emitted_answer = ""

            t0 = time.time()
            use_kv = self.settings.gen_kv_cache
            hs = None

            def _feed_tokens(tok_tensor, cur_len):
                nonlocal ids, past
                n_add = tok_tensor.size(1)
                ids = torch.cat([ids, tok_tensor], dim=1)
                if not use_kv:
                    out_n = self.text_model(input_ids=ids[:, -block_size:].to(self.dev), use_cache=False)
                    hs_o = out_n.last_hidden_state[:, -1].detach()
                    del out_n
                    return hs_o, min(ids.size(1), block_size)
                if cur_len + n_add > block_size:
                    # Drop existing KV cache BEFORE allocating refill cache (prevents 2x KV VRAM spike)
                    past = None
                    window = ids[:, -kv_refill:]
                    self._stream_dexat(True)
                    out_r = self.text_model(input_ids=window.to(self.dev), use_cache=True)
                    past = out_r.past_key_values
                    hs_r = out_r.last_hidden_state[:, -1].detach()
                    del out_r
                    return hs_r, window.size(1)
                out_s = self.text_model(
                    input_ids=tok_tensor.to(self.dev),
                    past_key_values=past,
                    use_cache=True,
                )
                past = out_s.past_key_values
                hs_s = out_s.last_hidden_state[:, -1].detach()
                del out_s
                return hs_s, cur_len + n_add

            with torch.no_grad():
                if use_kv:
                    window = ids[:, -block_size:]
                    self._stream_dexat(True)
                    out = self.text_model(input_ids=window.to(self.dev), use_cache=True)
                    past = out.past_key_values
                    hs = out.last_hidden_state[:, -1].detach()
                    del out
                    cur = window.size(1)
                else:
                    out_init = self.text_model(input_ids=ids[:, -block_size:].to(self.dev), use_cache=False)
                    hs = out_init.last_hidden_state[:, -1].detach()
                    del out_init
                    cur = min(ids.size(1), block_size)

                for _ in range(total_step_cap):
                    if cancel_event.is_set() or len(answer_ids) >= max_answer_tokens:
                        break
                    ban_ids: set[int] = set()
                    if not params.enable_thinking:
                        if self.think_start_id is not None:
                            ban_ids.add(self.think_start_id)
                        if self.think_end_id is not None:
                            ban_ids.add(self.think_end_id)
                    else:
                        if think_started and self.think_start_id is not None:
                            ban_ids.add(self.think_start_id)
                        if not in_thinking and self.think_end_id is not None:
                            ban_ids.add(self.think_end_id)
                    if in_thinking and not (think_prefix + emitted_think).strip():
                        # Don't allow immediate <|im_end|> before producing at least one thought token
                        ban_ids.update(self.stop_ids)
                    elif not in_thinking and not (answer_prefix + emitted_answer).strip():
                        # Never allow immediate EOS / <|im_end|> before producing at least one visible answer token
                        ban_ids.update(self.stop_ids)
                    win_start = max(0, (prompt_len + len(generated_ids)) - block_size)
                    rep_ids = [tid for pos, tid in prior_asst_pos_ids if pos >= win_start]
                    if generated_ids:
                        rep_ids.extend(generated_ids[-block_size:])
                    nxt, lp = self._sample_next(hs, rep_ids, params, ban_ids=ban_ids or None)
                    tok_id = int(nxt.item())
                    if tok_id in self.stop_ids:
                        if in_thinking:
                            in_thinking = False
                            think_done_emitted = True
                            dec_t = (think_prefix + self._decode_visible(think_ids)).rstrip("\ufffd")
                            if len(dec_t) > len(emitted_think):
                                yield {"type": "think_delta", "text": dec_t[len(emitted_think) :]}
                                emitted_think = dec_t
                            think_elapsed = round(max(time.time() - think_t0, 0.01), 2)
                            yield {
                                "type": "think_done",
                                "thinking_tokens": len(think_ids),
                                "thinking_elapsed_sec": think_elapsed,
                                "budget_hit": think_budget_hit,
                            }
                            # Model tried to end the turn inside <think> without emitting </think>.
                            # Close the thinking block in the KV cache and continue generating the final answer.
                            if self.think_close_ids:
                                for cid in self.think_close_ids:
                                    generated_ids.append(int(cid))
                                    gen_logprobs.append(float("nan"))
                                    hs, cur = _feed_tokens(torch.tensor([[int(cid)]], dtype=torch.long), cur)
                                continue
                        break

                    generated_ids.append(tok_id)
                    gen_logprobs.append(lp)

                    # Handle explicit <think> / </think> special tokens
                    if self.think_start_id is not None and tok_id == self.think_start_id and params.enable_thinking and not think_started:
                        in_thinking = True
                        think_started = True
                        think_t0 = time.time()
                        hs, cur = _feed_tokens(nxt, cur)
                        continue
                    if self.think_end_id is not None and tok_id == self.think_end_id and in_thinking:
                        in_thinking = False
                        think_done_emitted = True
                        think_elapsed = round(max(time.time() - think_t0, 0.01), 2)
                        dec_t = (think_prefix + self._decode_visible(think_ids)).rstrip("\ufffd")
                        if len(dec_t) > len(emitted_think):
                            yield {"type": "think_delta", "text": dec_t[len(emitted_think) :]}
                            emitted_think = dec_t
                        yield {
                            "type": "think_done",
                            "thinking_tokens": len(think_ids),
                            "thinking_elapsed_sec": think_elapsed,
                            "budget_hit": False,
                        }
                        hs, cur = _feed_tokens(nxt, cur)
                        continue

                    if in_thinking:
                        think_ids.append(tok_id)
                        dec_t = think_prefix + self._decode_visible(think_ids)
                        # Fallback if </think> was tokenized as plain text instead of a single special ID
                        if "</think>" in dec_t:
                            before_close, after_close = dec_t.split("</think>", 1)
                            if len(before_close) > len(emitted_think):
                                yield {"type": "think_delta", "text": before_close[len(emitted_think) :]}
                                emitted_think = before_close
                            in_thinking = False
                            think_done_emitted = True
                            think_elapsed = round(max(time.time() - think_t0, 0.01), 2)
                            yield {
                                "type": "think_done",
                                "thinking_tokens": len(think_ids),
                                "thinking_elapsed_sec": think_elapsed,
                                "budget_hit": False,
                            }
                            if after_close:
                                answer_prefix = after_close
                                if not after_close.endswith("\ufffd") and after_close.strip():
                                    emitted_answer = after_close
                                    yield {"type": "delta", "text": after_close}
                        elif not dec_t.endswith("\ufffd") and len(dec_t) > len(emitted_think):
                            yield {"type": "think_delta", "text": dec_t[len(emitted_think) :]}
                            emitted_think = dec_t

                        hs, cur = _feed_tokens(nxt, cur)

                        # Enforce thinking_budget: flush pending thinking, then inject \n</think>\n\n into KV cache
                        if in_thinking and len(think_ids) >= thinking_budget and self.think_close_ids:
                            dec_flush = (think_prefix + self._decode_visible(think_ids)).rstrip("\ufffd")
                            if len(dec_flush) > len(emitted_think):
                                yield {"type": "think_delta", "text": dec_flush[len(emitted_think) :]}
                                emitted_think = dec_flush
                            in_thinking = False
                            think_done_emitted = True
                            think_budget_hit = True
                            think_elapsed = round(max(time.time() - think_t0, 0.01), 2)
                            yield {
                                "type": "think_done",
                                "thinking_tokens": len(think_ids),
                                "thinking_elapsed_sec": think_elapsed,
                                "budget_hit": True,
                            }
                            for cid in self.think_close_ids:
                                generated_ids.append(int(cid))
                                gen_logprobs.append(float("nan"))
                                hs, cur = _feed_tokens(torch.tensor([[int(cid)]], dtype=torch.long), cur)
                    else:
                        answer_ids.append(tok_id)
                        dec_a = answer_prefix + self._decode_visible(answer_ids)
                        # Handle models that emit literal <think> when prompt didn't pre-open it
                        stripped_a = dec_a.lstrip()
                        if params.enable_thinking and not think_started and stripped_a.startswith("<think>"):
                            think_started = True
                            in_thinking = True
                            think_t0 = time.time()
                            after_open = dec_a.split("<think>", 1)[1]
                            answer_ids.clear()
                            answer_prefix = ""
                            emitted_answer = ""
                            if after_open:
                                think_prefix = after_open
                                emitted_think = after_open
                                yield {"type": "think_delta", "text": after_open}
                        elif (
                            params.enable_thinking
                            and not think_started
                            and len(answer_ids) <= 4
                            and stripped_a
                            and "<think>".startswith(stripped_a)
                        ):
                            pass  # Hold 1-3 prefix tokens until we know if literal <think> completes
                        elif not dec_a.endswith("\ufffd") and len(dec_a) > len(emitted_answer):
                            yield {"type": "delta", "text": dec_a[len(emitted_answer) :]}
                            emitted_answer = dec_a
                        hs, cur = _feed_tokens(nxt, cur)

            # Flush trailing UTF-8 bytes cleanly (never emit late think_delta after think_done)
            if think_ids and not think_done_emitted:
                final_t = (think_prefix + self._decode_visible(think_ids)).split("</think>", 1)[0].rstrip("\ufffd")
                if len(final_t) > len(emitted_think):
                    yield {"type": "think_delta", "text": final_t[len(emitted_think) :]}
            if in_thinking and not think_done_emitted:
                think_elapsed = round(max(time.time() - think_t0, 0.01), 2)
                yield {
                    "type": "think_done",
                    "thinking_tokens": len(think_ids),
                    "thinking_elapsed_sec": think_elapsed,
                    "budget_hit": think_budget_hit,
                }
            if answer_ids or answer_prefix:
                final_a = answer_prefix + self._decode_visible(answer_ids)
                if len(final_a) > len(emitted_answer):
                    yield {"type": "delta", "text": final_a[len(emitted_answer) :]}

            # Free KV cache and hidden states completely BEFORE post-turn online RL + NTP update
            self._stream_dexat(False)
            past = None
            hs = None
            if torch.cuda.is_available():
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
            elapsed = max(time.time() - t0, 1e-6)
            n_gen = len(generated_ids)

            final_answer_text = (answer_prefix + self._decode_visible(answer_ids)) if (answer_ids or answer_prefix) else emitted_answer
            final_think_text = (think_prefix + self._decode_visible(think_ids)).split("</think>", 1)[0] if (think_ids or think_prefix) else emitted_think
            r_ext_val: Optional[float] = None
            if reward_fn is not None and not cancel_event.is_set():
                try:
                    raw_r = reward_fn(
                        {
                            "answer": final_answer_text,
                            "thinking": final_think_text,
                            "score_fn": self._score_text_nll_unlocked,
                        }
                    )
                    if raw_r is not None:
                        fv = float(raw_r)
                        if math.isfinite(fv):
                            r_ext_val = max(-1.0, min(1.0, fv))
                except Exception as exc:
                    logger.warning("Extrinsic reward_fn failed (non-fatal): %s", exc)

            # Automatic post-turn Option 2 / Option 3 RL + Online NTP update
            online_state = None
            can_learn = (
                self.online_rl is not None
                and (
                    self.online_rl.cfg.rl_mode != "off"
                    or (
                        (not skip_ntp)
                        and self.online_rl.cfg.online_ntp_enabled
                        and self.online_rl.cfg.ntp_loss_weight > 0.0
                    )
                )
            )
            if can_learn and not cancel_event.is_set():
                try:
                    full_ids_list = prompt_ids + generated_ids
                    asst_span = (prompt_len, prompt_len + len(generated_ids))
                    online_state = self.online_rl.run_turn_update(
                        full_ids=full_ids_list,
                        user_span=user_span,
                        asst_span=asst_span,
                        ref_asst_logprobs=gen_logprobs,
                        conv_id=conv_id,
                        r_ext=r_ext_val,
                        skip_ntp=skip_ntp,
                        consolidate_slots=consolidate_slots,
                    )
                    self._sync_online_status()
                    if online_state is not None:
                        yield {"type": "online_update", "online": online_state}
                    else:
                        self.clear_pending_turn(conv_id)
                except Exception as exc:
                    self.clear_pending_turn(conv_id)
                    logger.exception("Online RL/NTP turn update failed (non-fatal)")
                    yield {"type": "online_error", "error": str(exc)}
            else:
                # Clear stale t+1 turn cache whenever a turn is cancelled or learning is paused
                self.clear_pending_turn(conv_id)

            yield {
                "type": "done",
                "stopped": cancel_event.is_set(),
                "stats": {
                    "prompt_tokens": prompt_len,
                    "tokens_generated": n_gen,
                    "thinking_tokens": len(think_ids),
                    "thinking_elapsed_sec": think_elapsed,
                    "elapsed_sec": round(elapsed, 2),
                    "tokens_per_sec": round(n_gen / elapsed, 2),
                    "state_stream": stream_idx,
                    "r_ext": r_ext_val,
                    "mock": False,
                },
            }
        finally:
            self._stream_dexat(False)
            if past is not None:
                del past
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            self._refresh_vram()
            self._gen_lock.release()


def create_engine(settings: Settings) -> BaseSixEyesEngine:
    if settings.mock_model:
        return MockSixEyesEngine(settings)
    return SixEyesEngine(settings)
