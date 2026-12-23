from __future__ import annotations

import json
import logging
import math
import os
import shutil
import threading
import time
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Optional

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:  # Allows MOCK_MODEL=1 CPU environments without PyTorch
    torch = None  # type: ignore
    nn = None  # type: ignore
    F = None  # type: ignore

_NN_MODULE_BASE = nn.Module if nn is not None else object
_NO_GRAD = (lambda fn: torch.no_grad()(fn)) if torch is not None else (lambda fn: fn)

logger = logging.getLogger("sixeyes.online_rl")


@dataclass
class OnlineRLConfig:
    """Live-configurable Option 2 -> Option 3 DA/5-HT Online RL + Online NTP settings."""

    rl_mode: str = "option2"  # "off" | "option2" | "option3"
    online_ntp_enabled: bool = True
    ntp_signal_gated: bool = True  # Scale NTP by unified DA/5-HT signal r_int = w_da*r_da + w_5ht*r_5ht
    ntp_loss_weight: float = 0.5
    online_lr: float = 3e-5
    critic_lr: float = 3e-4
    surprise_target: float = 2.0
    homeostat_ema_decay: float = 0.9
    da_ratio_override: Optional[float] = None  # None = Auto Homeostat; 0.0..1.0 = fixed manual DA share (5-HT = 1 - DA)
    cross_turn_weight: float = 0.5  # Weight for t+1 delayed evaluation of Turn t chat + info (0.0 disables)
    intrinsic_cap: float = 0.3
    open_target: float = 72.0
    open_sigma: float = 42.0
    kl_anchor_weight: float = 0.05
    grad_clip: float = 1.0
    max_protected_slots: int = 320  # Option 3: out of gate_slots=512 (keeps >=192 plastic)
    gamma_da: float = 0.85  # Option 3 phasic DA discount
    gamma_5ht: float = 0.98  # Option 3 tonic 5-HT discount (> gamma_da)
    da_lr_min_scale: float = 0.5
    da_lr_max_scale: float = 2.0
    auto_save_every: int = 5
    max_update_tokens: int = 512
    extrinsic_weight: float = 0.6  # Weight for extrinsic verifier reward r_ext in [-1, 1] when provided
    extrinsic_slot_gate: bool = True  # Option 3: gate slot_protect_score bonus by max(0, r_ext) when r_ext is set
    keep_rollback_snapshots: int = 3  # Retain up to N recent snap_* dirs for watchdog rollback

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def validated_update(self, updates: dict[str, Any]) -> "OnlineRLConfig":
        d = self.to_dict()
        # Convenience boolean alias: option3_enabled flips between option2 and option3 when rl_mode is not explicitly set
        if updates.get("option3_enabled") is not None and updates.get("rl_mode") is None:
            opt3 = bool(updates["option3_enabled"])
            if opt3:
                d["rl_mode"] = "option3"
            elif d["rl_mode"] == "option3":
                d["rl_mode"] = "option2"

        if "rl_mode" in updates and updates["rl_mode"] is not None:
            mode = str(updates["rl_mode"]).strip().lower()
            if mode not in ("off", "option2", "option3"):
                raise ValueError(f"rl_mode must be 'off', 'option2', or 'option3', got {mode!r}")
            d["rl_mode"] = mode
        if "online_ntp_enabled" in updates and updates["online_ntp_enabled"] is not None:
            d["online_ntp_enabled"] = bool(updates["online_ntp_enabled"])
        if "ntp_signal_gated" in updates and updates["ntp_signal_gated"] is not None:
            d["ntp_signal_gated"] = bool(updates["ntp_signal_gated"])
        if "extrinsic_slot_gate" in updates and updates["extrinsic_slot_gate"] is not None:
            d["extrinsic_slot_gate"] = bool(updates["extrinsic_slot_gate"])
        if "da_ratio_override" in updates:
            raw_r = updates["da_ratio_override"]
            if raw_r is None:
                d["da_ratio_override"] = None
            else:
                vf = float(raw_r)
                if not (math.isfinite(vf) and 0.0 <= vf <= 1.0):
                    raise ValueError(f"da_ratio_override must be null or in [0.0, 1.0], got {vf!r}")
                d["da_ratio_override"] = vf
        float_bounds = {
            "ntp_loss_weight": (0.0, 5.0),
            "online_lr": (1e-7, 1e-2),
            "critic_lr": (1e-6, 1e-2),
            "surprise_target": (0.0, 100.0),
            "homeostat_ema_decay": (0.0, 0.999),
            "cross_turn_weight": (0.0, 2.0),
            "intrinsic_cap": (0.0, 2.0),
            "open_target": (1.0, 256.0),
            "open_sigma": (1.0, 256.0),
            "kl_anchor_weight": (0.0, 2.0),
            "grad_clip": (0.0, 50.0),
            "gamma_da": (0.1, 0.999),
            "gamma_5ht": (0.1, 0.999),
            "da_lr_min_scale": (0.1, 1.0),
            "da_lr_max_scale": (1.0, 5.0),
            "extrinsic_weight": (0.0, 2.0),
        }
        for k, (lo, hi) in float_bounds.items():
            if k in updates and updates[k] is not None:
                vf = float(updates[k])
                if not (math.isfinite(vf) and lo <= vf <= hi):
                    raise ValueError(f"{k} must be in [{lo}, {hi}], got {vf!r}")
                d[k] = vf
        int_bounds = {
            "max_protected_slots": (0, 448),
            "auto_save_every": (0, 1000),
            "max_update_tokens": (64, 2048),
            "keep_rollback_snapshots": (1, 20),
        }
        for k, (lo, hi) in int_bounds.items():
            if k in updates and updates[k] is not None:
                vi = int(updates[k])
                if not lo <= vi <= hi:
                    raise ValueError(f"{k} must be in [{lo}, {hi}], got {vi!r}")
                d[k] = vi
        return OnlineRLConfig(**d)


class OnlineValueHeads(_NN_MODULE_BASE):
    """Lightweight external dual value head (DA phasic novelty + 5-HT tonic stability)."""

    def __init__(self, hidden_size: int, bottleneck: int = 256) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(hidden_size)
        self.fc = nn.Linear(hidden_size, bottleneck)
        self.v_da = nn.Linear(bottleneck, 1)
        self.v_5ht = nn.Linear(bottleneck, 1)
        with torch.no_grad():
            nn.init.zeros_(self.v_da.weight)
            nn.init.zeros_(self.v_da.bias)
            nn.init.zeros_(self.v_5ht.weight)
            nn.init.zeros_(self.v_5ht.bias)

    def forward(self, hs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = F.silu(self.fc(self.norm(hs.float())))
        return self.v_da(h).squeeze(-1), self.v_5ht(h).squeeze(-1)


def _atomic_torch_save(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(path) + ".tmp")
    with open(tmp, "wb") as f:
        torch.save(obj, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _atomic_json_write(obj: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(path) + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _build_8bit_adamw(param_groups: list[dict[str, Any]], lr: float, use_cuda: bool) -> tuple[torch.optim.Optimizer, str]:
    """Use bitsandbytes 8-bit AdamW on CUDA (4.5 GiB across 32 gated layers), with safe fallback."""
    if use_cuda:
        try:
            import bitsandbytes as bnb  # type: ignore

            opt = bnb.optim.AdamW8bit(param_groups, lr=lr, weight_decay=0.0)
            return opt, "AdamW8bit (bitsandbytes)"
        except Exception as exc:
            logger.warning("bitsandbytes AdamW8bit unavailable (%s); falling back to standard AdamW", exc)
    try:
        opt = torch.optim.AdamW(param_groups, lr=lr, weight_decay=0.0, fused=use_cuda)
        return opt, "AdamW (fused)" if use_cuda else "AdamW (cpu)"
    except (TypeError, RuntimeError):
        return torch.optim.AdamW(param_groups, lr=lr, weight_decay=0.0), "AdamW"


def _compute_habituation(token_ids: list[int], recent_window: deque[int]) -> float:
    """Repetition habituation in [0.05, 1.0]: penalizes 3-gram loops & verbatim repetition."""
    if len(token_ids) < 4:
        return 1.0
    trigrams = [tuple(token_ids[i : i + 3]) for i in range(len(token_ids) - 2)]
    uniq_ratio = len(set(trigrams)) / max(len(trigrams), 1)
    if len(recent_window) >= 6:
        rec = list(recent_window)
        rec_set = {tuple(rec[i : i + 3]) for i in range(len(rec) - 2)}
        overlap = sum(1 for tg in trigrams if tg in rec_set) / max(len(trigrams), 1)
    else:
        overlap = 0.0
    hab = uniq_ratio * (1.0 - 0.7 * overlap)
    return float(max(0.05, min(1.0, hab)))


def _move_state_tree(obj: Any, device: Any) -> Any:
    """Recursively move tensors in an optimizer state dict to `device`."""
    if torch is not None and isinstance(obj, torch.Tensor):
        return obj.detach().to(device)
    if isinstance(obj, dict):
        return {k: _move_state_tree(v, device) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_move_state_tree(v, device) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_move_state_tree(v, device) for v in obj)
    return obj


def _migrate_optimizer_state_to_device(opt: Any, device: Any, opt_name: str = "") -> None:
    """Ensure loaded optimizer state tensors live on the target device (required for AdamW8bit & fused AdamW)."""
    if torch is None or opt is None:
        return
    is_fused_or_bnb = ("8bit" in opt_name.lower()) or ("fused" in opt_name.lower())
    for st in opt.state.values():
        if not isinstance(st, dict):
            continue
        for k, v in list(st.items()):
            if isinstance(v, torch.Tensor):
                # Standard non-fused PyTorch AdamW keeps 0-D scalar `step` on CPU; AdamW8bit & fused AdamW need GPU
                if k == "step" and v.ndim == 0 and not is_fused_or_bnb:
                    st[k] = v.cpu()
                else:
                    st[k] = v.to(device)


def _discounted_returns(reward_scalar: float, length: int, gamma: float, device: torch.device) -> torch.Tensor:
    """Standard backward-discounted return vector of shape (length,): R_t = gamma^(L-1-t) * reward_scalar."""
    if length <= 0:
        return torch.empty(0, dtype=torch.float32, device=device)
    r = float(reward_scalar)
    exps = torch.arange(length - 1, -1, -1, dtype=torch.float32, device=device)
    return (float(gamma) ** exps) * r


class OnlineRLManager:
    """
    Manages Option 2 -> Option 3 autonomous DA/5-HT online RL, toggleable online NTP
    (external user observations only), 8-bit AdamW over split fp32 gated parameters,
    and separate atomic online-weight persistence + reset.
    """

    def __init__(
        self,
        *,
        outer: nn.Module,
        text_model: nn.Module,
        lm_head: nn.Module,
        slots: dict[int, Any],
        hidden_size: int,
        dev: torch.device,
        online_dir: Path,
        base_repo: str,
        checkpoint_repo: str,
        stream_idx: int = 0,
        config: Optional[OnlineRLConfig] = None,
    ) -> None:
        self.outer = outer
        self.text_model = text_model
        self.lm_head = lm_head
        self.slots = slots
        self.hidden_size = int(hidden_size)
        self.dev = dev
        self.online_dir = Path(online_dir)
        self.base_repo = base_repo
        self.checkpoint_repo = checkpoint_repo
        self.stream_idx = int(stream_idx)
        self.cfg = config or OnlineRLConfig()

        self.critic = OnlineValueHeads(self.hidden_size).to(dev)
        self.optimizer: Optional[torch.optim.Optimizer] = None
        self.optimizer_name: str = "uninitialized"
        self.critic_opt: Optional[torch.optim.Optimizer] = None
        self._trainable_params: list[nn.Parameter] = []

        # Homeostatic & telemetry state
        self.online_steps: int = 0
        self.unsaved_steps: int = 0
        self.weights_source: str = "original"  # "original" | "online"
        self.last_saved_at: Optional[float] = None
        self.surprise_ema: float = float(self.cfg.surprise_target)
        self.prev_user_ce_ema: float = float(self.cfg.surprise_target)
        self.w_da: float = float(self.cfg.da_ratio_override) if self.cfg.da_ratio_override is not None else 0.5
        self.w_5ht: float = float(1.0 - self.w_da)
        self.recent_tokens: deque[int] = deque(maxlen=512)
        # CPU-only cache of the previous turn per conversation_id for t+1 delayed evaluation (0 GPU VRAM)
        self._pending_lock = threading.Lock()
        self._pending_prev_turns: dict[str, dict[str, Any]] = {}
        self._deleted_convs: deque[str] = deque(maxlen=64)
        self.last_metrics: dict[str, Any] = {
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
            "open_mean": float(self.cfg.open_target),
            "habituation": 1.0,
            "da_lr_scale": 1.0,
            "protected_slots_mean": 0.0,
            "user_surprisal": 0.0,
            "update_elapsed_sec": 0.0,
        }

        self._rebuild_optimizers()

    def _active_layers(self) -> list[int]:
        return sorted(l for l, s in self.slots.items() if s.branch is not None)

    def _rebuild_optimizers(self) -> None:
        gated_params: list[nn.Parameter] = []
        dexat_params: list[nn.Parameter] = []
        for l in self._active_layers():
            br = self.slots[l].branch
            br.requires_grad_(True)
            gp, dp = br.online_trainable_parameters()
            gated_params.extend(gp)
            dexat_params.extend(dp)
            # Keep inference mode by default until an update runs
            br.eval()
        self._trainable_params = gated_params + dexat_params
        groups: list[dict[str, Any]] = []
        if gated_params:
            groups.append({"params": gated_params, "weight_decay": 0.0})
        if dexat_params:
            groups.append({"params": dexat_params, "weight_decay": 0.0})
        if groups:
            self.optimizer, self.optimizer_name = _build_8bit_adamw(
                groups, lr=self.cfg.online_lr, use_cuda=(self.dev.type == "cuda")
            )
        else:
            self.optimizer = None
            self.optimizer_name = "none"
        self.critic_opt = torch.optim.AdamW(
            self.critic.parameters(), lr=self.cfg.critic_lr, weight_decay=0.0
        )

    def get_state(self) -> dict[str, Any]:
        return {
            "config": {
                **self.cfg.to_dict(),
                "option3_enabled": self.cfg.rl_mode == "option3",
            },
            "telemetry": {
                "weights_source": self.weights_source,
                "online_dir": str(self.online_dir),
                "online_steps": self.online_steps,
                "unsaved_steps": self.unsaved_steps,
                "last_saved_at": self.last_saved_at,
                "optimizer": self.optimizer_name,
                "surprise_ema": round(self.surprise_ema, 6),
                "w_da": round(self.w_da, 4),
                "w_5ht": round(self.w_5ht, 4),
                "da_ratio_mode": "manual" if self.cfg.da_ratio_override is not None else "auto",
                **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in self.last_metrics.items()},
            },
        }

    def _compute_auto_homeostat_weights(self, surprise_ema: float) -> tuple[float, float]:
        stress = math.tanh(
            (float(surprise_ema) - self.cfg.surprise_target) / max(self.cfg.surprise_target * 0.5, 0.5)
        )
        w_5ht = float(max(0.15, min(0.85, 0.5 * (1.0 + stress))))
        return float(1.0 - w_5ht), w_5ht

    def _vocab_size(self) -> Optional[int]:
        w = getattr(self.lm_head, "weight", None)
        if w is not None and hasattr(w, "shape") and len(w.shape) >= 1:
            return int(w.shape[0])
        return None

    def _validate_prev_turn(self, entry: Any, max_len: int) -> Optional[dict[str, Any]]:
        if not isinstance(entry, dict):
            return None
        seq = entry.get("seq")
        if not isinstance(seq, list) or len(seq) < 4 or len(seq) > max_len:
            return None
        vocab_sz = self._vocab_size()
        clean_seq: list[int] = []
        for tok in seq:
            if isinstance(tok, bool) or not isinstance(tok, int):
                return None
            if tok < 0 or (vocab_sz is not None and tok >= vocab_sz):
                return None
            clean_seq.append(int(tok))
        try:
            u0, u1 = int(entry.get("u0", 0)), int(entry.get("u1", 0))
            a0, a1 = int(entry.get("a0", 0)), int(entry.get("a1", 0))
        except (TypeError, ValueError):
            return None
        n = len(clean_seq)
        if not (0 <= u0 <= u1 <= n and 0 <= a0 <= a1 <= n):
            return None
        ref_lp = entry.get("ref_lp")
        clean_ref: Optional[list[float]] = None
        if ref_lp is not None:
            if not isinstance(ref_lp, list) or len(ref_lp) != (a1 - a0):
                clean_ref = None
            else:
                try:
                    clean_ref = [float(x) for x in ref_lp]
                except (TypeError, ValueError):
                    clean_ref = None
        return {
            "seq": clean_seq,
            "u0": u0,
            "u1": u1,
            "a0": a0,
            "a1": a1,
            "ref_lp": clean_ref,
            "step_t": int(entry.get("step_t", 0)),
            "allow_ntp": bool(entry.get("allow_ntp", True)),
        }

    def clear_pending_turn(self, conv_id: Optional[str] = None, *, deleted: bool = False) -> None:
        with self._pending_lock:
            if conv_id is None:
                self._pending_prev_turns.clear()
            else:
                key = str(conv_id)
                self._pending_prev_turns.pop(key, None)
                if deleted:
                    self._deleted_convs.append(key)

    def update_config(self, updates: dict[str, Any]) -> dict[str, Any]:
        self.cfg = self.cfg.validated_update(updates)
        if self.cfg.da_ratio_override is not None:
            self.w_da = float(self.cfg.da_ratio_override)
            self.w_5ht = float(1.0 - self.w_da)
        else:
            self.w_da, self.w_5ht = self._compute_auto_homeostat_weights(self.surprise_ema)
        if self.optimizer is not None:
            for g in self.optimizer.param_groups:
                g["lr"] = self.cfg.online_lr
        if self.critic_opt is not None:
            for g in self.critic_opt.param_groups:
                g["lr"] = self.cfg.critic_lr
        return self.get_state()

    def _meta_path(self) -> Path:
        return self.online_dir / "online_meta.json"

    def _resolve_snapshot_dir(self, meta: dict[str, Any]) -> Path:
        snap = meta.get("snapshot_dir")
        if isinstance(snap, str) and snap and "/" not in snap and "\\" not in snap and snap not in (".", ".."):
            return self.online_dir / snap
        return self.online_dir

    def has_saved_online_weights(self) -> bool:
        meta_path = self._meta_path()
        if not meta_path.is_file():
            return False
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:
            return False
        if meta.get("base_repo") != self.base_repo or meta.get("checkpoint_repo") != self.checkpoint_repo:
            return False
        layers = self._active_layers()
        if meta.get("layers") != layers:
            return False
        snap_dir = self._resolve_snapshot_dir(meta)
        return all((snap_dir / f"layer{int(l):02d}_online.pt").is_file() for l in layers)

    @_NO_GRAD
    def try_load_online_weights(self, *, preserve_config: bool = False) -> bool:
        """Load saved online weights if valid; on any corruption/mismatch fall back cleanly to original weights."""
        if not self.has_saved_online_weights():
            self.weights_source = "original"
            return False
        try:
            meta = json.loads(self._meta_path().read_text(encoding="utf-8"))
            snap_dir = self._resolve_snapshot_dir(meta)
            layers = self._active_layers()
            # Pre-load & validate all layer files on CPU before mutating live GPU branches
            loaded_layers: dict[int, dict[str, Any]] = {}
            for l in layers:
                lp = snap_dir / f"layer{int(l):02d}_online.pt"
                d = torch.load(str(lp), map_location="cpu", weights_only=False)
                if not isinstance(d, dict) or "linear1.weight_gat" not in d or "linear2.weight_gat" not in d:
                    raise ValueError(f"Invalid online layer payload in {lp.name}")
                loaded_layers[l] = d
            rl_path = snap_dir / "rl_state.pt"
            rs = torch.load(str(rl_path), map_location="cpu", weights_only=False) if rl_path.is_file() else None
        except Exception as exc:
            logger.warning("Failed to read saved online weights from %s (%s); falling back to original weights", self.online_dir, exc)
            self.weights_source = "original"
            return False

        for l in layers:
            self.slots[l].branch.load_online_state_dict(loaded_layers[l], dev=self.dev)
        loaded_layers.clear()

        if isinstance(rs, dict):
            if "critic" in rs:
                try:
                    self.critic.load_state_dict(rs["critic"])
                except Exception as exc:
                    logger.warning("Could not restore online critic state (%s); starting fresh critic", exc)
            if (not preserve_config) and "config" in rs and isinstance(rs["config"], dict):
                try:
                    self.cfg = self.cfg.validated_update(rs["config"])
                except Exception:
                    pass
            if self.optimizer is not None and rs.get("optimizer") is not None:
                try:
                    self.optimizer.load_state_dict(rs["optimizer"])
                    _migrate_optimizer_state_to_device(self.optimizer, self.dev, self.optimizer_name)
                except Exception as exc:
                    logger.warning("Could not restore online optimizer state (%s); rebuilding fresh optimizer", exc)
                    self._rebuild_optimizers()
            if self.critic_opt is not None and rs.get("critic_opt") is not None:
                try:
                    self.critic_opt.load_state_dict(rs["critic_opt"])
                    _migrate_optimizer_state_to_device(self.critic_opt, self.dev, "AdamW")
                except Exception as exc:
                    logger.warning("Could not restore critic optimizer state (%s); clearing critic state", exc)
                    self.critic_opt.state.clear()
            self.online_steps = int(rs.get("online_steps", meta.get("online_steps", 0)))
            self.surprise_ema = float(rs.get("surprise_ema", self.cfg.surprise_target))
            self.prev_user_ce_ema = float(rs.get("prev_user_ce_ema", self.cfg.surprise_target))
            self.w_da = float(rs.get("w_da", 0.5))
            self.w_5ht = float(rs.get("w_5ht", 0.5))
            if isinstance(rs.get("last_metrics"), dict):
                self.last_metrics.update(rs["last_metrics"])
            if isinstance(rs.get("recent_tokens"), list):
                self.recent_tokens = deque((int(t) for t in rs["recent_tokens"][-512:]), maxlen=512)
            if isinstance(rs.get("pending_prev_turns"), dict):
                max_tok = max(64, int(self.cfg.max_update_tokens))
                validated_turns: dict[str, dict[str, Any]] = {}
                for k, v in list(rs["pending_prev_turns"].items())[-8:]:
                    clean_t = self._validate_prev_turn(v, max_tok)
                    if clean_t is not None:
                        validated_turns[str(k)] = clean_t
                with self._pending_lock:
                    self._pending_prev_turns = validated_turns
        else:
            self.online_steps = int(meta.get("online_steps", 0))
        if self.cfg.da_ratio_override is not None:
            self.w_da = float(self.cfg.da_ratio_override)
            self.w_5ht = float(1.0 - self.w_da)
        if self.optimizer is not None:
            for g in self.optimizer.param_groups:
                g["lr"] = self.cfg.online_lr
        if self.critic_opt is not None:
            for g in self.critic_opt.param_groups:
                g["lr"] = self.cfg.critic_lr
        self.unsaved_steps = 0
        self.weights_source = "online"
        self.last_saved_at = meta.get("saved_at")
        logger.info(
            "Loaded online weights from %s (%d steps, rl_mode=%s, ntp=%s)",
            snap_dir,
            self.online_steps,
            self.cfg.rl_mode,
            self.cfg.online_ntp_enabled,
        )
        return True

    def list_snapshots(self) -> list[dict[str, Any]]:
        """List valid versioned online snapshots available for inspection or rollback (newest first)."""
        if not self.online_dir.is_dir():
            return []
        active_snap = None
        meta_path = self._meta_path()
        if meta_path.is_file():
            try:
                active_snap = json.loads(meta_path.read_text(encoding="utf-8")).get("snapshot_dir")
            except Exception:
                active_snap = None
        layers = self._active_layers()
        out: list[dict[str, Any]] = []
        for child in self.online_dir.iterdir():
            if not (child.is_dir() and child.name.startswith("snap_")):
                continue
            if not all((child / f"layer{int(l):02d}_online.pt").is_file() for l in layers):
                continue
            smeta_path = child / "snap_meta.json"
            info: dict[str, Any] = {}
            if smeta_path.is_file():
                try:
                    info = json.loads(smeta_path.read_text(encoding="utf-8"))
                except Exception:
                    info = {}
            out.append(
                {
                    "snapshot_dir": child.name,
                    "online_steps": int(info.get("online_steps", 0)),
                    "saved_at": float(info.get("saved_at", child.stat().st_mtime)),
                    "rl_mode": str(info.get("rl_mode", self.cfg.rl_mode)),
                    "healthy": bool(info.get("healthy", True)),
                    "tag": str(info.get("tag", "auto")),
                    "active": child.name == active_snap,
                }
            )
        out.sort(key=lambda x: (x["saved_at"], x["snapshot_dir"]), reverse=True)
        return out

    def _mark_snapshot_unhealthy(self, snap_name: str) -> None:
        smeta_path = self.online_dir / snap_name / "snap_meta.json"
        if not smeta_path.is_file():
            return
        try:
            info = json.loads(smeta_path.read_text(encoding="utf-8"))
            info["healthy"] = False
            info["invalidated_at"] = time.time()
            _atomic_json_write(info, smeta_path)
        except Exception:
            pass

    @_NO_GRAD
    def rollback_to_snapshot(
        self,
        snap_name: Optional[str] = None,
        *,
        preserve_config: bool = True,
        mark_active_unhealthy: bool = True,
    ) -> dict[str, Any]:
        """Atomically roll back live online weights & RL state to a previous verified snapshot."""
        snaps = self.list_snapshots()
        if not snaps:
            raise RuntimeError("No saved online snapshots available to roll back to.")
        active_snap = next((s for s in snaps if s["active"]), None)
        target: Optional[dict[str, Any]] = None
        if snap_name:
            for s in snaps:
                if s["snapshot_dir"] == snap_name:
                    target = s
                    break
            if target is None:
                raise ValueError(f"Snapshot not found or incomplete: {snap_name}")
        else:
            # If live weights have unsaved drifted steps ahead of a healthy active snapshot, restore that active healthy snapshot directly.
            if active_snap is not None and active_snap["healthy"] and self.unsaved_steps > 0:
                target = active_snap
            else:
                cur_step = active_snap["online_steps"] if active_snap is not None else self.online_steps
                older_healthy = [
                    s for s in snaps
                    if (not s["active"]) and s["healthy"] and int(s["online_steps"]) <= int(cur_step)
                ]
                any_healthy = [s for s in snaps if s["healthy"] and not s["active"]]
                active_healthy = [s for s in snaps if s["healthy"]]
                target = (older_healthy or any_healthy or active_healthy or snaps)[0]

        snap_dir_name = target["snapshot_dir"]
        snap_dir = self.online_dir / snap_dir_name
        layers = self._active_layers()
        # Validate ALL layer payloads on CPU BEFORE mutating online_meta.json or GPU state
        for l in layers:
            lp = snap_dir / f"layer{int(l):02d}_online.pt"
            if not lp.is_file():
                raise RuntimeError(f"Target snapshot {snap_dir_name} is missing {lp.name}")
            d = torch.load(str(lp), map_location="cpu", weights_only=False)
            if not isinstance(d, dict) or "linear1.weight_gat" not in d or "linear2.weight_gat" not in d:
                raise RuntimeError(f"Target snapshot {snap_dir_name} has corrupt payload in {lp.name}")
            del d

        # Prevent rollback ping-pong: mark the failed active snapshot unhealthy if rolling back away from it
        if mark_active_unhealthy and active_snap is not None and active_snap["snapshot_dir"] != snap_dir_name:
            self._mark_snapshot_unhealthy(active_snap["snapshot_dir"])

        meta = {
            "format": "sixeyes-online-v2",
            "snapshot_dir": snap_dir_name,
            "base_repo": self.base_repo,
            "checkpoint_repo": self.checkpoint_repo,
            "layers": layers,
            "stream_idx": self.stream_idx,
            "online_steps": int(target["online_steps"]),
            "rl_mode": self.cfg.rl_mode if preserve_config else target["rl_mode"],
            "online_ntp_enabled": self.cfg.online_ntp_enabled,
            "saved_at": float(target["saved_at"]),
            "rolled_back_at": time.time(),
            "healthy": bool(target["healthy"]),
            "tag": target.get("tag", "rollback"),
        }
        _atomic_json_write(meta, self._meta_path())
        if not self.try_load_online_weights(preserve_config=preserve_config):
            raise RuntimeError(f"Failed to reload snapshot {snap_dir_name}")
        self.clear_pending_turn(None)
        logger.warning("Rolled back online weights to snapshot %s (step=%d)", snap_dir_name, self.online_steps)
        return {
            "snapshot_dir": snap_dir_name,
            "online_steps": self.online_steps,
            "online": self.get_state(),
        }

    @_NO_GRAD
    def save_online_weights(self, *, tag: str = "auto", healthy: Optional[bool] = None) -> dict[str, Any]:
        """Atomically save mutable online weights + RL state into a versioned snapshot subdir (original checkpoint untouched)."""
        t0 = time.time()
        self.online_dir.mkdir(parents=True, exist_ok=True)
        # Only explicitly verified saves (watchdog/manual) default to healthy=True; periodic auto-saves default False
        is_healthy = bool(healthy) if healthy is not None else (str(tag) in ("watchdog_healthy", "watchdog_baseline", "manual"))
        snap_name = f"snap_{int(self.online_steps):06d}_{int(t0 * 1000)}"
        snap_dir = self.online_dir / snap_name
        snap_dir.mkdir(parents=True, exist_ok=True)
        layers = self._active_layers()
        for l in layers:
            d = self.slots[l].branch.online_state_dict()
            _atomic_torch_save(d, snap_dir / f"layer{int(l):02d}_online.pt")
            del d

        with self._pending_lock:
            pending_snap = dict(list(self._pending_prev_turns.items())[-8:])
        rl_state = {
            "critic": {k: v.detach().cpu() for k, v in self.critic.state_dict().items()},
            "optimizer": _move_state_tree(self.optimizer.state_dict(), "cpu") if self.optimizer is not None else None,
            "critic_opt": _move_state_tree(self.critic_opt.state_dict(), "cpu") if self.critic_opt is not None else None,
            "config": self.cfg.to_dict(),
            "online_steps": int(self.online_steps),
            "surprise_ema": float(self.surprise_ema),
            "prev_user_ce_ema": float(self.prev_user_ce_ema),
            "w_da": float(self.w_da),
            "w_5ht": float(self.w_5ht),
            "last_metrics": dict(self.last_metrics),
            "recent_tokens": list(self.recent_tokens),
            "pending_prev_turns": pending_snap,
        }
        _atomic_torch_save(rl_state, snap_dir / "rl_state.pt")

        now = time.time()
        snap_meta = {
            "snapshot_dir": snap_name,
            "online_steps": int(self.online_steps),
            "rl_mode": self.cfg.rl_mode,
            "saved_at": now,
            "healthy": is_healthy,
            "tag": str(tag or "auto"),
        }
        _atomic_json_write(snap_meta, snap_dir / "snap_meta.json")
        meta = {
            "format": "sixeyes-online-v2",
            "snapshot_dir": snap_name,
            "base_repo": self.base_repo,
            "checkpoint_repo": self.checkpoint_repo,
            "layers": layers,
            "stream_idx": self.stream_idx,
            "online_steps": int(self.online_steps),
            "rl_mode": self.cfg.rl_mode,
            "online_ntp_enabled": self.cfg.online_ntp_enabled,
            "saved_at": now,
            "elapsed_sec": round(now - t0, 2),
            "healthy": is_healthy,
            "tag": str(tag or "auto"),
        }
        # Commit new snapshot atomically via online_meta.json, then retain up to keep_rollback_snapshots valid snapshots
        # PLUS always pin the newest verified healthy snapshot so periodic auto-saves cannot evict it!
        _atomic_json_write(meta, self._meta_path())
        keep_n = max(1, int(self.cfg.keep_rollback_snapshots))
        valid_snaps = self.list_snapshots()
        keep_names = {snap_name}
        for s in valid_snaps:
            if len(keep_names) >= keep_n:
                break
            keep_names.add(s["snapshot_dir"])
        for s in valid_snaps:
            if s["healthy"]:
                keep_names.add(s["snapshot_dir"])
                break
        for child in list(self.online_dir.iterdir()):
            if child.name == "online_meta.json" or child.name in keep_names:
                continue
            try:
                if child.is_dir() and child.name.startswith("snap_"):
                    shutil.rmtree(child, ignore_errors=True)
                elif child.is_file() and (child.name.endswith("_online.pt") or child.name == "rl_state.pt"):
                    child.unlink(missing_ok=True)
            except OSError:
                pass
        self.unsaved_steps = 0
        self.last_saved_at = now
        self.weights_source = "online"
        logger.info("Saved online weights to %s in %.2fs (step=%d, tag=%s, healthy=%s)", snap_dir, now - t0, self.online_steps, tag, is_healthy)
        return self.get_state()

    @_NO_GRAD
    def reset_to_original(self, manifest_dir: Path, manifest_layers: dict[str, Any]) -> dict[str, Any]:
        """Validate & reload original checkpoint first, then remove saved online weights."""
        layers = self._active_layers()
        layer_paths: list[tuple[int, Path]] = []
        for l in layers:
            entry = manifest_layers.get(str(l))
            if entry is None:
                continue
            lp = manifest_dir / entry["file"]
            if not lp.is_file():
                raise FileNotFoundError(f"Original checkpoint missing layer file: {lp}")
            layer_paths.append((l, lp))

        # Reload every active layer from read-only original checkpoint BEFORE deleting online_dir
        for l, lp in layer_paths:
            ck = torch.load(str(lp), map_location="cpu", weights_only=True)
            self.slots[l].branch.reload_from_original_checkpoint(ck, stream_idx=self.stream_idx, dev=self.dev)
            del ck

        if self.online_dir.exists():
            shutil.rmtree(self.online_dir)

        self.critic = OnlineValueHeads(self.hidden_size).to(self.dev)
        self._rebuild_optimizers()
        self.online_steps = 0
        self.unsaved_steps = 0
        self.weights_source = "original"
        self.last_saved_at = None
        self.surprise_ema = float(self.cfg.surprise_target)
        self.prev_user_ce_ema = float(self.cfg.surprise_target)
        self.w_da = float(self.cfg.da_ratio_override) if self.cfg.da_ratio_override is not None else 0.5
        self.w_5ht = float(1.0 - self.w_da)
        self.recent_tokens.clear()
        with self._pending_lock:
            self._pending_prev_turns.clear()
            self._deleted_convs.clear()
        self.last_metrics = {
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
            "open_mean": float(self.cfg.open_target),
            "habituation": 1.0,
            "da_lr_scale": 1.0,
            "protected_slots_mean": 0.0,
            "user_surprisal": 0.0,
            "update_elapsed_sec": 0.0,
        }
        if self.dev.type == "cuda":
            torch.cuda.empty_cache()
        logger.info("Reset online weights back to original checkpoint (%s)", manifest_dir)
        return self.get_state()

    def _update_option3_slot_protection(
        self,
        r_5ht: float,
        v_5ht_mean: float,
        prev_used: Optional[dict[int, torch.Tensor]] = None,
        *,
        w_5ht: float = 0.5,
        decay: float = 0.98,
        build_mask: bool = True,
        r_ext: Optional[float] = None,
    ) -> float:
        """Option 3: update per-slot consolidation EMA using single-step firing delta & optionally build protection masks."""
        max_prot = max(0, int(self.cfg.max_protected_slots))
        if max_prot == 0:
            if build_mask:
                for l in self._active_layers():
                    self.slots[l].branch.__dict__["_protect_slots_mask"] = None
            return 0.0
        # Weight 5-HT consolidation bonus by 2*w_5ht (1.0x at balanced 0.5, 0.0x when manual DA=100%/5-HT=0%)
        ht_scale = max(0.0, min(2.0, 2.0 * float(w_5ht)))
        ext_gate = 1.0
        if r_ext is not None and self.cfg.extrinsic_slot_gate:
            # Only verified positive-r_ext trajectories consolidate into protected slots
            ext_gate = max(0.0, min(1.0, float(r_ext)))
        bonus = float(r_5ht) * ht_scale * ext_gate * (0.5 + 0.5 / (1.0 + math.exp(-max(-10.0, min(10.0, v_5ht_mean)))))
        total_prot = 0.0
        n_layers = 0
        with torch.no_grad():
            for l in self._active_layers():
                br = self.slots[l].branch
                score = br.slot_protect_score  # (1, Gg, K) fp16
                K = score.size(-1)
                k_cap = min(max_prot, max(0, K - 64))
                if k_cap <= 0:
                    if build_mask:
                        br.__dict__["_protect_slots_mask"] = None
                    continue
                occ = torch.arange(K, device=score.device)[None, None, :] < br.gates1_fill.long()[:, :, None]
                if prev_used is not None and l in prev_used and prev_used[l].shape == br.used1.shape:
                    fired = (br.used1 > prev_used[l]) & occ
                else:
                    fired = (br.used1 > 0) & occ
                s_f = score.float() * float(decay)
                if bonus > 0.0:
                    s_f = torch.where(fired, (s_f + bonus).clamp(max=10.0), s_f)
                s_f = torch.where(occ, s_f, 0.0)
                score.copy_(s_f.to(score.dtype))

                if build_mask:
                    top_vals, top_idx = torch.topk(s_f, k=k_cap, dim=-1)
                    prot = torch.zeros_like(occ, dtype=torch.bool)
                    prot.scatter_(-1, top_idx, top_vals > 0.1)
                    prot &= occ
                    br.__dict__["_protect_slots_mask"] = prot
                    total_prot += float(prot.float().sum(dim=-1).mean().item())
                    n_layers += 1
        return total_prot / max(n_layers, 1)

    def _compute_rl_losses(
        self,
        *,
        a_nll: torch.Tensor,
        a_hs: torch.Tensor,
        ref_lp_t: Optional[torch.Tensor],
        r_da: float,
        r_5ht: float,
        w_da: float,
        w_5ht: float,
        loss_scale: float = 1.0,
        update_critic: bool = True,
        r_ext: Optional[float] = None,
        baseline_scale_da: float = 1.0,
        baseline_scale_5ht: float = 1.0,
    ) -> tuple[torch.Tensor, torch.Tensor, float, float]:
        """Compute Option 2 or Option 3 RL policy-gradient + KL anchor + optional critic MSE losses."""
        a_len = a_nll.numel()
        zero = torch.zeros((), dtype=torch.float32, device=self.dev)
        if a_len == 0:
            return zero, zero, 1.0, 0.0

        if update_critic:
            v_da_pred, v_5ht_pred = self.critic(a_hs.detach())
        else:
            with torch.no_grad():
                v_da_pred, v_5ht_pred = self.critic(a_hs.detach())
        logp_asst = -a_nll  # log p(a_t | s_t)
        da_lr_scale = 1.0
        v_5ht_mean = 0.0
        loss_critic = zero

        if self.cfg.rl_mode == "option3":
            ret_da = _discounted_returns(r_da, a_len, self.cfg.gamma_da, self.dev)
            ret_5ht = _discounted_returns(r_5ht, a_len, self.cfg.gamma_5ht, self.dev)
            adv_da = ret_da - float(baseline_scale_da) * v_da_pred.detach()
            adv_5ht = ret_5ht - float(baseline_scale_5ht) * v_5ht_pred.detach()
            adv_int = w_da * adv_da + w_5ht * adv_5ht
            if update_critic:
                loss_critic = 0.5 * (
                    F.mse_loss(v_da_pred, ret_da) + F.mse_loss(v_5ht_pred, ret_5ht)
                )
            mean_td_da = float(adv_da.mean().item())
            # Weight DA LR modulation by 2*w_da (1.0x at balanced 0.5, strictly 1.0 when manual DA=0%)
            da_mod = max(0.0, min(2.0, 2.0 * float(w_da)))
            da_lr_scale = float(
                max(self.cfg.da_lr_min_scale, min(self.cfg.da_lr_max_scale, 1.0 + 0.5 * da_mod * mean_td_da))
            )
            v_5ht_mean = float(v_5ht_pred.detach().mean().item())
        else:
            # Option 2: single combined homeostatic value head (v_da)
            r_int = w_da * r_da + w_5ht * r_5ht
            ret_int = _discounted_returns(r_int, a_len, 0.95, self.dev)
            b_scale = float(w_da * baseline_scale_da + w_5ht * baseline_scale_5ht)
            adv_int = ret_int - b_scale * v_da_pred.detach()
            if update_critic:
                loss_critic = 0.5 * F.mse_loss(v_da_pred, ret_int)

        # Scale intrinsic advantage by intrinsic_cap independently of extrinsic_weight so intrinsic_cap=0
        # never zeroes out verifiable extrinsic RL gradients.
        adv_scaled = adv_int.clamp(-2.0, 2.0) * float(self.cfg.intrinsic_cap)

        # Optional extrinsic verifier shaping (autonomous research mode): blends verifiable outcome r_ext in [-1, 1]
        # with near-uniform gamma=0.995 so VERDICT & DIRECT_RESULT tokens receive full credit without tail attenuation.
        if r_ext is not None and float(self.cfg.extrinsic_weight) > 0.0:
            r_ext_clamped = max(-1.0, min(1.0, float(r_ext)))
            ret_ext = _discounted_returns(r_ext_clamped, a_len, 0.995, self.dev)
            adv_scaled = (adv_scaled + float(self.cfg.extrinsic_weight) * ret_ext).clamp(-2.5, 2.5)

        # Trust-region KL anchor against pre-update generation logprobs (ignore forced NaN tokens)
        if ref_lp_t is not None and ref_lp_t.numel() == a_len:
            finite_mask = torch.isfinite(ref_lp_t)
            if finite_mask.any():
                kl_pen = (logp_asst[finite_mask] - ref_lp_t[finite_mask]).pow(2).mean()
                pg_term = -(adv_scaled.detach()[finite_mask] * logp_asst[finite_mask]).mean()
            else:
                kl_pen = zero
                pg_term = zero
        else:
            kl_pen = zero
            pg_term = -(adv_scaled.detach() * logp_asst).mean()

        if pg_term.requires_grad or kl_pen.requires_grad:
            loss_rl = float(loss_scale) * (pg_term + float(self.cfg.kl_anchor_weight) * kl_pen)
        else:
            loss_rl = zero
        if update_critic and loss_critic.requires_grad:
            loss_critic = float(loss_scale) * loss_critic
        return loss_rl, loss_critic, da_lr_scale, v_5ht_mean

    def run_turn_update(
        self,
        *,
        full_ids: list[int],
        user_span: tuple[int, int],
        asst_span: tuple[int, int],
        ref_asst_logprobs: Optional[list[float]] = None,
        conv_id: str = "default",
        r_ext: Optional[float] = None,
        skip_ntp: bool = False,
        consolidate_slots: bool = True,
    ) -> Optional[dict[str, Any]]:
        """
        Execute one online update pass after a completed chat turn, plus t+1 delayed evaluation
        of the prior turn's chat trajectory and incoming information inside the same conversation.
        - Unified DA/5-HT signal (r_int = w_da * r_da + w_5ht * r_5ht) drives RL, Signal-Gated NTP,
          and Option 3 slot protection in lockstep.
        - Optional extrinsic verifier score `r_ext` in [-1, 1] shapes RL advantage and Option 3 slot
          consolidation toward verified, coherent direct outputs without corrupting intrinsic critics.
        - Online NTP operates strictly on incoming external user tokens (`user_span`) unless `skip_ntp=True`.
        - Set `consolidate_slots=False` on intermediate unverified action turns so Option 3 slot protection
          defers consolidation until Pass B evaluates the verified outcome.
        """
        do_rl = self.cfg.rl_mode in ("option2", "option3")
        do_ntp = bool((not skip_ntp) and self.cfg.online_ntp_enabled and self.cfg.ntp_loss_weight > 0.0)
        r_ext_val: Optional[float] = None
        if r_ext is not None:
            fv = float(r_ext)
            if math.isfinite(fv):
                r_ext_val = max(-1.0, min(1.0, fv))
        if not do_rl and not do_ntp:
            return None
        if self.optimizer is None or len(full_ids) < 4:
            return None

        conv_key = str(conv_id or "default")
        t0 = time.time()
        # Window selection balancing external user_span (Online NTP) AND the tail of asst_span (visible answer):
        # 1. Trim old conversation history before user_span first (keeping up to 32 tokens of pre-user context).
        # 2. When both do_ntp and do_rl are active and user+asst > max_len, keep the tail of the sequence
        #    so the visible verified answer tokens are ALWAYS inside asst_span, while preserving at least
        #    a substantial prefix of user_span if possible; if user_span alone would crowd out >50% of the window,
        #    anchor from the end of full_ids so the verified answer is never dropped!
        max_len = max(64, int(self.cfg.max_update_tokens))
        n_full = len(full_ids)
        u_orig0, u_orig1 = max(0, user_span[0]), min(n_full, user_span[1])
        a_orig0, a_orig1 = max(0, asst_span[0]), min(n_full, asst_span[1])
        if n_full <= max_len:
            win_start, win_end = 0, n_full
        elif do_ntp and u_orig1 > u_orig0:
            if do_rl and a_orig1 > a_orig0:
                # Guarantee visible answer tail is kept (never truncate away VERDICT/DIRECT_RESULT under <think>)
                win_end = n_full
                win_start = max(0, win_end - max_len)
                if win_start > u_orig0 and (u_orig1 - win_start) < min(64, u_orig1 - u_orig0):
                    # Assistant reply alone exceeded max_len; keep >=128 tokens of user evidence + answer tail
                    win_start = max(0, u_orig1 - min(192, u_orig1 - u_orig0))
                    win_end = min(n_full, win_start + max_len)
            else:
                pref_ctx = min(64, u_orig0)
                win_start = max(0, u_orig0 - pref_ctx)
                if (n_full - win_start) > max_len:
                    if (u_orig1 - win_start) <= (max_len - 32):
                        win_end = win_start + max_len
                    else:
                        win_start = max(0, u_orig1 - (max_len // 2))
                        win_end = min(n_full, win_start + max_len)
                else:
                    win_end = n_full
                    win_start = max(0, win_end - max_len)
        else:
            win_end = n_full
            win_start = max(0, n_full - max_len)

        seq = full_ids[win_start:win_end]
        u0, u1 = max(1, u_orig0 - win_start), max(1, min(len(seq), u_orig1 - win_start))
        a0, a1 = max(1, a_orig0 - win_start), max(1, min(len(seq), a_orig1 - win_start))
        has_user = do_ntp and (u1 > u0)
        has_asst = do_rl and (a1 > a0)
        if not has_user and not has_asst:
            return None

        # Exact alignment of pre-update reference logprobs for KL anchor on kept assistant tokens
        ref_lp_list: Optional[list[float]] = None
        ref_lp_t: Optional[torch.Tensor] = None
        if a1 > a0 and ref_asst_logprobs:
            drop_left = max(0, (win_start + a0) - a_orig0)
            kept_a_len = a1 - a0
            if kept_a_len > 0 and (drop_left + kept_a_len) <= len(ref_asst_logprobs):
                slice_lp = ref_asst_logprobs[drop_left : drop_left + kept_a_len]
                if len(slice_lp) == kept_a_len:
                    ref_lp_list = [float(x) for x in slice_lp]
                    if has_asst:
                        ref_lp_t = torch.tensor(ref_lp_list, dtype=torch.float32, device=self.dev)

        layers = self._active_layers()
        step_idx = self.online_steps
        use_ckpt = self.dev.type == "cuda" and hasattr(self.outer, "gradient_checkpointing_enable")
        step_ok = False
        inp = torch.tensor([seq[:-1]], dtype=torch.long, device=self.dev)  # (1, T)
        tgt = torch.tensor(seq[1:], dtype=torch.long, device=self.dev)  # (T,)
        T = inp.size(1)

        try:
            # Snapshot used1 before step so Option 3 slot protection credits exact single-step firing (no double-counting)
            prev_used: Optional[dict[int, torch.Tensor]] = (
                {l: self.slots[l].branch.used1.clone() for l in layers} if self.cfg.rl_mode == "option3" else None
            )
            # Switch branches into checkpoint-safe 1-stream training mode
            for l in layers:
                br = self.slots[l].branch
                br.clear_eval_caches()
                br.requires_grad_(True)
                br.train()
                br.state_rows = [0]
                br.ckpt_mode = use_ckpt
                br.step_id = ("online", step_idx)
                br.nmda_live = False
                br.linear1.collect_open = True
                br.linear1.open_stats = None
                self.slots[l].detach_input = (l <= layers[0])

            if use_ckpt:
                self.outer.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
                for li, layer_mod in enumerate(self.text_model.layers):
                    layer_mod.gradient_checkpointing = (li >= layers[0])
                if (
                    getattr(self.outer, "_require_grads_hooks", None)
                    or hasattr(self.outer, "_require_grads_hook")
                ) and hasattr(self.outer, "disable_input_require_grads"):
                    self.outer.disable_input_require_grads()
            self.outer.train(True)

            out = self.text_model(input_ids=inp, use_cache=False)
            hs = out.last_hidden_state[0]  # (T, hidden)

            # Chunked per-token NLL / log-prob calculation (tiny VRAM: <= 256 tokens at a time)
            nll_chunks: list[torch.Tensor] = []
            chunk_sz = 256
            for i0 in range(0, T, chunk_sz):
                i1 = min(i0 + chunk_sz, T)
                logits_c = self.lm_head(hs[i0:i1]).float()
                nll_chunks.append(F.cross_entropy(logits_c, tgt[i0:i1], reduction="none"))
                del logits_c
            nll = torch.cat(nll_chunks, dim=0)  # (T,)

            # Read passive native SixEyes gate-open telemetry across all 32 layers
            open_vals: list[float] = []
            for l in layers:
                br = self.slots[l].branch
                st = br.linear1.open_stats
                if st is not None and float(st[1]) > 0:
                    open_vals.append(float(st[0] / st[1]))
            open_mean = sum(open_vals) / len(open_vals) if open_vals else float(self.cfg.open_target)

            # ---- 1. Measure external user surprisal & compression progress (skip internal scaffold prompts) ----
            u_nll: Optional[torch.Tensor] = None
            user_surprisal = 0.0
            lp_progress = 0.0
            if (not skip_ntp) and u1 > u0:
                u_nll_cand = nll[max(0, u0 - 1) : min(T, u1 - 1)]
                if u_nll_cand.numel() > 0:
                    u_nll = u_nll_cand
                    user_surprisal = float(u_nll.detach().mean().item())
                    if u_nll.numel() >= 4:
                        mid = u_nll.numel() // 2
                        early_s = float(u_nll[:mid].detach().mean().item())
                        late_s = float(u_nll[mid:].detach().mean().item())
                        lp_progress = max(0.0, early_s - late_s)
                    else:
                        lp_progress = max(0.0, self.prev_user_ce_ema - user_surprisal)

            # ---- 2. Compute unified DA / 5-HT signals & balance (shared by RL, Signal-Gated NTP, and t+1 eval) ----
            asst_tok_ids = seq[a0:a1] if a1 > a0 else []
            user_tok_ids = seq[u0:u1] if u1 > u0 else []
            a_nll_full = nll[max(0, a0 - 1) : min(T, a1 - 1)] if a1 > a0 else nll[:0]
            asst_surprisal = float(a_nll_full.detach().mean().item()) if a_nll_full.numel() > 0 else 0.0
            cur_surprise = user_surprisal if user_surprisal > 0.0 else asst_surprisal

            # Habituation prevents repetition loops (uses user tokens in pure-NTP mode, assistant tokens when RL is on)
            hab_toks = asst_tok_ids if (has_asst and len(asst_tok_ids) >= 4) else user_tok_ids
            hab = _compute_habituation(hab_toks, self.recent_tokens)

            # Serotonin: inverted-U around healthy open_target * habituation
            z_open = (open_mean - self.cfg.open_target) / max(self.cfg.open_sigma, 1.0)
            resonance = math.exp(-0.5 * z_open * z_open)
            r_5ht = float(max(0.0, min(1.0, hab * resonance)))

            # Dopamine: learnable novelty (surprise + gate novelty gated by compression progress & habituation)
            surp_nov = max(0.0, min(1.0, (cur_surprise - 0.5) / 4.0))
            gate_nov = max(0.0, min(1.0, (self.cfg.open_target - open_mean) / max(self.cfg.open_target, 1.0)))
            novelty = 0.7 * surp_nov + 0.3 * gate_nov
            lp_gate = max(0.15, min(1.0, 0.25 + 0.75 * math.tanh(lp_progress)))
            r_da = float(max(0.0, min(1.0, novelty * lp_gate * hab)))

            # DA / 5-HT balance: Auto Homeostat around surprise_target OR manual DA ratio override
            d_ema = float(self.cfg.homeostat_ema_decay)
            new_surprise_ema = d_ema * self.surprise_ema + (1.0 - d_ema) * cur_surprise
            if self.cfg.da_ratio_override is not None:
                new_w_da = float(self.cfg.da_ratio_override)
                new_w_5ht = float(1.0 - new_w_da)
            else:
                new_w_da, new_w_5ht = self._compute_auto_homeostat_weights(new_surprise_ema)

            r_int = float(max(0.0, min(1.0, new_w_da * r_da + new_w_5ht * r_5ht)))
            ntp_gate = r_int if self.cfg.ntp_signal_gated else 1.0

            # ---- 3. Online NTP loss (strictly external user observations, gated by unified DA/5-HT signal) ----
            loss_ntp = torch.zeros((), dtype=torch.float32, device=self.dev)
            eff_ntp_mult = float(self.cfg.ntp_loss_weight) * float(ntp_gate)
            ntp_active_grad = has_user and u_nll is not None and u_nll.numel() > 0 and eff_ntp_mult > 1e-8
            if ntp_active_grad:
                # When RL is also active, eff_ntp_mult sets relative NTP-vs-RL weight.
                # In pure NTP mode (not has_asst), keep u_nll.mean() unscaled and modulate LR directly by ntp_gate
                # so clip_grad_norm_ and AdamW scale-invariance cannot cancel the signal gate!
                loss_ntp = (eff_ntp_mult * u_nll.mean()) if has_asst else u_nll.mean()

            # ---- 4. Immediate Turn RL loss (Option 2 / Option 3) ----
            loss_rl = torch.zeros((), dtype=torch.float32, device=self.dev)
            loss_critic = torch.zeros((), dtype=torch.float32, device=self.dev)
            da_lr_scale = 1.0
            v_5ht_mean = 0.0
            a_hs: Optional[torch.Tensor] = None
            if has_asst and a_nll_full.numel() > 0:
                a_hs = hs[max(0, a0 - 1) : min(T, a1 - 1)]
                loss_rl, loss_critic, da_lr_scale, v_5ht_mean = self._compute_rl_losses(
                    a_nll=a_nll_full,
                    a_hs=a_hs,
                    ref_lp_t=ref_lp_t,
                    r_da=r_da,
                    r_5ht=r_5ht,
                    w_da=new_w_da,
                    w_5ht=new_w_5ht,
                    loss_scale=1.0,
                    update_critic=True,
                    r_ext=r_ext_val,
                )

            model_has_grad = bool(loss_rl.requires_grad or loss_ntp.requires_grad)
            critic_has_grad = bool(loss_critic.requires_grad)
            total_loss = loss_rl + loss_critic + loss_ntp
            if not model_has_grad and not critic_has_grad:
                return None

            # Effective LR: modulate by ntp_gate when only NTP is driving model grads (prevents Adam scale invariance)
            lr_mult = da_lr_scale if loss_rl.requires_grad else float(ntp_gate)
            eff_lr = float(self.cfg.online_lr) * lr_mult

            self.optimizer.zero_grad(set_to_none=True)
            self.critic_opt.zero_grad(set_to_none=True)
            total_loss.backward()

            if self.cfg.grad_clip and self.cfg.grad_clip > 0:
                if model_has_grad:
                    torch.nn.utils.clip_grad_norm_(self._trainable_params, self.cfg.grad_clip)
                if critic_has_grad:
                    torch.nn.utils.clip_grad_norm_(self.critic.parameters(), self.cfg.grad_clip)

            prot_mean = 0.0
            if model_has_grad and eff_lr > 1e-12:
                for g in self.optimizer.param_groups:
                    g["lr"] = eff_lr
                self.optimizer.step()
                self.optimizer.zero_grad(set_to_none=True)
                # Invalidate eval caches (SplitOnlineLinear2._w2_gat_t_cache since AdamW8bit doesn't bump _version)
                # and commit checkpointed gate/NMDA updates before Option 3 slot protection + NMDA step + depreciate
                for l in layers:
                    br = self.slots[l].branch
                    br.clear_eval_caches()
                    br.commit_ckpt_step()

                if self.cfg.rl_mode == "option3" and consolidate_slots:
                    prot_mean = self._update_option3_slot_protection(
                        r_5ht,
                        v_5ht_mean,
                        prev_used=prev_used,
                        w_5ht=new_w_5ht,
                        decay=0.98,
                        build_mask=True,
                        r_ext=r_ext_val,
                    )
                else:
                    for l in layers:
                        self.slots[l].branch.__dict__["_protect_slots_mask"] = None

                for l in layers:
                    br = self.slots[l].branch
                    br.nmda_step(eff_lr)
                    br.update_gates()
                    br.__dict__["_protect_slots_mask"] = None
            else:
                # Model graph was NOT backpropagated (e.g., critic-only step on all-NaN forced </think> tokens):
                # MUST call clear_ckpt_stage() so GateSortCache._in_flight resets cleanly and never clones 22.5 GB!
                self.optimizer.zero_grad(set_to_none=True)
                for l in layers:
                    br = self.slots[l].branch
                    br.clear_ckpt_stage()
                    br.nmda_w1.grad = None
                    br._w1_mask = None
                    br.__dict__["_protect_slots_mask"] = None

            if critic_has_grad:
                self.critic_opt.step()
                self.critic_opt.zero_grad(set_to_none=True)

            # Reported NTP loss reflects effective weighted loss even in pure-NTP LR-modulated mode
            loss_ntp_val = float(eff_ntp_mult * u_nll.detach().mean().item()) if ntp_active_grad else 0.0
            loss_rl_val = float(loss_rl.detach().item())
            loss_critic_val = float(loss_critic.detach().item())

            # Drop Turn t+1 graph tensors & prev_used (~403 MB) BEFORE Pass B allocates its own tensors
            del out, hs, a_hs, nll, nll_chunks, u_nll, a_nll_full, inp, tgt
            del total_loss, loss_rl, loss_critic, loss_ntp
            prev_used = None

            step_ok = True
            self.online_steps += 1
            self.unsaved_steps += 1
            self.weights_source = "online"
            self.surprise_ema = new_surprise_ema
            self.w_5ht = new_w_5ht
            self.w_da = new_w_da
            if user_surprisal > 0.0:
                self.prev_user_ce_ema = 0.9 * self.prev_user_ce_ema + 0.1 * user_surprisal
            if hab_toks:
                self.recent_tokens.extend(hab_toks[-128:])

            # ---- 5. Cross-turn t+1 delayed evaluation of Turn t's chat (A_t) AND info (U_t) ----
            # Exception-isolated from Pass A so a Pass B OOM/error never corrupts Pass A bookkeeping or traps stale state.
            t1_eval_ran = False
            t1_rl_val = 0.0
            t1_ntp_val = 0.0
            with self._pending_lock:
                raw_prev = self._pending_prev_turns.get(conv_key)
            prev_turn = self._validate_prev_turn(raw_prev, max_len) if raw_prev is not None else None
            ct_w = float(self.cfg.cross_turn_weight)
            if prev_turn is not None and ct_w > 0.0 and (do_rl or do_ntp):
                p_seq = prev_turn["seq"]
                pu0, pu1 = prev_turn["u0"], prev_turn["u1"]
                pa0, pa1 = prev_turn["a0"], prev_turn["a1"]
                p_ref_lp = prev_turn["ref_lp"]
                p_has_user = (
                    bool(self.cfg.online_ntp_enabled and self.cfg.ntp_loss_weight > 0.0)
                    and bool(prev_turn.get("allow_ntp", True))
                    and (pu1 > pu0)
                    and (pu1 <= len(p_seq))
                    and eff_ntp_mult > 1e-8
                )
                p_has_asst = do_rl and (pa1 > pa0) and (pa1 <= len(p_seq))
                if len(p_seq) >= 4 and (p_has_user or p_has_asst):
                    p_step_ok = False
                    p_inp = p_tgt = p_out = p_hs = p_chunks = p_nll = None
                    t1_loss_ntp = t1_loss_rl = t1_total = p_a_nll = p_a_hs = p_ref_t = None
                    prev_used_t1: Optional[dict[int, torch.Tensor]] = None
                    try:
                        p_inp = torch.tensor([p_seq[:-1]], dtype=torch.long, device=self.dev)
                        p_tgt = torch.tensor(p_seq[1:], dtype=torch.long, device=self.dev)
                        p_T = p_inp.size(1)
                        prev_used_t1 = (
                            {l: self.slots[l].branch.used1.clone() for l in layers}
                            if self.cfg.rl_mode == "option3"
                            else None
                        )
                        for l in layers:
                            br = self.slots[l].branch
                            br.step_id = ("online_t1", step_idx)
                            br.linear1.collect_open = False
                            br.linear1.open_stats = None

                        p_out = self.text_model(input_ids=p_inp, use_cache=False)
                        p_hs = p_out.last_hidden_state[0]
                        p_chunks: list[torch.Tensor] = []
                        for i0 in range(0, p_T, chunk_sz):
                            i1 = min(i0 + chunk_sz, p_T)
                            p_chunks.append(
                                F.cross_entropy(self.lm_head(p_hs[i0:i1]).float(), p_tgt[i0:i1], reduction="none")
                            )
                        p_nll = torch.cat(p_chunks, dim=0)

                        t1_loss_ntp = torch.zeros((), dtype=torch.float32, device=self.dev)
                        p_u_nll_mean: Optional[float] = None
                        if p_has_user:
                            p_u_nll = p_nll[max(0, pu0 - 1) : min(p_T, pu1 - 1)]
                            if p_u_nll.numel() > 0:
                                p_u_nll_mean = float(p_u_nll.detach().mean().item())
                                t1_loss_ntp = (eff_ntp_mult * p_u_nll.mean()) if p_has_asst else p_u_nll.mean()

                        t1_loss_rl = torch.zeros((), dtype=torch.float32, device=self.dev)
                        t1_v_5ht = 0.0
                        t1_da_lr_scale = 1.0
                        # Inter-turn discounting: tonic 5-HT (0.98) carries stronger cross-turn credit than phasic DA (0.85)
                        r_da_t1 = r_da * float(self.cfg.gamma_da)
                        r_5ht_t1 = r_5ht * float(self.cfg.gamma_5ht)
                        r_ext_t1 = (r_ext_val * 0.95) if r_ext_val is not None else None
                        if p_has_asst:
                            p_a_nll = p_nll[max(0, pa0 - 1) : min(p_T, pa1 - 1)]
                            p_a_hs = p_hs[max(0, pa0 - 1) : min(p_T, pa1 - 1)]
                            p_ref_t = (
                                torch.tensor(p_ref_lp, dtype=torch.float32, device=self.dev)
                                if (p_ref_lp is not None and len(p_ref_lp) == p_a_nll.numel())
                                else None
                            )
                            # Read-only critic baseline scaled by inter-turn discount (eliminates systematic negative bias!)
                            t1_loss_rl, _, t1_da_lr_scale, t1_v_5ht = self._compute_rl_losses(
                                a_nll=p_a_nll,
                                a_hs=p_a_hs,
                                ref_lp_t=p_ref_t,
                                r_da=r_da_t1,
                                r_5ht=r_5ht_t1,
                                w_da=new_w_da,
                                w_5ht=new_w_5ht,
                                loss_scale=1.0,
                                update_critic=False,
                                r_ext=r_ext_t1,
                                baseline_scale_da=float(self.cfg.gamma_da),
                                baseline_scale_5ht=float(self.cfg.gamma_5ht),
                            )

                        p_model_has_grad = bool(t1_loss_rl.requires_grad or t1_loss_ntp.requires_grad)
                        # Scale Pass B step LR directly by ct_w using Pass B's own da_lr_scale
                        t1_lr_base = float(self.cfg.online_lr) * (
                            t1_da_lr_scale if t1_loss_rl.requires_grad else float(ntp_gate)
                        )
                        t1_lr = t1_lr_base * ct_w
                        if p_model_has_grad and t1_lr > 1e-12:
                            t1_total = t1_loss_rl + t1_loss_ntp
                            self.optimizer.zero_grad(set_to_none=True)
                            t1_total.backward()
                            if self.cfg.grad_clip and self.cfg.grad_clip > 0:
                                torch.nn.utils.clip_grad_norm_(self._trainable_params, self.cfg.grad_clip)
                            for g in self.optimizer.param_groups:
                                g["lr"] = t1_lr
                            self.optimizer.step()
                            self.optimizer.zero_grad(set_to_none=True)
                            for l in layers:
                                br = self.slots[l].branch
                                br.clear_eval_caches()
                                br.commit_ckpt_step()
                            if self.cfg.rl_mode == "option3":
                                # Pass B updates slot_protect_score without double-decaying (decay=1.0) or wasted topk mask
                                self._update_option3_slot_protection(
                                    r_5ht_t1 * min(1.0, ct_w),
                                    t1_v_5ht,
                                    prev_used=prev_used_t1,
                                    w_5ht=new_w_5ht,
                                    decay=1.0,
                                    build_mask=False,
                                    r_ext=r_ext_t1,
                                )
                            for l in layers:
                                br = self.slots[l].branch
                                br.linear1.apply_donor_weights()
                                br.nmda_step(t1_lr)
                                br.__dict__["_protect_slots_mask"] = None
                            t1_eval_ran = True
                            t1_rl_val = float(ct_w * t1_loss_rl.detach().item())
                            t1_ntp_val = float(ct_w * eff_ntp_mult * p_u_nll_mean) if p_u_nll_mean is not None else 0.0
                            p_step_ok = True
                        else:
                            for l in layers:
                                br = self.slots[l].branch
                                br.clear_ckpt_stage()
                                br.nmda_w1.grad = None
                                br._w1_mask = None
                                br.__dict__["_protect_slots_mask"] = None
                            p_step_ok = True
                    except Exception as exc:
                        logger.warning("Cross-turn t+1 delayed evaluation skipped (non-fatal): %s", exc)
                    finally:
                        prev_used_t1 = None
                        p_inp = p_tgt = p_out = p_hs = p_chunks = p_nll = None
                        t1_loss_ntp = t1_loss_rl = t1_total = p_a_nll = p_a_hs = p_ref_t = None
                        if not p_step_ok:
                            self.optimizer.zero_grad(set_to_none=True)
                            for l in layers:
                                br = self.slots[l].branch
                                br.clear_ckpt_stage()
                                br.nmda_w1.grad = None
                                br._w1_mask = None
                                br.__dict__["_protect_slots_mask"] = None
                            if self.dev.type == "cuda":
                                torch.cuda.empty_cache()

            # Save current turn's compact CPU snapshot for t+1 evaluation unless conversation was deleted mid-turn
            with self._pending_lock:
                if conv_key not in self._deleted_convs:
                    self._pending_prev_turns.pop(conv_key, None)
                    self._pending_prev_turns[conv_key] = {
                        "seq": [int(t) for t in seq],
                        "u0": int(u0),
                        "u1": int(u1),
                        "a0": int(a0),
                        "a1": int(a1),
                        "ref_lp": ref_lp_list,
                        "step_t": int(step_idx),
                        "allow_ntp": bool(not skip_ntp),
                    }
                    while len(self._pending_prev_turns) > 16:
                        oldest = next(iter(self._pending_prev_turns))
                        self._pending_prev_turns.pop(oldest, None)

            elapsed = time.time() - t0
            self.last_metrics = {
                "r_da": round(r_da, 4),
                "r_5ht": round(r_5ht, 4),
                "r_int": round(r_int, 4),
                "r_ext": None if r_ext_val is None else round(r_ext_val, 4),
                "ntp_gate": round(ntp_gate, 4),
                "ntp_loss": round(loss_ntp_val, 4),
                "rl_loss": round(loss_rl_val, 4),
                "critic_loss": round(loss_critic_val, 4),
                "t1_eval_ran": t1_eval_ran,
                "t1_rl_loss": round(t1_rl_val, 4),
                "t1_ntp_loss": round(t1_ntp_val, 4),
                "open_mean": round(open_mean, 2),
                "habituation": round(hab, 4),
                "da_lr_scale": round(da_lr_scale, 3),
                "protected_slots_mean": round(prot_mean, 1),
                "user_surprisal": round(user_surprisal, 4),
                "update_elapsed_sec": round(elapsed, 2),
            }

            if self.cfg.auto_save_every > 0 and self.unsaved_steps >= self.cfg.auto_save_every:
                self.save_online_weights()

            return self.get_state()
        finally:
            if not step_ok:
                if self.optimizer is not None:
                    self.optimizer.zero_grad(set_to_none=True)
                if self.critic_opt is not None:
                    self.critic_opt.zero_grad(set_to_none=True)
                for l in layers:
                    br = self.slots[l].branch
                    br.clear_ckpt_stage()
                    br.nmda_w1.grad = None
                    br._w1_mask = None
                    br.__dict__["_protect_slots_mask"] = None
            if self.optimizer is not None:
                for g in self.optimizer.param_groups:
                    g["lr"] = self.cfg.online_lr
            if self.critic_opt is not None:
                for g in self.critic_opt.param_groups:
                    g["lr"] = self.cfg.critic_lr
            for layer_mod in self.text_model.layers:
                layer_mod.gradient_checkpointing = False
            if use_ckpt and hasattr(self.outer, "gradient_checkpointing_disable"):
                try:
                    self.outer.gradient_checkpointing_disable()
                except Exception:
                    pass
            self.outer.eval()
            for l in layers:
                br = self.slots[l].branch
                br.ckpt_mode = False
                br.linear1.collect_open = False
                br.eval()
                br.clear_eval_caches()
                self.slots[l].detach_input = True
            if self.dev.type == "cuda":
                torch.cuda.empty_cache()
