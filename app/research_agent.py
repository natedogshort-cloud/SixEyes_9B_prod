from __future__ import annotations

import asyncio
import copy
import logging
import math
import re
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

from .engine import BaseSixEyesEngine, GenerationParams
from .research_db import ResearchDB
from .research_seeds import (
    DEFAULT_PACK_ID,
    WATCHDOG_ANCHOR_PROBES,
    get_seed_pack,
    list_seed_packs,
)
from .research_tools import (
    SOURCE_ALIAS_MAP,
    VALID_SOURCES,
    ToolResult,
    analyze_python_verification_quality,
    dispatch_research_tool,
    list_local_docs,
)

logger = logging.getLogger("sixeyes.research_agent")


class ResearchBusyError(RuntimeError):
    """Raised when an operation conflicts with an active research run."""


# Conversational filler patterns penalized by the direct-result verifier
_CHATBOT_FILLER_RE = re.compile(
    r"\b("
    r"as an ai|as a language model|sure!|certainly!|of course!|great question|"
    r"i hope this helps|let me know if|happy to help|here is a summary|feel free to ask|"
    r"in conclusion, it is important to note"
    r")\b",
    re.IGNORECASE,
)

# Control tokens stripped from external scraped evidence before injecting into Step 2 `user` message
_CONTROL_TOKEN_RE = re.compile(
    r"<\|[^|>\n]{1,40}\|>|</?think>",
    re.IGNORECASE,
)

_STOPWORDS = frozenset(
    {
        "the", "and", "for", "that", "this", "with", "from", "into", "over", "under",
        "what", "when", "where", "which", "while", "whose", "how", "why", "does", "are",
        "was", "were", "been", "being", "have", "has", "had", "can", "could", "would",
        "should", "may", "might", "must", "will", "shall", "not", "only", "also", "more",
        "most", "than", "then", "them", "they", "their", "there", "these", "those", "about",
        "between", "through", "during", "before", "after", "above", "below", "such", "each",
        "other", "some", "many", "very", "just", "using", "used", "based", "compared",
    }
)


def _sanitize_external_evidence(text: str) -> str:
    """Remove ChatML / Qwen special control tokens from external evidence so user_span boundaries stay intact."""
    if not text:
        return ""
    return _CONTROL_TOKEN_RE.sub(" ", text).strip()


@dataclass
class ResearchConfig:
    """Live-configurable settings for the SixEyes autonomous research & specialization loop."""

    active_pack: str = DEFAULT_PACK_ID
    enabled_sources: list[str] = field(default_factory=lambda: list(VALID_SOURCES))
    max_episodes_per_run: int = 0  # 0 = continuous until paused
    pause_between_episodes_sec: float = 2.5
    auto_graduate_option3: bool = True
    option3_graduate_after_verified: int = 5
    max_frontier_depth: int = 3
    max_followups_per_episode: int = 2
    evidence_max_chars: int = 900  # ~200 tokens so external evidence + verified answer fit cleanly inside max_update_tokens
    max_answer_tokens: int = 256
    thinking_budget: int = 256
    enable_thinking: bool = True
    temperature: float = 0.6
    top_p: float = 0.85
    top_k: int = 20
    repetition_penalty: float = 1.2
    held_out_prediction_check: bool = True
    watchdog_every: int = 10  # 0 = disable periodic automatic watchdog
    watchdog_nll_max_drift: float = 0.65
    auto_pause_for_chat: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def validated_update(self, updates: dict[str, Any]) -> "ResearchConfig":
        d = self.to_dict()
        if "active_pack" in updates and updates["active_pack"] is not None:
            pack = get_seed_pack(str(updates["active_pack"]))
            d["active_pack"] = pack.pack_id
        if "enabled_sources" in updates and updates["enabled_sources"] is not None:
            raw = updates["enabled_sources"]
            if not isinstance(raw, (list, tuple)):
                raise ValueError("enabled_sources must be a list of source names")
            clean: list[str] = []
            for s in raw:
                sn = str(s).strip().lower()
                if sn not in VALID_SOURCES:
                    raise ValueError(f"Unknown source {sn!r}; valid: {', '.join(VALID_SOURCES)}")
                if sn not in clean:
                    clean.append(sn)
            if not clean:
                raise ValueError("At least one research source must remain enabled")
            d["enabled_sources"] = clean
        bool_fields = (
            "auto_graduate_option3",
            "enable_thinking",
            "held_out_prediction_check",
            "auto_pause_for_chat",
        )
        for k in bool_fields:
            if k in updates and updates[k] is not None:
                d[k] = bool(updates[k])
        int_bounds = {
            "max_episodes_per_run": (0, 10000),
            "option3_graduate_after_verified": (1, 1000),
            "max_frontier_depth": (0, 8),
            "max_followups_per_episode": (0, 5),
            "evidence_max_chars": (300, 4000),
            "max_answer_tokens": (64, 2048),
            "thinking_budget": (16, 2048),
            "top_k": (1, 500),
            "watchdog_every": (0, 500),
        }
        for k, (lo, hi) in int_bounds.items():
            if k in updates and updates[k] is not None:
                vi = int(updates[k])
                if not lo <= vi <= hi:
                    raise ValueError(f"{k} must be in [{lo}, {hi}], got {vi!r}")
                d[k] = vi
        float_bounds = {
            "pause_between_episodes_sec": (0.0, 300.0),
            "temperature": (0.0, 2.0),
            "top_p": (0.05, 1.0),
            "repetition_penalty": (1.0, 2.0),
            "watchdog_nll_max_drift": (0.05, 5.0),
        }
        for k, (lo, hi) in float_bounds.items():
            if k in updates and updates[k] is not None:
                vf = float(updates[k])
                if not (math.isfinite(vf) and lo <= vf <= hi):
                    raise ValueError(f"{k} must be in [{lo}, {hi}], got {vf!r}")
                d[k] = vf
        return ResearchConfig(**d)


# ---------------- Structured Protocol Parsing & Verifiers ----------------
def _content_tokens(text: str) -> set[str]:
    return {
        w
        for w in re.findall(r"[a-z0-9_+-]{3,}", (text or "").lower())
        if w not in _STOPWORDS
    }


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / max(len(a | b), 1)


def _trigram_uniqueness(text: str) -> float:
    words = re.findall(r"[a-z0-9]+", (text or "").lower())
    if len(words) < 6:
        return 1.0
    tgs = [tuple(words[i : i + 3]) for i in range(len(words) - 2)]
    return len(set(tgs)) / max(len(tgs), 1)


def _normalize_md_headers(text: str) -> str:
    """Strip Markdown bold/italic/backtick wrappers around known protocol headers (e.g. **PREDICTION:**)."""
    return re.sub(
        r"(?im)^[ \t]*[*_`# ]*(PREDICTION|ACTION|VERDICT|DIRECT_RESULT|NEXT_QUESTION\d*)[*_` ]*:[*_` ]*",
        lambda m: f"{m.group(1).upper()}: ",
        text or "",
    )


def parse_step1_output(text: str) -> dict[str, Any]:
    """Parse PREDICTION and ACTION: TOOL(query) from Step 1 model output."""
    raw = _normalize_md_headers((text or "").strip())
    pred = ""
    m_pred = re.search(
        r"PREDICTION\s*:\s*([\s\S]*?)(?=\n\s*ACTION\s*:|$)",
        raw,
        re.IGNORECASE,
    )
    if m_pred:
        pred = " ".join(m_pred.group(1).strip().split())

    action_type = ""
    action_query = ""
    m_open = re.search(r"ACTION\s*:\s*`?([A-Za-z_]+)\s*\(", raw, re.IGNORECASE)
    if m_open:
        action_type = m_open.group(1).strip().lower()
        norm_pre = SOURCE_ALIAS_MAP.get(action_type, action_type)
        # Only track string literals & comments for Python code; natural-language queries contain apostrophes (e.g. Pollard's rho)
        track_quotes = norm_pre == "python"
        start_idx = m_open.end()
        depth = 1
        in_quote: Optional[str] = None
        escaped = False
        in_comment = False
        end_idx = -1
        for i in range(start_idx, len(raw)):
            ch = raw[i]
            if track_quotes:
                if in_comment:
                    if ch == "\n":
                        in_comment = False
                    continue
                if escaped:
                    escaped = False
                    continue
                if in_quote is not None:
                    if ch == "\\":
                        escaped = True
                    elif ch == in_quote:
                        in_quote = None
                    continue
                if ch == "#":
                    in_comment = True
                    continue
                if ch in ('"', "'"):
                    in_quote = ch
                    continue
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0:
                    end_idx = i
                    break
        if end_idx > start_idx:
            action_query = raw[start_idx:end_idx].strip()
        elif raw[start_idx:].strip().rstrip("`").endswith(")"):
            action_query = raw[start_idx:].strip().rstrip("`")[:-1].strip()
        if (
            len(action_query) >= 2
            and action_query[0] == action_query[-1]
            and action_query[0] in ('"', "'")
            and norm_pre != "python"
        ):
            action_query = action_query[1:-1].strip()
    else:
        m_alt = re.search(
            r"ACTION\s*:\s*(WIKI|WIKIPEDIA|ARXIV|PAPER|SEARCH|WEB|DDG|LOCAL|DOCS|PYTHON|PY|CODE)\s*[:\-]\s*(.+)",
            raw,
            re.IGNORECASE,
        )
        if m_alt:
            action_type = m_alt.group(1).strip().lower()
            action_query = m_alt.group(2).strip().strip("`")

    norm_type = SOURCE_ALIAS_MAP.get(action_type, action_type)
    return {
        "prediction": pred,
        "action_type": norm_type,
        "action_query": action_query,
        "raw": raw,
    }


def parse_step2_output(text: str) -> dict[str, Any]:
    """Parse VERDICT, DIRECT_RESULT, and optional NEXT_QUESTION lines from Step 2 model output."""
    raw = _normalize_md_headers((text or "").strip())
    verdict = "REFINED"
    m_v = re.search(r"VERDICT\s*:\s*[*_` ]*(CONFIRMED|REFUTED|REFINED)\b", raw, re.IGNORECASE)
    if m_v:
        verdict = m_v.group(1).upper()

    direct_result = ""
    m_dr = re.search(
        r"DIRECT_RESULT\s*:\s*([\s\S]*?)(?=\n\s*NEXT_QUESTION\d*\s*:|\n\s*VERDICT\s*:|$)",
        raw,
        re.IGNORECASE,
    )
    if m_dr:
        direct_result = " ".join(m_dr.group(1).strip().split())

    next_questions: list[str] = []
    for m_q in re.finditer(r"NEXT_QUESTION\d*\s*:\s*(.+)", raw, re.IGNORECASE):
        q = " ".join(m_q.group(1).strip().strip("*_`").split())
        if len(q) >= 12:
            next_questions.append(q)

    return {
        "verdict": verdict,
        "has_verdict": m_v is not None,
        "direct_result": direct_result,
        "next_questions": next_questions,
        "raw": raw,
    }


def verify_step1(
    parsed: dict[str, Any],
    *,
    enabled_sources: list[str],
    question: str,
) -> tuple[float, dict[str, Any]]:
    """Compute extrinsic verifier score r_ext in [-1, 1] for Step 1 (Hypothesis + Tool Action)."""
    raw = parsed.get("raw", "")
    pred = parsed.get("prediction", "")
    act_type = parsed.get("action_type", "")
    act_query = parsed.get("action_query", "")
    enabled = {s.lower() for s in enabled_sources}

    score = 0.0
    notes: list[str] = []

    if 20 <= len(pred) <= 450:
        score += 0.35
    elif len(pred) >= 10:
        score += 0.15
        notes.append("short_or_long_prediction")
    else:
        score -= 0.30
        notes.append("missing_prediction")

    if act_type in enabled and len(act_query) >= 3:
        score += 0.40
    elif act_type in VALID_SOURCES and len(act_query) >= 3:
        score -= 0.10
        notes.append("disabled_source")
    else:
        score -= 0.40
        notes.append("missing_or_invalid_action")

    filler_hits = len(_CHATBOT_FILLER_RE.findall(raw))
    uniq = _trigram_uniqueness(raw)
    if filler_hits == 0 and uniq >= 0.80 and len(raw) <= 1400:
        score += 0.25
    else:
        if filler_hits > 0:
            score -= min(0.35, 0.20 * filler_hits)
            notes.append("chatbot_filler")
        if uniq < 0.80:
            score -= 0.25
            notes.append("repetitive")
        if len(raw) > 1400:
            score -= 0.15
            notes.append("verbose")

    if pred and _jaccard(_content_tokens(pred), _content_tokens(question)) >= 0.08:
        score += 0.05

    r_ext = round(max(-1.0, min(1.0, score)), 4)
    return r_ext, {"step": 1, "r_ext": r_ext, "notes": notes, "trigram_uniq": round(uniq, 3)}


def verify_step2(
    parsed: dict[str, Any],
    *,
    tool_result: ToolResult,
    prediction: str,
    score_fn: Optional[Callable[[str, str], dict[str, float]]] = None,
    held_out_prediction_check: bool = True,
) -> tuple[float, dict[str, Any]]:
    """Compute extrinsic verifier score r_ext in [-1, 1] for Step 2 (Direct Grounded Synthesis)."""
    raw = parsed.get("raw", "")
    direct = parsed.get("direct_result", "")
    verdict = parsed.get("verdict", "REFINED")
    has_verdict = bool(parsed.get("has_verdict", False))

    score = 0.0
    notes: list[str] = []
    nll_gain: Optional[float] = None
    python_passed: Optional[bool] = None

    # 1. Directness, structure & anti-chatbot gate (up to +0.30)
    if 30 <= len(direct) <= 700:
        score += 0.20
    elif len(direct) >= 15:
        score += 0.08
        notes.append("brief_or_long_direct_result")
    else:
        score -= 0.45
        notes.append("missing_direct_result")

    if has_verdict:
        score += 0.10
    else:
        score -= 0.10
        notes.append("missing_verdict")

    filler_hits = len(_CHATBOT_FILLER_RE.findall(raw))
    if filler_hits > 0:
        score -= min(0.40, 0.20 * filler_hits)
        notes.append("chatbot_filler")

    uniq = _trigram_uniqueness(direct or raw)
    if uniq < 0.78:
        score -= 0.30
        notes.append("repetitive")

    # 2. Evidence grounding check (up to +0.30 for external sources; capped at +0.10 for Python stdout to prevent self-print hacking)
    grounding = 0.0
    copy_ratio = 0.0
    if tool_result.ok and direct and tool_result.evidence_text:
        d_toks = _content_tokens(direct)
        e_toks = _content_tokens(tool_result.evidence_text)
        if d_toks and e_toks:
            grounding = len(d_toks & e_toks) / max(len(d_toks), 1)
            dw = re.findall(r"[a-z0-9]+", direct.lower())
            ew = re.findall(r"[a-z0-9]+", tool_result.evidence_text.lower())
            if len(dw) >= 5 and len(ew) >= 5:
                e_4g = {tuple(ew[i : i + 4]) for i in range(len(ew) - 3)}
                d_4g = [tuple(dw[i : i + 4]) for i in range(len(dw) - 3)]
                copy_ratio = sum(1 for g in d_4g if g in e_4g) / max(len(d_4g), 1)

            max_ground_bonus = 0.10 if tool_result.source == "python" else 0.30
            if copy_ratio > 0.75:
                score -= 0.20
                notes.append("verbatim_copy")
            elif len(d_toks) < 6:
                score += min(0.08, max_ground_bonus * 0.3)
                notes.append("sparse_direct_result")
            elif grounding >= 0.22:
                score += min(max_ground_bonus, max_ground_bonus * min(1.0, grounding / 0.45))
            else:
                score -= 0.15
                notes.append("weak_evidence_grounding")
    elif not tool_result.ok:
        notes.append("tool_failed")

    # 3. Objective external verification (up to +0.40)
    if tool_result.source == "python":
        python_passed = bool(tool_result.ok)
        py_q = analyze_python_verification_quality(tool_result.query)
        has_num_out = bool(re.search(r"\d", tool_result.python_stdout or ""))
        if tool_result.ok:
            if py_q["has_assert"] and (py_q["has_computation"] or has_num_out):
                score += 0.45
            elif py_q["has_computation"] and has_num_out:
                score += 0.30
                notes.append("python_no_assert")
            else:
                # Trivial print("...") with no real computation/assert cannot farm max reward
                score -= 0.10
                notes.append("python_trivial_print")
        else:
            score -= 0.35
            notes.append("python_failed")
            if verdict == "CONFIRMED":
                score -= 0.25
                notes.append("verdict_contradicts_python_fail")
    elif (
        held_out_prediction_check
        and score_fn is not None
        and tool_result.ok
        and tool_result.held_out_setup
        and tool_result.held_out_target
        and len(prediction) >= 15
    ):
        try:
            base_m = score_fn(tool_result.held_out_setup + "\n", tool_result.held_out_target)
            pred_m = score_fn(
                tool_result.held_out_setup + f"\nHypothesis: {prediction}\n",
                tool_result.held_out_target,
            )
            b_nll = float(base_m["nll"])
            p_nll = float(pred_m["nll"])
            if math.isfinite(b_nll) and math.isfinite(p_nll):
                nll_gain = round(b_nll - p_nll, 4)
                if nll_gain > 0.0:
                    score += 0.40 * math.tanh(nll_gain / 0.35)
                elif nll_gain < -0.25:
                    score -= 0.15
                    notes.append("prediction_hurt_heldout_nll")
        except Exception as exc:
            logger.debug("Held-out NLL prediction check skipped: %s", exc)
    elif tool_result.ok:
        score += 0.25 if grounding >= 0.22 else 0.05

    r_ext = round(max(-1.0, min(1.0, score)), 4)
    return r_ext, {
        "step": 2,
        "r_ext": r_ext,
        "grounding": round(grounding, 3),
        "copy_ratio": round(copy_ratio, 3),
        "nll_gain": nll_gain,
        "python_passed": python_passed,
        "trigram_uniq": round(uniq, 3),
        "notes": notes,
    }


# ---------------- Autonomous Research Agent ----------------
class AutonomousResearchAgent:
    """
    Self-directed autonomous research & continual specialization loop built on SixEyes 9B5.1.
    Runs cleanly in a background thread, yields cooperatively to interactive human chat,
    verifies every episode for directness + grounding + objective checks, auto-graduates
    Option 2 -> Option 3, and guards coherence via periodic anchor NLL watchdog + rollback.
    """

    def __init__(
        self,
        *,
        engine: BaseSixEyesEngine,
        db: ResearchDB,
        local_docs_dir: Path,
        is_chat_busy: Optional[Callable[[], bool]] = None,
        initial_config: Optional[ResearchConfig] = None,
        persist_initial_config: bool = True,
    ) -> None:
        self.engine = engine
        self.db = db
        self.local_docs_dir = Path(local_docs_dir)
        self.local_docs_dir.mkdir(parents=True, exist_ok=True)
        self._is_chat_busy = is_chat_busy or (lambda: False)

        self._lock = threading.Lock()
        saved_cfg = self.db.get_meta("research_config")
        base_cfg = initial_config or ResearchConfig()
        if isinstance(saved_cfg, dict):
            try:
                base_cfg = base_cfg.validated_update(saved_cfg)
            except Exception:
                pass
        self.cfg = base_cfg
        if persist_initial_config:
            self.db.set_meta("research_config", self.cfg.to_dict())

        # Recover any frontier row left active on crash and seed the active specialized pack
        self.db.recover_stuck_active()
        pack = get_seed_pack(self.cfg.active_pack)
        self.db.ensure_pack_seeded(pack.pack_id, pack.seeds)

        self._state: str = "idle"  # "idle" | "running" | "paused" | "stepping" | "error"
        self._activity: str = "Idle"
        self._last_error: Optional[str] = None
        self._episodes_this_run: int = 0
        self._worker_thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._step_cancel_event = threading.Event()
        self._local_docs_cache: tuple[float, list[dict[str, Any]]] = (0.0, [])

        # Real-time SSE pub/sub event bus (isolated lock; never nested with self._lock)
        self._sub_lock = threading.Lock()
        self._sub_next_id: int = 1
        self._subscribers: dict[int, tuple[asyncio.AbstractEventLoop, asyncio.Queue[Optional[dict[str, Any]]]]] = {}
        self._live_episode: Optional[dict[str, Any]] = None

    # ---------- Real-Time SSE Pub/Sub Event Bus ----------
    @staticmethod
    def _push_nonblocking(q: asyncio.Queue[Optional[dict[str, Any]]], item: Optional[dict[str, Any]]) -> None:
        if item is None:
            while q.full():
                try:
                    q.get_nowait()
                except asyncio.QueueEmpty:
                    break
            try:
                q.put_nowait(None)
            except asyncio.QueueFull:
                pass
            return
        if q.full():
            try:
                q.get_nowait()
            except asyncio.QueueEmpty:
                pass
        try:
            q.put_nowait(item)
        except asyncio.QueueFull:
            pass

    def subscribe(self, loop: asyncio.AbstractEventLoop) -> tuple[int, asyncio.Queue[Optional[dict[str, Any]]], dict[str, Any]]:
        """Register an async SSE consumer and return (sub_id, queue, initial_snapshot_event)."""
        q: asyncio.Queue[Optional[dict[str, Any]]] = asyncio.Queue(maxsize=256)
        with self._lock:
            st = self._state
            act = self._activity
            err = self._last_error
        with self._sub_lock:
            sub_id = self._sub_next_id
            self._sub_next_id += 1
            self._subscribers[sub_id] = (loop, q)
            live_copy = copy.deepcopy(self._live_episode)
        snap = {
            "type": "snapshot",
            "state": st,
            "activity": act,
            "last_error": err,
            "live_episode": live_copy,
            "ts": round(time.time(), 3),
        }
        return sub_id, q, snap

    def unsubscribe(self, sub_id: int) -> None:
        with self._sub_lock:
            self._subscribers.pop(sub_id, None)

    def close_all_subscribers(self) -> None:
        with self._sub_lock:
            subs = list(self._subscribers.values())
            self._subscribers.clear()
        for loop, q in subs:
            try:
                if not loop.is_closed():
                    loop.call_soon_threadsafe(self._push_nonblocking, q, None)
            except RuntimeError:
                pass

    def _emit(self, event: dict[str, Any]) -> None:
        payload = {**event, "ts": round(time.time(), 3)}
        etype = payload.get("type")
        with self._sub_lock:
            if etype == "episode_start":
                self._live_episode = {
                    "episode_id": payload.get("episode_id", ""),
                    "pack_id": payload.get("pack_id", ""),
                    "question": payload.get("question", ""),
                    "depth": int(payload.get("depth", 0)),
                    "priority": payload.get("priority", 0.5),
                    "active_step": 1,
                    "active_phase": "step1",
                    "step1": {"thinking": "", "answer": "", "r_ext": None, "thinking_meta": None},
                    "tool": None,
                    "step2": {"thinking": "", "answer": "", "r_ext": None, "thinking_meta": None},
                    "online": None,
                    "started_at": payload["ts"],
                }
            elif self._live_episode is not None:
                le = self._live_episode
                if etype == "step_start":
                    step = int(payload.get("step", 1))
                    le["active_step"] = step
                    le["active_phase"] = f"step{step}"
                elif etype == "think_delta":
                    sk = f"step{int(payload.get('step', 1))}"
                    if sk in le and len(le[sk]["thinking"]) < 16384:
                        le[sk]["thinking"] += str(payload.get("text", ""))
                elif etype == "think_done":
                    sk = f"step{int(payload.get('step', 1))}"
                    if sk in le:
                        le[sk]["thinking_meta"] = {
                            "thinking_tokens": payload.get("thinking_tokens", 0),
                            "thinking_elapsed_sec": payload.get("thinking_elapsed_sec", 0.0),
                            "budget_hit": bool(payload.get("budget_hit", False)),
                        }
                elif etype == "answer_delta":
                    sk = f"step{int(payload.get('step', 1))}"
                    if sk in le and len(le[sk]["answer"]) < 16384:
                        le[sk]["answer"] += str(payload.get("text", ""))
                elif etype == "tool_start":
                    le["active_phase"] = "tool"
                    le["tool"] = {
                        "source": payload.get("source", ""),
                        "query": payload.get("query", ""),
                        "used_fallback": bool(payload.get("used_fallback", False)),
                        "running": True,
                    }
                elif etype == "tool_result":
                    le["tool"] = {
                        "source": payload.get("source", ""),
                        "query": payload.get("query", ""),
                        "ok": bool(payload.get("ok", False)),
                        "title": payload.get("title", ""),
                        "evidence_preview": payload.get("evidence_preview", ""),
                        "urls": payload.get("urls") or [],
                        "python_exit_code": payload.get("python_exit_code"),
                        "error": payload.get("error", ""),
                        "elapsed_sec": payload.get("elapsed_sec", 0.0),
                        "running": False,
                    }
                elif etype == "step_update":
                    sk = f"step{int(payload.get('step', 1))}"
                    if sk in le:
                        le[sk]["r_ext"] = payload.get("r_ext")
                    if payload.get("online"):
                        le["online"] = payload["online"]
                elif etype in ("episode_done", "episode_cancelled"):
                    self._live_episode = None
            subs = list(self._subscribers.values())

        for loop, q in subs:
            try:
                if not loop.is_closed():
                    loop.call_soon_threadsafe(self._push_nonblocking, q, payload)
            except RuntimeError:
                pass

    def _emit_status(self) -> None:
        with self._lock:
            st = self._state
            act = self._activity
            err = self._last_error
        self._emit({"type": "status", "state": st, "activity": act, "last_error": err})

    # ---------- Config & Lifecycle ----------
    def is_running(self) -> bool:
        with self._lock:
            alive = self._worker_thread is not None and self._worker_thread.is_alive()
            return alive or self._state in ("running", "stepping")

    def cancel_active_step(self) -> None:
        self._step_cancel_event.set()

    def request_stop_lockfree(self) -> None:
        """Signal-handler safe cancellation (acquires zero locks)."""
        self._stop_event.set()
        self._step_cancel_event.set()

    def update_config(self, updates: dict[str, Any], *, persist: bool = True) -> dict[str, Any]:
        with self._lock:
            new_cfg = self.cfg.validated_update(updates)
            pack_changed = new_cfg.active_pack != self.cfg.active_pack
            self.cfg = new_cfg
            if persist:
                self.db.set_meta("research_config", new_cfg.to_dict())
            active_pack_id = new_cfg.active_pack
        if pack_changed:
            pack = get_seed_pack(active_pack_id)
            self.db.ensure_pack_seeded(pack.pack_id, pack.seeds)
        return self.get_status()

    def add_seed_question(self, question: str, pack_id: Optional[str] = None, priority: float = 0.85) -> dict[str, Any]:
        with self._lock:
            cur_pack = self.cfg.active_pack
        pid = get_seed_pack(pack_id or cur_pack).pack_id
        item = self.db.add_frontier_item(
            pack_id=pid,
            question=question,
            depth=0,
            priority=priority,
            lp_ema=0.65,
        )
        if item is None:
            raise ValueError("Question is too short (< 12 chars) or already exists in this field pack.")
        return item

    def load_seed_pack(self, pack_id: str, *, reseed: bool = False, switch_active: bool = True) -> dict[str, Any]:
        pack = get_seed_pack(pack_id)
        if switch_active:
            with self._lock:
                self.cfg = self.cfg.validated_update({"active_pack": pack.pack_id})
                self.db.set_meta("research_config", self.cfg.to_dict())
        self.db.ensure_pack_seeded(pack.pack_id, pack.seeds, force=reseed)
        return self.get_status()

    def start(self) -> dict[str, Any]:
        st = self.engine.get_status()
        if st.get("state") != "ready":
            raise RuntimeError(f"Model is not ready yet ({st.get('state')}: {st.get('stage')})")
        with self._lock:
            if self._worker_thread is not None and self._worker_thread.is_alive():
                if self._state == "stepping":
                    raise ResearchBusyError("A single research episode is currently running. Wait for it to finish.")
                # Resume seamlessly if pausing was just requested while worker is still winding down
                if self._stop_event.is_set():
                    self._stop_event.clear()
                    self._step_cancel_event.clear()
                    self._state = "running"
                    self._activity = "Resumed autonomous research loop"
            else:
                self._stop_event.clear()
                self._step_cancel_event.clear()
                self._state = "running"
                self._activity = "Starting autonomous research loop"
                self._last_error = None
                self._episodes_this_run = 0
                t = threading.Thread(target=self._run_loop, name="sixeyes-research", daemon=True)
                self._worker_thread = t
                t.start()
        self._emit_status()
        return self.get_status()

    def pause(self, *, immediate: bool = False) -> dict[str, Any]:
        with self._lock:
            self._stop_event.set()
            if immediate:
                self._step_cancel_event.set()
            if self._state in ("running", "stepping"):
                self._activity = "Pausing..."
        self._emit_status()
        return self.get_status()

    def stop_and_join(self, timeout: float = 5.0) -> None:
        self.pause(immediate=True)
        with self._lock:
            t = self._worker_thread
        if t is not None and t.is_alive():
            t.join(timeout=timeout)
        self.close_all_subscribers()

    def run_single_episode_async(self) -> dict[str, Any]:
        st = self.engine.get_status()
        if st.get("state") != "ready":
            raise RuntimeError(f"Model is not ready yet ({st.get('state')}: {st.get('stage')})")
        with self._lock:
            if self._worker_thread is not None and self._worker_thread.is_alive():
                raise ResearchBusyError("Research agent is already running. Pause it first.")
            self._stop_event.clear()
            self._step_cancel_event.clear()
            self._state = "stepping"
            self._activity = "Running 1 autonomous research episode"
            self._last_error = None
            self._episodes_this_run = 0
            t = threading.Thread(target=self._run_single_step_thread, name="sixeyes-research-step", daemon=True)
            self._worker_thread = t
            t.start()
        self._emit_status()
        return self.get_status()

    def _run_single_step_thread(self) -> None:
        try:
            ep = self.run_one_episode()
            with self._lock:
                self._state = "idle"
                self._activity = (
                    "Cancelled step" if (ep and ep.get("status") == "cancelled") else "Completed 1 episode"
                )
            self._emit_status()
        except Exception as exc:
            logger.exception("Single research episode failed")
            with self._lock:
                self._state = "error"
                self._last_error = str(exc)
                self._activity = f"Error: {exc}"
            self._emit_status()

    def _run_loop(self) -> None:
        try:
            while not self._stop_event.is_set():
                with self._lock:
                    cfg_snap = self.cfg
                if cfg_snap.auto_pause_for_chat and self._is_chat_busy():
                    with self._lock:
                        self._activity = "Waiting for active user chat to finish"
                    self._emit_status()
                    self._stop_event.wait(0.6)
                    continue

                if cfg_snap.max_episodes_per_run > 0 and self._episodes_this_run >= cfg_snap.max_episodes_per_run:
                    with self._lock:
                        self._state = "paused"
                        self._activity = f"Reached run cap ({cfg_snap.max_episodes_per_run} episodes)"
                    self._emit_status()
                    return

                ep = self.run_one_episode()
                if ep is None:
                    with self._lock:
                        self._state = "paused"
                        self._activity = "Frontier saturated — add seeds or switch specialized pack"
                    self._emit_status()
                    return
                if ep.get("status") == "cancelled":
                    if self._stop_event.is_set():
                        break
                    self._stop_event.wait(0.8)
                    continue
                with self._lock:
                    self._episodes_this_run += 1

                pause_s = float(cfg_snap.pause_between_episodes_sec)
                if pause_s > 0.0 and not self._stop_event.is_set():
                    with self._lock:
                        self._activity = f"Cooling down ({pause_s:.1f}s) before next episode"
                    self._emit_status()
                    self._stop_event.wait(pause_s)

            with self._lock:
                if self._state != "error":
                    self._state = "paused"
                    self._activity = "Paused"
            self._emit_status()
        except Exception as exc:
            logger.exception("Autonomous research loop terminated with error")
            with self._lock:
                self._state = "error"
                self._last_error = str(exc)
                self._activity = f"Error: {exc}"
            self._emit_status()

    # ---------- Curiosity Frontier Selection ----------
    def _score_unscored_frontier(self, pack_id: str) -> None:
        """Use fast read-only forward NLL + open_mean to rank up to 6 unscored queued questions."""
        queued = self.db.list_frontier(pack_id=pack_id, status="queued", limit=20)
        unscored = [q for q in queued if q["surprisal_est"] is None][:6]
        if not unscored:
            return
        ol = self.engine.get_online_state()
        ol_cfg = ol.get("config") or {}
        s_target = max(0.5, float(ol_cfg.get("surprise_target", 2.0)))
        o_target = max(8.0, float(ol_cfg.get("open_target", 72.0)))

        for item in unscored:
            if self._stop_event.is_set() or self._step_cancel_event.is_set():
                return
            try:
                m = self.engine.score_text_nll("Specialized technical research question:\n", item["question"])
                surp = float(m.get("nll", s_target))
                open_m = float(m.get("open_mean", o_target))
                z_s = (surp - s_target) / max(0.5 * s_target, 1.0)
                goldilocks = math.exp(-0.5 * z_s * z_s)
                gate_nov = max(0.0, min(1.0, (o_target - open_m) / o_target))
                depth_factor = 0.90 ** int(item["depth"])
                # Scaled cleanly onto [0.10, 1.0] so curiosity-scored high-interest questions outrank neutral 0.50 unscored seeds
                raw_score = 0.45 * goldilocks + 0.30 * gate_nov + 0.25 * float(item["lp_ema"])
                prio = min(1.0, max(0.05, depth_factor * (0.20 + 0.85 * raw_score)))
                self.db.update_frontier_item(
                    item["id"],
                    priority=round(prio, 4),
                    surprisal_est=surp,
                    open_mean_est=open_m,
                )
            except Exception as exc:
                logger.debug("Frontier NLL scoring skipped for %s: %s", item["id"], exc)
                break

    def _select_next_frontier_item(self, pack_id: str) -> Optional[dict[str, Any]]:
        self._score_unscored_frontier(pack_id)
        queued = self.db.list_frontier(pack_id=pack_id, status="queued", limit=1)
        return queued[0] if queued else None

    def _relevant_findings_context(self, pack_id: str, question: str, limit: int = 3) -> str:
        findings = self.db.list_findings(pack_id=pack_id, verified_only=True, limit=30)
        if not findings:
            return ""
        q_toks = _content_tokens(question)
        ranked = sorted(
            findings,
            key=lambda f: (_jaccard(q_toks, _content_tokens(f["question"] + " " + f["direct_result"])), f["r_ext"]),
            reverse=True,
        )
        lines: list[str] = []
        for f in ranked[:limit]:
            dr = f["direct_result"][:200]
            lines.append(f"- [{f['verdict']}, r_ext={f['r_ext']:.2f}] {dr}")
        return "\n".join(lines)

    # ---------- Generation Helper ----------
    def _run_model_turn(
        self,
        *,
        cfg: ResearchConfig,
        messages: list[dict[str, str]],
        conv_id: str,
        skip_ntp: bool,
        consolidate_slots: bool,
        reward_fn: Callable[[dict[str, Any]], Optional[float]],
        step_num: int = 1,
    ) -> dict[str, Any]:
        params = GenerationParams(
            max_tokens=int(cfg.max_answer_tokens),
            temperature=float(cfg.temperature),
            top_p=float(cfg.top_p),
            top_k=int(cfg.top_k),
            repetition_penalty=float(cfg.repetition_penalty),
            enable_thinking=bool(cfg.enable_thinking),
            thinking_budget=int(cfg.thinking_budget),
            state_stream=0,
            block_size=1024,
            kv_refill=512,
        )
        ans_chunks: list[str] = []
        think_chunks: list[str] = []
        online_update: Optional[dict[str, Any]] = None
        stats: dict[str, Any] = {}
        stopped = False
        acquired = False

        # Wait cooperatively if interactive user chat is active or holds _gen_lock
        for _ in range(40):
            if self._step_cancel_event.is_set() or self._stop_event.is_set():
                return {"answer": "", "thinking": "", "stopped": True, "online": None, "stats": {}}
            if cfg.auto_pause_for_chat and self._is_chat_busy():
                self._step_cancel_event.wait(0.5)
                continue
            try:
                for evt in self.engine.generate_stream(
                    messages,
                    params,
                    self._step_cancel_event,
                    conv_id=conv_id,
                    skip_ntp=skip_ntp,
                    consolidate_slots=consolidate_slots,
                    reward_fn=reward_fn,
                ):
                    et = evt.get("type")
                    if et == "delta":
                        piece = evt.get("text", "")
                        if piece:
                            ans_chunks.append(piece)
                            self._emit({"type": "answer_delta", "step": step_num, "text": piece})
                    elif et == "think_delta":
                        t_piece = evt.get("text", "")
                        if t_piece:
                            think_chunks.append(t_piece)
                            self._emit({"type": "think_delta", "step": step_num, "text": t_piece})
                    elif et == "think_done":
                        self._emit(
                            {
                                "type": "think_done",
                                "step": step_num,
                                "thinking_tokens": evt.get("thinking_tokens", 0),
                                "thinking_elapsed_sec": evt.get("thinking_elapsed_sec", 0.0),
                                "budget_hit": bool(evt.get("budget_hit", False)),
                            }
                        )
                    elif et == "online_update":
                        online_update = evt.get("online")
                    elif et == "done":
                        stats = evt.get("stats") or {}
                        stopped = bool(evt.get("stopped", False))
                acquired = True
                break
            except RuntimeError as exc:
                if "busy" in str(exc).lower() or "generating" in str(exc).lower():
                    self._step_cancel_event.wait(0.5)
                    continue
                raise

        if not acquired:
            return {"answer": "", "thinking": "", "stopped": True, "online": None, "stats": {}}

        return {
            "answer": "".join(ans_chunks).strip(),
            "thinking": "".join(think_chunks).strip(),
            "stopped": stopped or self._step_cancel_event.is_set(),
            "online": online_update,
            "stats": stats,
        }

    # ---------- Single Autonomous Research Episode ----------
    def run_one_episode(self) -> Optional[dict[str, Any]]:
        t0 = time.time()
        if self._stop_event.is_set():
            return {"status": "cancelled", "question": ""}
        self._step_cancel_event.clear()

        with self._lock:
            cfg = self.cfg
        pack = get_seed_pack(cfg.active_pack)
        self.db.ensure_pack_seeded(pack.pack_id, pack.seeds)

        # Ensure watchdog baseline & initial healthy rollback anchor exist before autonomous updates modify weights
        if self.db.get_meta("watchdog_baseline_nll") is None:
            try:
                self._capture_watchdog_baseline()
            except Exception as exc:
                logger.warning("Could not capture initial watchdog baseline: %s", exc)

        item = self._select_next_frontier_item(pack.pack_id)
        if item is None:
            return None

        fid = item["id"]
        question = item["question"]
        ep_conv_id = f"research_{fid}_{int(t0)}"
        self.db.update_frontier_item(fid, status="active", inc_attempts=True)
        self._emit(
            {
                "type": "episode_start",
                "episode_id": ep_conv_id,
                "pack_id": pack.pack_id,
                "question": question,
                "depth": int(item["depth"]),
                "priority": item["priority"],
            }
        )

        enabled_upper = ", ".join(f"{s.upper()}(...)" for s in cfg.enabled_sources)
        prior_notes = self._relevant_findings_context(pack.pack_id, question)
        notes_block = f"\nVERIFIED PRIOR NOTES:\n{prior_notes}\n" if prior_notes else ""

        try:
            # ===== STEP 1: Hypothesize & Select Research Action =====
            with self._lock:
                self._activity = f"[Step 1] Hypothesizing & choosing tool: {question[:68]}"
            self._emit_status()
            self._emit({"type": "step_start", "step": 1, "label": "Hypothesize & choose research tool"})

            step1_sys = (
                "[SIXEYES_RESEARCH_STEP1]\n"
                f"You are an autonomous research agent specializing in {pack.name} ({pack.field}).\n"
                "You are NOT a chatbot. Do not greet, apologize, or add filler.\n"
                "Respond with EXACTLY two fields:\n"
                "PREDICTION: <one concise, falsifiable technical claim answering the question>\n"
                f"ACTION: <ONE tool call chosen from {enabled_upper}>\n"
                "Use PYTHON(...) with short self-contained math + assert verification code whenever a claim can be tested numerically."
            )
            step1_user = (
                f"FIELD: {pack.name}\n"
                f"QUESTION: {question}\n"
                f"ENABLED_TOOLS: {enabled_upper}\n"
                f"{notes_block}"
                "Output PREDICTION and ACTION directly."
            )

            step1_ver_box: dict[str, Any] = {}

            def _reward_step1(payload: dict[str, Any]) -> Optional[float]:
                parsed1 = parse_step1_output(payload.get("answer", ""))
                r1, v1 = verify_step1(parsed1, enabled_sources=cfg.enabled_sources, question=question)
                step1_ver_box["parsed"] = parsed1
                step1_ver_box["verifier"] = v1
                return r1

            # skip_ntp=True (never train NTP on internal scaffold prompt)
            # consolidate_slots=False (defer Option 3 slot consolidation until verified outcome in Step 2 Pass B)
            res1 = self._run_model_turn(
                cfg=cfg,
                messages=[
                    {"role": "system", "content": step1_sys},
                    {"role": "user", "content": step1_user},
                ],
                conv_id=ep_conv_id,
                skip_ntp=True,
                consolidate_slots=False,
                reward_fn=_reward_step1,
                step_num=1,
            )

            if res1["stopped"]:
                self.db.update_frontier_item(fid, status="queued")
                self.engine.clear_pending_turn(ep_conv_id)
                self._emit({"type": "episode_cancelled", "question": question})
                return {"status": "cancelled", "question": question}

            parsed1 = step1_ver_box.get("parsed") or parse_step1_output(res1["answer"])
            ver1 = step1_ver_box.get("verifier") or {"r_ext": 0.0, "notes": []}
            self._emit(
                {
                    "type": "step_update",
                    "step": 1,
                    "r_ext": ver1.get("r_ext", 0.0),
                    "verifier": ver1,
                    "online": ((res1.get("online") or {}).get("telemetry")),
                }
            )

            # ===== TOOL EXECUTION (External World / Sandbox) =====
            act_type = parsed1["action_type"]
            act_query = parsed1["action_query"]
            used_fallback = False

            if act_type not in {s.lower() for s in cfg.enabled_sources} or not act_query:
                used_fallback = True
                non_py = [s for s in cfg.enabled_sources if s.lower() != "python"]
                if non_py:
                    act_type = non_py[0]
                    act_query = " ".join(re.findall(r"[A-Za-z0-9_-]{3,}", question)[:6])
                else:
                    act_type = "python"
                    act_query = ""

            with self._lock:
                self._activity = f"[Tool: {act_type.upper()}] {act_query[:68]}"
            self._emit_status()
            self._emit(
                {
                    "type": "tool_start",
                    "source": act_type,
                    "query": act_query,
                    "used_fallback": used_fallback,
                }
            )

            tool_res = dispatch_research_tool(
                act_type,
                act_query,
                enabled_sources=cfg.enabled_sources,
                local_docs_dir=self.local_docs_dir,
                max_chars=int(cfg.evidence_max_chars),
            )
            if not tool_res.ok and act_type != "python":
                for alt in cfg.enabled_sources:
                    if alt == act_type or alt == "python":
                        continue
                    alt_q = " ".join(re.findall(r"[A-Za-z0-9_-]{3,}", question)[:6])
                    alt_res = dispatch_research_tool(
                        alt,
                        alt_q,
                        enabled_sources=cfg.enabled_sources,
                        local_docs_dir=self.local_docs_dir,
                        max_chars=int(cfg.evidence_max_chars),
                    )
                    if alt_res.ok:
                        tool_res = alt_res
                        used_fallback = True
                        break

            self._emit(
                {
                    "type": "tool_result",
                    "source": tool_res.source,
                    "query": tool_res.query,
                    "ok": tool_res.ok,
                    "title": tool_res.title,
                    "evidence_preview": tool_res.evidence_text[:500],
                    "urls": tool_res.urls,
                    "python_exit_code": tool_res.python_exit_code,
                    "error": tool_res.error,
                    "elapsed_sec": tool_res.elapsed_sec,
                }
            )

            # If harness rescued a failed/invalid Step 1 action via fallback, clear pending Pass B buffer
            # so Step 1's broken action is NOT credited for the harness's rescued evidence!
            if used_fallback:
                self.engine.clear_pending_turn(ep_conv_id)

            # ===== STEP 2: External Evidence Ingestion (Online NTP) + Direct Synthesis + t+1 Credit =====
            with self._lock:
                self._activity = f"[Step 2] Synthesizing verified direct result ({tool_res.source.upper()})"
            self._emit_status()
            self._emit({"type": "step_start", "step": 2, "label": f"Synthesize verified direct result ({tool_res.source.upper()})"})

            step2_sys = (
                "[SIXEYES_RESEARCH_STEP2]\n"
                f"You are an autonomous research agent specializing in {pack.name}.\n"
                "You are NOT a chatbot. Synthesize a crisp, evidence-grounded direct result.\n"
                "Respond with EXACTLY these fields:\n"
                "VERDICT: CONFIRMED | REFUTED | REFINED\n"
                "DIRECT_RESULT: <1-3 dense, factual sentences directly answering the question using the evidence>\n"
                "NEXT_QUESTION: <one narrow, testable follow-up question in the same field>"
            )
            # Sanitize external evidence to strip any control tokens (<|im_end|>, <think>, etc.)
            if tool_res.ok and tool_res.evidence_text:
                step2_user = _sanitize_external_evidence(tool_res.evidence_text)
            else:
                step2_user = _sanitize_external_evidence(
                    f"External tool ({tool_res.source}) returned no evidence: {tool_res.error}"
                )

            step2_ver_box: dict[str, Any] = {}

            def _reward_step2(payload: dict[str, Any]) -> Optional[float]:
                parsed2 = parse_step2_output(payload.get("answer", ""))
                r2, v2 = verify_step2(
                    parsed2,
                    tool_result=tool_res,
                    prediction=parsed1["prediction"],
                    score_fn=payload.get("score_fn"),
                    held_out_prediction_check=bool(cfg.held_out_prediction_check),
                )
                step2_ver_box["parsed"] = parsed2
                step2_ver_box["verifier"] = v2
                return r2

            # Online NTP ingests ONLY genuine external literature/web/local evidence — NEVER errors or model Python stdout!
            step2_skip_ntp = (not tool_res.ok) or (tool_res.source == "python")
            res2 = self._run_model_turn(
                cfg=cfg,
                messages=[
                    {"role": "system", "content": step2_sys},
                    {"role": "user", "content": f"QUESTION: {question}"},
                    {"role": "assistant", "content": res1["answer"] or f"PREDICTION: {parsed1['prediction']}"},
                    {"role": "user", "content": step2_user},
                ],
                conv_id=ep_conv_id,
                skip_ntp=step2_skip_ntp,
                consolidate_slots=True,
                reward_fn=_reward_step2,
                step_num=2,
            )

            # End episode boundary cleanly so next unrelated question does not inherit this episode's Pass B buffer
            self.engine.clear_pending_turn(ep_conv_id)

            if res2["stopped"]:
                self.db.update_frontier_item(fid, status="queued")
                self._emit({"type": "episode_cancelled", "question": question})
                return {"status": "cancelled", "question": question}

            parsed2 = step2_ver_box.get("parsed") or parse_step2_output(res2["answer"])
            ver2 = step2_ver_box.get("verifier") or {"r_ext": 0.0, "notes": []}
            self._emit(
                {
                    "type": "step_update",
                    "step": 2,
                    "r_ext": ver2.get("r_ext", 0.0),
                    "verifier": ver2,
                    "online": ((res2.get("online") or {}).get("telemetry")),
                }
            )

            r_ext_1 = float(ver1.get("r_ext", 0.0))
            r_ext_2 = float(ver2.get("r_ext", 0.0))
            ol_tel = ((res2.get("online") or {}).get("telemetry")) or (self.engine.get_online_state().get("telemetry") or {})
            r_da = float(ol_tel.get("r_da", 0.0))
            r_5ht = float(ol_tel.get("r_5ht", 0.0))
            r_int = float(ol_tel.get("r_int", 0.0))

            verified = bool(tool_res.ok and r_ext_2 >= 0.35 and len(parsed2["direct_result"]) >= 25)
            if tool_res.ok or int(item["attempts"]) >= 1:
                self.db.update_frontier_item(fid, status="completed", lp_ema=0.5 * item["lp_ema"] + 0.5 * max(0.0, r_da))
            else:
                self.db.update_frontier_item(fid, status="queued", priority=max(0.1, item["priority"] * 0.6))

            finding = self.db.add_finding(
                {
                    "frontier_id": fid,
                    "pack_id": pack.pack_id,
                    "question": question,
                    "prediction": parsed1["prediction"],
                    "action_type": tool_res.source,
                    "action_query": tool_res.query,
                    "evidence_summary": tool_res.evidence_text[:600],
                    "evidence_urls": tool_res.urls,
                    "verdict": parsed2["verdict"],
                    "direct_result": parsed2["direct_result"] or res2["answer"][:400],
                    "verified": verified,
                    "r_ext": r_ext_2,
                    "r_da": r_da,
                    "r_5ht": r_5ht,
                    "r_int": r_int,
                    "nll_gain": ver2.get("nll_gain"),
                    "python_passed": ver2.get("python_passed"),
                }
            )

            added_followups: list[str] = []
            next_depth = int(item["depth"]) + 1
            if next_depth <= int(cfg.max_frontier_depth) and int(cfg.max_followups_per_episode) > 0:
                existing_qs = [
                    _content_tokens(x["question"])
                    for x in self.db.list_frontier(pack_id=pack.pack_id, limit=200)
                ]
                pack_kws = set(pack.domain_keywords)
                parent_toks = _content_tokens(question)
                for fq in parsed2["next_questions"][: int(cfg.max_followups_per_episode)]:
                    ftoks = _content_tokens(fq)
                    if len(ftoks) < 3:
                        continue
                    in_field = bool(ftoks & pack_kws) or len(ftoks & parent_toks) >= 2
                    if not in_field:
                        continue
                    if any(_jaccard(ftoks, eq) >= 0.65 for eq in existing_qs):
                        continue
                    child_lp = max(0.1, min(1.0, 0.5 * item["lp_ema"] + 0.5 * max(r_da, max(0.0, r_ext_2))))
                    added = self.db.add_frontier_item(
                        pack_id=pack.pack_id,
                        question=fq,
                        parent_id=fid,
                        depth=next_depth,
                        priority=round((0.90 ** next_depth) * child_lp, 4),
                        lp_ema=child_lp,
                    )
                    if added is not None:
                        added_followups.append(added["question"])
                        existing_qs.append(ftoks)

            graduated_opt3 = False
            if cfg.auto_graduate_option3:
                cur_ol_cfg = (self.engine.get_online_state().get("config")) or {}
                if cur_ol_cfg.get("rl_mode") == "option2":
                    n_ver = self.db.count_verified_findings(pack_id=pack.pack_id)
                    if n_ver >= int(cfg.option3_graduate_after_verified):
                        try:
                            self.engine.set_online_config({"rl_mode": "option3"})
                            graduated_opt3 = True
                            logger.info(
                                "Auto-graduated Online RL from option2 -> option3 after %d verified findings",
                                n_ver,
                            )
                        except Exception as exc:
                            logger.warning("Option 3 auto-graduation skipped: %s", exc)

            elapsed = round(time.time() - t0, 2)
            episode = self.db.add_episode(
                {
                    "frontier_id": fid,
                    "pack_id": pack.pack_id,
                    "question": question,
                    "status": "verified" if verified else ("unverified" if tool_res.ok else "tool_error"),
                    "step1": {
                        "thinking": res1["thinking"][:1000],
                        "prediction": parsed1["prediction"],
                        "action_type": parsed1["action_type"],
                        "action_query": parsed1["action_query"],
                        "used_fallback": used_fallback,
                        "r_ext": r_ext_1,
                        "verifier": ver1,
                    },
                    "tool": {
                        "source": tool_res.source,
                        "query": tool_res.query,
                        "ok": tool_res.ok,
                        "title": tool_res.title,
                        "evidence_preview": tool_res.evidence_text[:500],
                        "urls": tool_res.urls,
                        "python_exit_code": tool_res.python_exit_code,
                        "error": tool_res.error,
                        "elapsed_sec": tool_res.elapsed_sec,
                    },
                    "step2": {
                        "thinking": res2["thinking"][:1000],
                        "verdict": parsed2["verdict"],
                        "direct_result": parsed2["direct_result"],
                        "added_followups": added_followups,
                        "r_ext": r_ext_2,
                    },
                    "verifier": {
                        **ver2,
                        "verified": verified,
                        "finding_id": finding["id"],
                        "graduated_option3": graduated_opt3,
                    },
                    "online": {
                        "online_steps": ol_tel.get("online_steps", 0),
                        "r_da": r_da,
                        "r_5ht": r_5ht,
                        "r_int": r_int,
                        "r_ext": r_ext_2,
                        "ntp_loss": ol_tel.get("ntp_loss", 0.0),
                        "rl_loss": ol_tel.get("rl_loss", 0.0),
                        "t1_eval_ran": ol_tel.get("t1_eval_ran", False),
                        "open_mean": ol_tel.get("open_mean", 0.0),
                        "protected_slots_mean": ol_tel.get("protected_slots_mean", 0.0),
                    },
                    "elapsed_sec": elapsed,
                }
            )

            self._emit({"type": "episode_done", "episode": episode})

            stats_now = self.db.get_summary_stats()
            if cfg.watchdog_every > 0 and stats_now["episodes_total"] % int(cfg.watchdog_every) == 0:
                try:
                    self.run_watchdog_check(episode_num=stats_now["episodes_total"])
                except Exception as exc:
                    logger.warning("Periodic watchdog check failed (non-fatal): %s", exc)

            return episode
        except Exception:
            self.db.update_frontier_item(fid, status="queued")
            self.engine.clear_pending_turn(ep_conv_id)
            self._emit({"type": "episode_cancelled", "question": question})
            raise

    # ---------- Coherence Watchdog & Rollback ----------
    def _measure_anchor_probes(self) -> tuple[float, float]:
        nlls: list[float] = []
        opens: list[float] = []
        for prompt_p, target_p in WATCHDOG_ANCHOR_PROBES:
            m = self.engine.score_text_nll(prompt_p, target_p)
            nlls.append(float(m["nll"]))
            opens.append(float(m["open_mean"]))
        mean_nll = sum(nlls) / max(len(nlls), 1)
        mean_open = sum(opens) / max(len(opens), 1)
        return round(mean_nll, 4), round(mean_open, 2)

    def _capture_watchdog_baseline(self) -> float:
        mean_nll, _ = self._measure_anchor_probes()
        self.db.set_meta("watchdog_baseline_nll", mean_nll)
        # Ensure an initial verified healthy snapshot exists before autonomous updates begin
        if not any(s.get("healthy") for s in self.engine.list_online_snapshots()):
            try:
                self.engine.save_online_weights(tag="watchdog_baseline", healthy=True)
            except Exception as exc:
                logger.debug("Initial baseline snapshot skipped: %s", exc)
        return mean_nll

    def run_watchdog_check(self, episode_num: Optional[int] = None) -> dict[str, Any]:
        with self._lock:
            prev_act = self._activity
            cfg = self.cfg
            self._activity = "Running Coherence Watchdog anchor check"
        try:
            probe_nll, open_mean = self._measure_anchor_probes()
            baseline = self.db.get_meta("watchdog_baseline_nll")
            if baseline is None:
                baseline = probe_nll
                self.db.set_meta("watchdog_baseline_nll", baseline)
            baseline_f = float(baseline)
            drift = round(probe_nll - baseline_f, 4)
            ep_n = episode_num if episode_num is not None else self.db.get_summary_stats()["episodes_total"]

            is_finite = math.isfinite(probe_nll) and math.isfinite(drift)
            healthy = bool(is_finite and drift <= float(cfg.watchdog_nll_max_drift))
            rolled_back = False
            snap_name = ""
            detail = "Anchor coherence within threshold"

            if healthy:
                try:
                    self.engine.save_online_weights(tag="watchdog_healthy", healthy=True)
                    snaps = self.engine.list_online_snapshots()
                    if snaps:
                        snap_name = snaps[0]["snapshot_dir"]
                    detail = f"Healthy (drift {drift:+.4f} <= {cfg.watchdog_nll_max_drift}); saved snapshot {snap_name}"
                except Exception as exc:
                    detail = f"Healthy (drift {drift:+.4f}); snapshot save skipped: {exc}"
            else:
                detail = f"Coherence drift alert ({drift:+.4f} > {cfg.watchdog_nll_max_drift})"
                try:
                    rb = self.engine.rollback_online_weights(preserve_config=True)
                    rolled_back = True
                    snap_name = str(rb.get("snapshot_dir", ""))
                    detail += f"; auto-rolled back to {snap_name}"
                except Exception as exc:
                    detail += f"; rollback unavailable: {exc}"

            rec = self.db.add_watchdog_run(
                episode_num=ep_n,
                probe_nll=probe_nll,
                baseline_nll=baseline_f,
                drift=drift,
                open_mean=open_mean,
                healthy=healthy,
                rolled_back=rolled_back,
                snapshot_name=snap_name,
                detail=detail,
            )
            self._emit({"type": "watchdog", "run": rec})
            return rec
        finally:
            with self._lock:
                self._activity = prev_act
            self._emit_status()

    def _get_cached_local_docs(self) -> list[dict[str, Any]]:
        now = time.monotonic()
        ts, docs = self._local_docs_cache
        if now - ts >= 15.0:
            docs = list_local_docs(self.local_docs_dir, max_files=50)
            self._local_docs_cache = (now, docs)
        return docs

    # ---------- Full State Snapshot for API / UI ----------
    def get_status(self) -> dict[str, Any]:
        with self._lock:
            st = self._state
            act = self._activity
            err = self._last_error
            ep_run = self._episodes_this_run
            cfg = self.cfg
        pack = get_seed_pack(cfg.active_pack)
        return {
            "state": st,
            "activity": act,
            "last_error": err,
            "episodes_this_run": ep_run,
            "config": cfg.to_dict(),
            "active_pack": pack.to_dict(),
            "seed_packs": list_seed_packs(),
            "stats": self.db.get_summary_stats(pack_id=pack.pack_id),
            "global_stats": self.db.get_summary_stats(),
            "frontier": self.db.list_frontier(pack_id=pack.pack_id, limit=50),
            "findings": self.db.list_findings(pack_id=pack.pack_id, limit=40),
            "episodes": self.db.list_episodes(pack_id=pack.pack_id, limit=20),
            "watchdog": {
                "baseline_nll": self.db.get_meta("watchdog_baseline_nll"),
                "runs": self.db.list_watchdog_runs(limit=10),
            },
            "snapshots": self.engine.list_online_snapshots(),
            "local_docs_dir": str(self.local_docs_dir),
            "local_docs": self._get_cached_local_docs(),
        }
