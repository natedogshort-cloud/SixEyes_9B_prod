from __future__ import annotations

import contextlib
import json
import math
import sqlite3
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Iterator, Optional


def _safe_float(val: Any, default: float = 0.0) -> float:
    try:
        fv = float(val)
        return fv if math.isfinite(fv) else float(default)
    except (TypeError, ValueError):
        return float(default)


def _safe_opt_float(val: Any) -> Optional[float]:
    if val is None:
        return None
    try:
        fv = float(val)
        return fv if math.isfinite(fv) else None
    except (TypeError, ValueError):
        return None


class ResearchDB:
    """Thread-safe SQLite store (WAL mode) for the autonomous research agent's frontier, findings, episodes & watchdog."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_schema()

    @contextlib.contextmanager
    def _connect(self, *, init_wal: bool = False) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0)
        try:
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA busy_timeout=5000;")
            if init_wal:
                conn.execute("PRAGMA journal_mode=WAL;")
            with conn:
                yield conn
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._lock, self._connect(init_wal=True) as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS research_meta (
                    key TEXT PRIMARY KEY,
                    value_json TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS frontier (
                    id TEXT PRIMARY KEY,
                    pack_id TEXT NOT NULL,
                    question TEXT NOT NULL,
                    parent_id TEXT,
                    depth INTEGER NOT NULL DEFAULT 0,
                    status TEXT NOT NULL DEFAULT 'queued'
                        CHECK(status IN ('queued', 'active', 'completed', 'pruned')),
                    priority REAL NOT NULL DEFAULT 0.5,
                    surprisal_est REAL,
                    open_mean_est REAL,
                    lp_ema REAL NOT NULL DEFAULT 0.5,
                    attempts INTEGER NOT NULL DEFAULT 0,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS findings (
                    id TEXT PRIMARY KEY,
                    frontier_id TEXT,
                    pack_id TEXT NOT NULL,
                    question TEXT NOT NULL,
                    prediction TEXT NOT NULL DEFAULT '',
                    action_type TEXT NOT NULL DEFAULT '',
                    action_query TEXT NOT NULL DEFAULT '',
                    evidence_summary TEXT NOT NULL DEFAULT '',
                    evidence_urls_json TEXT NOT NULL DEFAULT '[]',
                    verdict TEXT NOT NULL DEFAULT 'REFINED',
                    direct_result TEXT NOT NULL DEFAULT '',
                    verified INTEGER NOT NULL DEFAULT 0,
                    r_ext REAL NOT NULL DEFAULT 0.0,
                    r_da REAL NOT NULL DEFAULT 0.0,
                    r_5ht REAL NOT NULL DEFAULT 0.0,
                    r_int REAL NOT NULL DEFAULT 0.0,
                    nll_gain REAL,
                    python_passed INTEGER,
                    created_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS episodes (
                    id TEXT PRIMARY KEY,
                    frontier_id TEXT,
                    pack_id TEXT NOT NULL,
                    question TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'ok',
                    step1_json TEXT NOT NULL DEFAULT '{}',
                    tool_json TEXT NOT NULL DEFAULT '{}',
                    step2_json TEXT NOT NULL DEFAULT '{}',
                    verifier_json TEXT NOT NULL DEFAULT '{}',
                    online_json TEXT NOT NULL DEFAULT '{}',
                    elapsed_sec REAL NOT NULL DEFAULT 0.0,
                    created_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS watchdog_runs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    episode_num INTEGER NOT NULL DEFAULT 0,
                    probe_nll REAL NOT NULL,
                    baseline_nll REAL NOT NULL,
                    drift REAL NOT NULL,
                    open_mean REAL NOT NULL,
                    healthy INTEGER NOT NULL DEFAULT 1,
                    rolled_back INTEGER NOT NULL DEFAULT 0,
                    snapshot_name TEXT NOT NULL DEFAULT '',
                    detail TEXT NOT NULL DEFAULT '',
                    created_at REAL NOT NULL
                );

                CREATE UNIQUE INDEX IF NOT EXISTS idx_frontier_pack_q_lower
                    ON frontier(pack_id, lower(question));
                CREATE INDEX IF NOT EXISTS idx_frontier_pack_status
                    ON frontier(pack_id, status, priority DESC);
                CREATE INDEX IF NOT EXISTS idx_findings_pack_created
                    ON findings(pack_id, created_at DESC);
                CREATE INDEX IF NOT EXISTS idx_episodes_created
                    ON episodes(created_at DESC);
                CREATE INDEX IF NOT EXISTS idx_episodes_pack_created
                    ON episodes(pack_id, created_at DESC);
                """
            )

    # ---------- Key-value metadata (config, watchdog baseline) ----------
    def get_meta(self, key: str, default: Any = None) -> Any:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT value_json FROM research_meta WHERE key = ?", (key,)).fetchone()
            if row is None:
                return default
            try:
                return json.loads(row["value_json"])
            except Exception:
                return default

    def set_meta(self, key: str, value: Any) -> None:
        payload = json.dumps(value, ensure_ascii=False, allow_nan=False)
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO research_meta (key, value_json) VALUES (?, ?)
                ON CONFLICT(key) DO UPDATE SET value_json = excluded.value_json
                """,
                (key, payload),
            )

    def delete_meta(self, key: str) -> None:
        with self._lock, self._connect() as conn:
            conn.execute("DELETE FROM research_meta WHERE key = ?", (key,))

    # ---------- Frontier ----------
    @staticmethod
    def _row_to_frontier(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "id": row["id"],
            "pack_id": row["pack_id"],
            "question": row["question"],
            "parent_id": row["parent_id"],
            "depth": int(row["depth"]),
            "status": row["status"],
            "priority": round(_safe_float(row["priority"], 0.5), 4),
            "surprisal_est": None if row["surprisal_est"] is None else round(_safe_float(row["surprisal_est"]), 4),
            "open_mean_est": None if row["open_mean_est"] is None else round(_safe_float(row["open_mean_est"]), 2),
            "lp_ema": round(_safe_float(row["lp_ema"], 0.5), 4),
            "attempts": int(row["attempts"]),
            "created_at": _safe_float(row["created_at"]),
            "updated_at": _safe_float(row["updated_at"]),
        }

    def add_frontier_item(
        self,
        *,
        pack_id: str,
        question: str,
        parent_id: Optional[str] = None,
        depth: int = 0,
        priority: float = 0.5,
        lp_ema: float = 0.5,
    ) -> Optional[dict[str, Any]]:
        q_clean = " ".join((question or "").strip().split())
        if len(q_clean) < 12:
            return None
        now = time.time()
        fid = uuid.uuid4().hex[:12]
        with self._lock, self._connect() as conn:
            try:
                conn.execute(
                    """
                    INSERT INTO frontier (
                        id, pack_id, question, parent_id, depth, status,
                        priority, lp_ema, attempts, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, 'queued', ?, ?, 0, ?, ?)
                    """,
                    (
                        fid,
                        pack_id,
                        q_clean,
                        parent_id,
                        int(depth),
                        _safe_float(priority, 0.5),
                        _safe_float(lp_ema, 0.5),
                        now,
                        now,
                    ),
                )
            except sqlite3.IntegrityError:
                return None
            row = conn.execute("SELECT * FROM frontier WHERE id = ?", (fid,)).fetchone()
            return self._row_to_frontier(row)

    def ensure_pack_seeded(self, pack_id: str, seeds: tuple[str, ...] | list[str], *, force: bool = False) -> int:
        """Atomically seed a pack in a single transaction (no-op if already populated unless force=True)."""
        now = time.time()
        added = 0
        with self._lock, self._connect() as conn:
            if not force:
                cnt = conn.execute(
                    "SELECT COUNT(*) AS c FROM frontier WHERE pack_id = ?", (pack_id,)
                ).fetchone()["c"]
                if cnt > 0:
                    return 0
            for idx, q in enumerate(seeds):
                q_clean = " ".join((q or "").strip().split())
                if len(q_clean) < 12:
                    continue
                fid = uuid.uuid4().hex[:12]
                # Neutral 0.50 priority for unscored seeds so curiosity-scored items outrank unscored ones cleanly
                cur = conn.execute(
                    """
                    INSERT OR IGNORE INTO frontier (
                        id, pack_id, question, parent_id, depth, status,
                        priority, lp_ema, attempts, created_at, updated_at
                    ) VALUES (?, ?, ?, NULL, 0, 'queued', ?, 0.5, 0, ?, ?)
                    """,
                    (fid, pack_id, q_clean, round(0.50 - 0.005 * idx, 4), now, now),
                )
                if cur.rowcount > 0:
                    added += 1
        return added

    def list_frontier(
        self,
        pack_id: Optional[str] = None,
        status: Optional[str] = None,
        limit: int = 60,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if pack_id:
            clauses.append("pack_id = ?")
            params.append(pack_id)
        if status:
            clauses.append("status = ?")
            params.append(status)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(int(limit))
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT * FROM frontier
                {where}
                ORDER BY
                    CASE status WHEN 'active' THEN 0 WHEN 'queued' THEN 1 WHEN 'completed' THEN 2 ELSE 3 END,
                    priority DESC,
                    created_at ASC
                LIMIT ?
                """,
                params,
            ).fetchall()
            return [self._row_to_frontier(r) for r in rows]

    def update_frontier_item(
        self,
        item_id: str,
        *,
        status: Optional[str] = None,
        priority: Optional[float] = None,
        surprisal_est: Optional[float] = None,
        open_mean_est: Optional[float] = None,
        lp_ema: Optional[float] = None,
        inc_attempts: bool = False,
    ) -> Optional[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM frontier WHERE id = ?", (item_id,)).fetchone()
            if row is None:
                return None
            new_status = status if status is not None else row["status"]
            new_prio = _safe_float(priority, row["priority"]) if priority is not None else _safe_float(row["priority"], 0.5)
            new_surp = _safe_opt_float(surprisal_est) if surprisal_est is not None else row["surprisal_est"]
            new_open = _safe_opt_float(open_mean_est) if open_mean_est is not None else row["open_mean_est"]
            new_lp = _safe_float(lp_ema, row["lp_ema"]) if lp_ema is not None else _safe_float(row["lp_ema"], 0.5)
            new_att = int(row["attempts"]) + (1 if inc_attempts else 0)
            now = time.time()
            conn.execute(
                """
                UPDATE frontier
                SET status = ?, priority = ?, surprisal_est = ?, open_mean_est = ?,
                    lp_ema = ?, attempts = ?, updated_at = ?
                WHERE id = ?
                """,
                (new_status, new_prio, new_surp, new_open, new_lp, new_att, now, item_id),
            )
            upd = conn.execute("SELECT * FROM frontier WHERE id = ?", (item_id,)).fetchone()
            return self._row_to_frontier(upd)

    def delete_frontier_item(self, item_id: str) -> str:
        """Delete a frontier item. Returns 'deleted', 'not_found', or 'active' (blocks deleting running item)."""
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT status FROM frontier WHERE id = ?", (item_id,)).fetchone()
            if row is None:
                return "not_found"
            if row["status"] == "active":
                return "active"
            conn.execute("DELETE FROM frontier WHERE id = ?", (item_id,))
            return "deleted"

    def recover_stuck_active(self) -> int:
        """Reset any items left in 'active' after an abrupt server restart back to 'queued'."""
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                "UPDATE frontier SET status = 'queued', updated_at = ? WHERE status = 'active'",
                (time.time(),),
            )
            return cur.rowcount

    # ---------- Findings ----------
    @staticmethod
    def _row_to_finding(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "id": row["id"],
            "frontier_id": row["frontier_id"],
            "pack_id": row["pack_id"],
            "question": row["question"],
            "prediction": row["prediction"],
            "action_type": row["action_type"],
            "action_query": row["action_query"],
            "evidence_summary": row["evidence_summary"],
            "evidence_urls": json.loads(row["evidence_urls_json"] or "[]"),
            "verdict": row["verdict"],
            "direct_result": row["direct_result"],
            "verified": bool(row["verified"]),
            "r_ext": round(_safe_float(row["r_ext"]), 4),
            "r_da": round(_safe_float(row["r_da"]), 4),
            "r_5ht": round(_safe_float(row["r_5ht"]), 4),
            "r_int": round(_safe_float(row["r_int"]), 4),
            "nll_gain": None if row["nll_gain"] is None else round(_safe_float(row["nll_gain"]), 4),
            "python_passed": None if row["python_passed"] is None else bool(row["python_passed"]),
            "created_at": _safe_float(row["created_at"]),
        }

    def add_finding(self, payload: dict[str, Any]) -> dict[str, Any]:
        fid = uuid.uuid4().hex[:12]
        now = time.time()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO findings (
                    id, frontier_id, pack_id, question, prediction, action_type, action_query,
                    evidence_summary, evidence_urls_json, verdict, direct_result, verified,
                    r_ext, r_da, r_5ht, r_int, nll_gain, python_passed, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    fid,
                    payload.get("frontier_id"),
                    str(payload.get("pack_id", "")),
                    str(payload.get("question", "")),
                    str(payload.get("prediction", "")),
                    str(payload.get("action_type", "")),
                    str(payload.get("action_query", "")),
                    str(payload.get("evidence_summary", "")),
                    json.dumps(payload.get("evidence_urls") or [], ensure_ascii=False),
                    str(payload.get("verdict", "REFINED")),
                    str(payload.get("direct_result", "")),
                    1 if payload.get("verified") else 0,
                    _safe_float(payload.get("r_ext", 0.0)),
                    _safe_float(payload.get("r_da", 0.0)),
                    _safe_float(payload.get("r_5ht", 0.0)),
                    _safe_float(payload.get("r_int", 0.0)),
                    _safe_opt_float(payload.get("nll_gain")),
                    None if payload.get("python_passed") is None else (1 if payload["python_passed"] else 0),
                    now,
                ),
            )
            row = conn.execute("SELECT * FROM findings WHERE id = ?", (fid,)).fetchone()
            return self._row_to_finding(row)

    def list_findings(
        self,
        pack_id: Optional[str] = None,
        verified_only: bool = False,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if pack_id:
            clauses.append("pack_id = ?")
            params.append(pack_id)
        if verified_only:
            clauses.append("verified = 1")
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(int(limit))
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                f"SELECT * FROM findings {where} ORDER BY created_at DESC LIMIT ?",
                params,
            ).fetchall()
            return [self._row_to_finding(r) for r in rows]

    def count_verified_findings(self, pack_id: Optional[str] = None) -> int:
        with self._lock, self._connect() as conn:
            if pack_id:
                row = conn.execute(
                    "SELECT COUNT(*) AS c FROM findings WHERE pack_id = ? AND verified = 1",
                    (pack_id,),
                ).fetchone()
            else:
                row = conn.execute("SELECT COUNT(*) AS c FROM findings WHERE verified = 1").fetchone()
            return int(row["c"])

    # ---------- Episodes ----------
    @staticmethod
    def _row_to_episode(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "id": row["id"],
            "frontier_id": row["frontier_id"],
            "pack_id": row["pack_id"],
            "question": row["question"],
            "status": row["status"],
            "step1": json.loads(row["step1_json"] or "{}"),
            "tool": json.loads(row["tool_json"] or "{}"),
            "step2": json.loads(row["step2_json"] or "{}"),
            "verifier": json.loads(row["verifier_json"] or "{}"),
            "online": json.loads(row["online_json"] or "{}"),
            "elapsed_sec": round(_safe_float(row["elapsed_sec"]), 2),
            "created_at": _safe_float(row["created_at"]),
        }

    def add_episode(self, payload: dict[str, Any]) -> dict[str, Any]:
        eid = uuid.uuid4().hex[:12]
        now = time.time()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO episodes (
                    id, frontier_id, pack_id, question, status,
                    step1_json, tool_json, step2_json, verifier_json, online_json,
                    elapsed_sec, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    eid,
                    payload.get("frontier_id"),
                    str(payload.get("pack_id", "")),
                    str(payload.get("question", "")),
                    str(payload.get("status", "ok")),
                    json.dumps(payload.get("step1") or {}, ensure_ascii=False),
                    json.dumps(payload.get("tool") or {}, ensure_ascii=False),
                    json.dumps(payload.get("step2") or {}, ensure_ascii=False),
                    json.dumps(payload.get("verifier") or {}, ensure_ascii=False),
                    json.dumps(payload.get("online") or {}, ensure_ascii=False),
                    _safe_float(payload.get("elapsed_sec", 0.0)),
                    now,
                ),
            )
            row = conn.execute("SELECT * FROM episodes WHERE id = ?", (eid,)).fetchone()
            return self._row_to_episode(row)

    def list_episodes(self, pack_id: Optional[str] = None, limit: int = 25) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            if pack_id:
                rows = conn.execute(
                    "SELECT * FROM episodes WHERE pack_id = ? ORDER BY created_at DESC LIMIT ?",
                    (pack_id, int(limit)),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM episodes ORDER BY created_at DESC LIMIT ?",
                    (int(limit),),
                ).fetchall()
            return [self._row_to_episode(r) for r in rows]

    # ---------- Watchdog ----------
    @staticmethod
    def _row_to_watchdog(r: sqlite3.Row) -> dict[str, Any]:
        return {
            "id": int(r["id"]),
            "episode_num": int(r["episode_num"]),
            "probe_nll": round(_safe_float(r["probe_nll"]), 4),
            "baseline_nll": round(_safe_float(r["baseline_nll"]), 4),
            "drift": round(_safe_float(r["drift"]), 4),
            "open_mean": round(_safe_float(r["open_mean"]), 2),
            "healthy": bool(r["healthy"]),
            "rolled_back": bool(r["rolled_back"]),
            "snapshot_name": r["snapshot_name"],
            "detail": r["detail"],
            "created_at": _safe_float(r["created_at"]),
        }

    def add_watchdog_run(
        self,
        *,
        episode_num: int,
        probe_nll: float,
        baseline_nll: float,
        drift: float,
        open_mean: float,
        healthy: bool,
        rolled_back: bool,
        snapshot_name: str = "",
        detail: str = "",
    ) -> dict[str, Any]:
        now = time.time()
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO watchdog_runs (
                    episode_num, probe_nll, baseline_nll, drift, open_mean,
                    healthy, rolled_back, snapshot_name, detail, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    int(episode_num),
                    _safe_float(probe_nll),
                    _safe_float(baseline_nll),
                    _safe_float(drift),
                    _safe_float(open_mean),
                    1 if healthy else 0,
                    1 if rolled_back else 0,
                    str(snapshot_name),
                    str(detail),
                    now,
                ),
            )
            row = conn.execute("SELECT * FROM watchdog_runs WHERE id = ?", (cur.lastrowid,)).fetchone()
            return self._row_to_watchdog(row)

    def list_watchdog_runs(self, limit: int = 15) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM watchdog_runs ORDER BY id DESC LIMIT ?", (int(limit),)
            ).fetchall()
            return [self._row_to_watchdog(r) for r in rows]

    def _stats_on_conn(self, conn: sqlite3.Connection, pack_id: Optional[str] = None) -> dict[str, Any]:
        if pack_id:
            ep_c = conn.execute("SELECT COUNT(*) AS c FROM episodes WHERE pack_id = ?", (pack_id,)).fetchone()["c"]
            f_row = conn.execute(
                "SELECT COUNT(*) AS total, SUM(verified) AS ver, AVG(r_ext) AS avg_ext FROM findings WHERE pack_id = ?",
                (pack_id,),
            ).fetchone()
            q_c = conn.execute(
                "SELECT COUNT(*) AS c FROM frontier WHERE pack_id = ? AND status = 'queued'",
                (pack_id,),
            ).fetchone()["c"]
        else:
            ep_c = conn.execute("SELECT COUNT(*) AS c FROM episodes").fetchone()["c"]
            f_row = conn.execute(
                "SELECT COUNT(*) AS total, SUM(verified) AS ver, AVG(r_ext) AS avg_ext FROM findings"
            ).fetchone()
            q_c = conn.execute("SELECT COUNT(*) AS c FROM frontier WHERE status = 'queued'").fetchone()["c"]
        return {
            "episodes_total": int(ep_c),
            "findings_total": int(f_row["total"] or 0),
            "verified_findings": int(f_row["ver"] or 0),
            "avg_r_ext": round(_safe_float(f_row["avg_ext"]), 4) if f_row["avg_ext"] is not None else 0.0,
            "frontier_queued": int(q_c),
        }

    def get_summary_stats(self, pack_id: Optional[str] = None) -> dict[str, Any]:
        with self._lock, self._connect() as conn:
            return self._stats_on_conn(conn, pack_id=pack_id)

    def reset_all(self, pack_id: Optional[str] = None) -> None:
        with self._lock, self._connect() as conn:
            if pack_id:
                conn.execute("DELETE FROM frontier WHERE pack_id = ?", (pack_id,))
                conn.execute("DELETE FROM findings WHERE pack_id = ?", (pack_id,))
                conn.execute("DELETE FROM episodes WHERE pack_id = ?", (pack_id,))
            else:
                conn.execute("DELETE FROM frontier")
                conn.execute("DELETE FROM findings")
                conn.execute("DELETE FROM episodes")
                conn.execute("DELETE FROM watchdog_runs")
                conn.execute("DELETE FROM research_meta WHERE key = 'watchdog_baseline_nll'")

    def export_notebook(self, pack_id: Optional[str] = None, limit: int = 1000) -> dict[str, Any]:
        """Consistent single-transaction snapshot export of findings, frontier, episodes & watchdog runs."""
        with self._lock, self._connect() as conn:
            stats = self._stats_on_conn(conn, pack_id=pack_id)
            if pack_id:
                f_rows = conn.execute(
                    "SELECT * FROM findings WHERE pack_id = ? ORDER BY created_at DESC LIMIT ?",
                    (pack_id, limit),
                ).fetchall()
                q_rows = conn.execute(
                    "SELECT * FROM frontier WHERE pack_id = ? ORDER BY priority DESC, created_at ASC LIMIT ?",
                    (pack_id, limit),
                ).fetchall()
                e_rows = conn.execute(
                    "SELECT * FROM episodes WHERE pack_id = ? ORDER BY created_at DESC LIMIT ?",
                    (pack_id, limit),
                ).fetchall()
            else:
                f_rows = conn.execute("SELECT * FROM findings ORDER BY created_at DESC LIMIT ?", (limit,)).fetchall()
                q_rows = conn.execute("SELECT * FROM frontier ORDER BY priority DESC, created_at ASC LIMIT ?", (limit,)).fetchall()
                e_rows = conn.execute("SELECT * FROM episodes ORDER BY created_at DESC LIMIT ?", (limit,)).fetchall()
            w_rows = conn.execute("SELECT * FROM watchdog_runs ORDER BY id DESC LIMIT 100").fetchall()

            return {
                "version": 1,
                "app": "sixeyes-9b5.1-autonomous-research",
                "exported_at": time.time(),
                "pack_id": pack_id,
                "stats": stats,
                "truncated": (len(f_rows) >= limit or len(q_rows) >= limit or len(e_rows) >= limit),
                "findings": [self._row_to_finding(r) for r in f_rows],
                "frontier": [self._row_to_frontier(r) for r in q_rows],
                "episodes": [self._row_to_episode(r) for r in e_rows],
                "watchdog_runs": [self._row_to_watchdog(r) for r in w_rows],
            }
