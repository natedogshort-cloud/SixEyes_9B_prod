from __future__ import annotations

import json
import sqlite3
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Optional


class ChatDB:
    """SQLite chat store (WAL mode) persisted on RunPod /workspace."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        conn.execute("PRAGMA busy_timeout=5000;")
        return conn

    def _init_schema(self) -> None:
        with self._lock, self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS conversations (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    system_prompt TEXT NOT NULL DEFAULT '',
                    settings_json TEXT NOT NULL DEFAULT '{}',
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    conversation_id TEXT NOT NULL,
                    role TEXT NOT NULL CHECK(role IN ('user', 'assistant', 'system')),
                    content TEXT NOT NULL,
                    meta_json TEXT NOT NULL DEFAULT '{}',
                    created_at REAL NOT NULL,
                    FOREIGN KEY (conversation_id) REFERENCES conversations(id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_conversations_updated
                    ON conversations(updated_at DESC);

                CREATE INDEX IF NOT EXISTS idx_messages_conv_id
                    ON messages(conversation_id, id);
                """
            )

    @staticmethod
    def _row_to_conv(row: sqlite3.Row, message_count: Optional[int] = None) -> dict[str, Any]:
        out: dict[str, Any] = {
            "id": row["id"],
            "title": row["title"],
            "system_prompt": row["system_prompt"],
            "settings": json.loads(row["settings_json"] or "{}"),
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }
        if message_count is not None:
            out["message_count"] = message_count
        return out

    @staticmethod
    def _row_to_msg(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "id": row["id"],
            "conversation_id": row["conversation_id"],
            "role": row["role"],
            "content": row["content"],
            "meta": json.loads(row["meta_json"] or "{}"),
            "created_at": row["created_at"],
        }

    def list_conversations(self, query: str = "") -> list[dict[str, Any]]:
        q = query.strip()
        with self._lock, self._connect() as conn:
            if q:
                like = f"%{q}%"
                rows = conn.execute(
                    """
                    SELECT c.*,
                           (SELECT COUNT(*) FROM messages m WHERE m.conversation_id = c.id) AS msg_count
                    FROM conversations c
                    WHERE c.title LIKE ?
                       OR EXISTS (
                           SELECT 1 FROM messages m
                           WHERE m.conversation_id = c.id AND m.content LIKE ?
                       )
                    ORDER BY c.updated_at DESC
                    """,
                    (like, like),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT c.*,
                           (SELECT COUNT(*) FROM messages m WHERE m.conversation_id = c.id) AS msg_count
                    FROM conversations c
                    ORDER BY c.updated_at DESC
                    """
                ).fetchall()
            return [self._row_to_conv(r, message_count=r["msg_count"]) for r in rows]

    def create_conversation(
        self,
        title: str = "New chat",
        system_prompt: str = "",
        settings: Optional[dict[str, Any]] = None,
        conv_id: Optional[str] = None,
    ) -> dict[str, Any]:
        now = time.time()
        cid = conv_id or uuid.uuid4().hex
        settings_json = json.dumps(settings or {})
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO conversations (id, title, system_prompt, settings_json, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (cid, title, system_prompt, settings_json, now, now),
            )
            row = conn.execute(
                "SELECT * FROM conversations WHERE id = ?", (cid,)
            ).fetchone()
            out = self._row_to_conv(row, message_count=0)
            out["messages"] = []
            return out

    def get_conversation(self, conv_id: str) -> Optional[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM conversations WHERE id = ?", (conv_id,)
            ).fetchone()
            if row is None:
                return None
            msgs = conn.execute(
                "SELECT * FROM messages WHERE conversation_id = ? ORDER BY id ASC",
                (conv_id,),
            ).fetchall()
            out = self._row_to_conv(row, message_count=len(msgs))
            out["messages"] = [self._row_to_msg(m) for m in msgs]
            return out

    def update_conversation(
        self,
        conv_id: str,
        title: Optional[str] = None,
        system_prompt: Optional[str] = None,
        settings: Optional[dict[str, Any]] = None,
    ) -> Optional[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM conversations WHERE id = ?", (conv_id,)
            ).fetchone()
            if row is None:
                return None
            new_title = title if title is not None else row["title"]
            new_sys = system_prompt if system_prompt is not None else row["system_prompt"]
            new_settings = (
                json.dumps(settings) if settings is not None else row["settings_json"]
            )
            now = time.time()
            conn.execute(
                """
                UPDATE conversations
                SET title = ?, system_prompt = ?, settings_json = ?, updated_at = ?
                WHERE id = ?
                """,
                (new_title, new_sys, new_settings, now, conv_id),
            )
            updated = conn.execute(
                "SELECT * FROM conversations WHERE id = ?", (conv_id,)
            ).fetchone()
            return self._row_to_conv(updated)

    def delete_conversation(self, conv_id: str) -> bool:
        with self._lock, self._connect() as conn:
            cur = conn.execute("DELETE FROM conversations WHERE id = ?", (conv_id,))
            return cur.rowcount > 0

    def add_message(
        self,
        conv_id: str,
        role: str,
        content: str,
        meta: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        now = time.time()
        meta_json = json.dumps(meta or {})
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO messages (conversation_id, role, content, meta_json, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (conv_id, role, content, meta_json, now),
            )
            conn.execute(
                "UPDATE conversations SET updated_at = ? WHERE id = ?",
                (now, conv_id),
            )
            row = conn.execute(
                "SELECT * FROM messages WHERE id = ?", (cur.lastrowid,)
            ).fetchone()
            return self._row_to_msg(row)

    def delete_last_assistant_message(self, conv_id: str) -> bool:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                """
                SELECT id, role FROM messages
                WHERE conversation_id = ?
                ORDER BY id DESC LIMIT 1
                """,
                (conv_id,),
            ).fetchone()
            if row is None or row["role"] != "assistant":
                return False
            conn.execute("DELETE FROM messages WHERE id = ?", (row["id"],))
            conn.execute(
                "UPDATE conversations SET updated_at = ? WHERE id = ?",
                (time.time(), conv_id),
            )
            return True

    def truncate_from_message(self, conv_id: str, message_id: int) -> int:
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                "DELETE FROM messages WHERE conversation_id = ? AND id >= ?",
                (conv_id, message_id),
            )
            conn.execute(
                "UPDATE conversations SET updated_at = ? WHERE id = ?",
                (time.time(), conv_id),
            )
            return cur.rowcount

    def export_data(self, conv_id: Optional[str] = None) -> dict[str, Any]:
        with self._lock, self._connect() as conn:
            if conv_id:
                convs = conn.execute(
                    "SELECT * FROM conversations WHERE id = ?", (conv_id,)
                ).fetchall()
            else:
                convs = conn.execute(
                    "SELECT * FROM conversations ORDER BY updated_at DESC"
                ).fetchall()

            items = []
            for c in convs:
                msgs = conn.execute(
                    "SELECT * FROM messages WHERE conversation_id = ? ORDER BY id ASC",
                    (c["id"],),
                ).fetchall()
                item = self._row_to_conv(c, message_count=len(msgs))
                item["messages"] = [
                    {
                        "role": m["role"],
                        "content": m["content"],
                        "meta": json.loads(m["meta_json"] or "{}"),
                        "created_at": m["created_at"],
                    }
                    for m in msgs
                ]
                items.append(item)

            return {
                "version": 1,
                "app": "sixeyes-9b5.1-chat",
                "exported_at": time.time(),
                "conversations": items,
            }

    def import_data(self, payload: dict[str, Any]) -> dict[str, int]:
        conversations = payload.get("conversations")
        if not isinstance(conversations, list):
            raise ValueError("Invalid backup JSON: expected a 'conversations' list.")

        imported = 0
        skipped = 0
        now = time.time()

        with self._lock, self._connect() as conn:
            for item in conversations:
                if not isinstance(item, dict):
                    skipped += 1
                    continue
                cid = str(item.get("id") or uuid.uuid4().hex)
                existing = conn.execute(
                    "SELECT id FROM conversations WHERE id = ?", (cid,)
                ).fetchone()
                if existing is not None:
                    # Check if message count matches; if identical ID exists, skip to stay idempotent
                    skipped += 1
                    continue

                title = str(item.get("title") or "Imported chat")[:200]
                system_prompt = str(item.get("system_prompt") or "")
                settings_obj = item.get("settings")
                if not isinstance(settings_obj, dict):
                    settings_obj = {}
                created_at = float(item.get("created_at") or now)
                updated_at = float(item.get("updated_at") or created_at)

                conn.execute(
                    """
                    INSERT INTO conversations (id, title, system_prompt, settings_json, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        cid,
                        title,
                        system_prompt,
                        json.dumps(settings_obj),
                        created_at,
                        updated_at,
                    ),
                )

                msgs = item.get("messages") or []
                if isinstance(msgs, list):
                    for m in msgs:
                        if not isinstance(m, dict):
                            continue
                        role = str(m.get("role", ""))
                        if role not in ("user", "assistant", "system"):
                            continue
                        content = str(m.get("content", ""))
                        meta = m.get("meta") if isinstance(m.get("meta"), dict) else {}
                        m_created = float(m.get("created_at") or created_at)
                        conn.execute(
                            """
                            INSERT INTO messages (conversation_id, role, content, meta_json, created_at)
                            VALUES (?, ?, ?, ?, ?)
                            """,
                            (cid, role, content, json.dumps(meta), m_created),
                        )

                imported += 1

        return {"imported": imported, "skipped": skipped}
