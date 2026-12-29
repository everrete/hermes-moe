from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any


SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("OPENAI_KEY", re.compile(r"\bsk-[A-Za-z0-9_-]{20,}\b")),
    ("GITHUB_TOKEN", re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b")),
    ("AWS_KEY", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("PRIVATE_KEY", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]+?-----END [A-Z ]*PRIVATE KEY-----")),
    ("BEARER_TOKEN", re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._\-]{20,}")),
    ("ENV_SECRET", re.compile(r"(?i)\b(?:api_key|secret_key|password|passwd|token|seed_phrase)\s*[:=]\s*['\"]?[^\s'\"]{8,}")),
)


def scrub_secrets(text: str) -> tuple[str, bool]:
    redacted = False
    out = text
    for label, pattern in SECRET_PATTERNS:
        new_out, count = pattern.subn(f"<REDACTED:{label}>", out)
        if count:
            redacted = True
            out = new_out
    return out, redacted


def cluster_key(prompt: str) -> str:
    norm = re.sub(r"\s+", " ", prompt.strip().lower())
    norm = re.sub(r"\b\d+\b", "<N>", norm)
    tokens = [t for t in re.findall(r"[a-z0-9_]+", norm) if len(t) > 2][:12]
    sig = " ".join(sorted(set(tokens))) or norm[:64]
    return hashlib.sha1(sig.encode("utf-8")).hexdigest()[:16]


@dataclass
class Trace:
    id: int
    created_at: float
    session_id: str
    cluster: str
    prompt: str
    steps: list[dict[str, Any]]
    final_response: str
    outcome: str
    user_correction: str | None
    promoted: bool


@dataclass
class Lesson:
    id: int
    created_at: float
    trace_id: int | None
    kind: str
    source_outcome: str
    prompt: str
    chosen: str
    rejected: str | None
    probe_prompt: str
    active: bool


STOPWORDS: frozenset[str] = frozenset({
    "the", "and", "for", "with", "that", "this", "from", "what", "when", "where",
    "which", "how", "does", "should", "can", "you", "your", "our", "use", "using",
    "into", "onto", "are", "was", "were", "have", "has", "had", "not", "but", "new",
    "here", "there", "get", "set", "run", "make", "one", "all", "any", "its",
})


def _fts_query(query: str, max_terms: int = 8) -> str:
    raw = re.findall(r"[A-Za-z0-9_]+", query.lower())
    terms = [t for t in raw if len(t) >= 2 and t not in STOPWORDS]
    if not terms:
        terms = [t for t in raw if len(t) >= 2]
    dedup = list(dict.fromkeys(terms))[:max_terms]
    return " OR ".join(dedup)


class LearningStore:
    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        self.conn.executescript(
            """
            PRAGMA journal_mode=WAL;

            CREATE TABLE IF NOT EXISTS traces (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at REAL NOT NULL,
                session_id TEXT NOT NULL,
                cluster TEXT NOT NULL,
                prompt TEXT NOT NULL,
                steps_json TEXT NOT NULL,
                final_response TEXT NOT NULL,
                outcome TEXT NOT NULL,
                user_correction TEXT,
                promoted INTEGER NOT NULL DEFAULT 0
            );

            CREATE INDEX IF NOT EXISTS idx_traces_cluster ON traces(cluster, outcome);

            CREATE TABLE IF NOT EXISTS lessons (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at REAL NOT NULL,
                trace_id INTEGER,
                kind TEXT NOT NULL,
                source_outcome TEXT NOT NULL,
                prompt TEXT NOT NULL,
                chosen TEXT NOT NULL,
                rejected TEXT,
                probe_prompt TEXT NOT NULL,
                active INTEGER NOT NULL DEFAULT 1,
                FOREIGN KEY(trace_id) REFERENCES traces(id)
            );

            CREATE VIRTUAL TABLE IF NOT EXISTS lessons_fts USING fts5(
                prompt, chosen, content='lessons', content_rowid='id'
            );

            CREATE TRIGGER IF NOT EXISTS lessons_ai AFTER INSERT ON lessons BEGIN
                INSERT INTO lessons_fts(rowid, prompt, chosen) VALUES (new.id, new.prompt, new.chosen);
            END;

            CREATE TRIGGER IF NOT EXISTS lessons_ad AFTER DELETE ON lessons BEGIN
                INSERT INTO lessons_fts(lessons_fts, rowid, prompt, chosen) VALUES('delete', old.id, old.prompt, old.chosen);
            END;

            CREATE TRIGGER IF NOT EXISTS lessons_au AFTER UPDATE ON lessons BEGIN
                INSERT INTO lessons_fts(lessons_fts, rowid, prompt, chosen) VALUES('delete', old.id, old.prompt, old.chosen);
                INSERT INTO lessons_fts(rowid, prompt, chosen) VALUES (new.id, new.prompt, new.chosen);
            END;

            CREATE TABLE IF NOT EXISTS facts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                updated_at REAL NOT NULL,
                key TEXT UNIQUE NOT NULL,
                value TEXT NOT NULL,
                source TEXT NOT NULL
            );

            CREATE VIRTUAL TABLE IF NOT EXISTS facts_fts USING fts5(
                key, value, content='facts', content_rowid='id'
            );

            CREATE TRIGGER IF NOT EXISTS facts_ai AFTER INSERT ON facts BEGIN
                INSERT INTO facts_fts(rowid, key, value) VALUES (new.id, new.key, new.value);
            END;

            CREATE TRIGGER IF NOT EXISTS facts_ad AFTER DELETE ON facts BEGIN
                INSERT INTO facts_fts(facts_fts, rowid, key, value) VALUES('delete', old.id, old.key, old.value);
            END;

            CREATE TRIGGER IF NOT EXISTS facts_au AFTER UPDATE ON facts BEGIN
                INSERT INTO facts_fts(facts_fts, rowid, key, value) VALUES('delete', old.id, old.key, old.value);
                INSERT INTO facts_fts(rowid, key, value) VALUES (new.id, new.key, new.value);
            END;

            CREATE TABLE IF NOT EXISTS snapshots (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at REAL NOT NULL,
                kind TEXT NOT NULL,
                adapter_path TEXT NOT NULL,
                experts_json TEXT NOT NULL,
                metrics_json TEXT NOT NULL,
                accepted INTEGER NOT NULL
            );
            """
        )
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()

    # Traces
    def add_trace(
        self,
        session_id: str,
        prompt: str,
        steps: list[dict[str, Any]],
        final_response: str,
        outcome: str,
        user_correction: str | None = None,
    ) -> int:
        prompt_s, _ = scrub_secrets(prompt)
        resp_s, _ = scrub_secrets(final_response)
        corr_s = scrub_secrets(user_correction)[0] if user_correction else None
        clean_steps = []
        for step in steps:
            clean_step = {}
            for k, v in step.items():
                clean_step[k] = scrub_secrets(v)[0] if isinstance(v, str) else v
            clean_steps.append(clean_step)

        cur = self.conn.execute(
            """
            INSERT INTO traces (created_at, session_id, cluster, prompt, steps_json, final_response, outcome, user_correction)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                time.time(),
                session_id,
                cluster_key(prompt_s),
                prompt_s,
                json.dumps(clean_steps),
                resp_s,
                outcome,
                corr_s,
            ),
        )
        self.conn.commit()
        return int(cur.lastrowid)

    def get_trace(self, trace_id: int) -> Trace | None:
        row = self.conn.execute("SELECT * FROM traces WHERE id = ?", (trace_id,)).fetchone()
        return self._row_to_trace(row) if row else None

    def count_cluster_wins(self, cluster: str) -> int:
        row = self.conn.execute(
            "SELECT COUNT(*) AS c FROM traces WHERE cluster = ? AND outcome IN ('tool_pass', 'repeat_win', 'success')",
            (cluster,),
        ).fetchone()
        return int(row["c"]) if row else 0

    def mark_trace_promoted(self, trace_id: int) -> None:
        self.conn.execute("UPDATE traces SET promoted = 1 WHERE id = ?", (trace_id,))
        self.conn.commit()

    def _row_to_trace(self, row: sqlite3.Row) -> Trace:
        return Trace(
            id=int(row["id"]),
            created_at=float(row["created_at"]),
            session_id=str(row["session_id"]),
            cluster=str(row["cluster"]),
            prompt=str(row["prompt"]),
            steps=json.loads(row["steps_json"]),
            final_response=str(row["final_response"]),
            outcome=str(row["outcome"]),
            user_correction=row["user_correction"],
            promoted=bool(row["promoted"]),
        )

    # Lessons
    def add_lesson(
        self,
        kind: str,
        source_outcome: str,
        prompt: str,
        chosen: str,
        rejected: str | None = None,
        probe_prompt: str | None = None,
        trace_id: int | None = None,
    ) -> int:
        prompt_s, _ = scrub_secrets(prompt)
        chosen_s, _ = scrub_secrets(chosen)
        rejected_s = scrub_secrets(rejected)[0] if rejected else None
        probe_s = scrub_secrets(probe_prompt or prompt_s)[0]

        cur = self.conn.execute(
            """
            INSERT INTO lessons (created_at, trace_id, kind, source_outcome, prompt, chosen, rejected, probe_prompt)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (time.time(), trace_id, kind, source_outcome, prompt_s, chosen_s, rejected_s, probe_s),
        )
        self.conn.commit()
        return int(cur.lastrowid)

    def list_lessons(self, active_only: bool = True) -> list[Lesson]:
        sql = "SELECT * FROM lessons WHERE active = 1 ORDER BY id ASC" if active_only else "SELECT * FROM lessons ORDER BY id ASC"
        rows = self.conn.execute(sql).fetchall()
        return [
            Lesson(
                id=int(r["id"]),
                created_at=float(r["created_at"]),
                trace_id=r["trace_id"],
                kind=str(r["kind"]),
                source_outcome=str(r["source_outcome"]),
                prompt=str(r["prompt"]),
                chosen=str(r["chosen"]),
                rejected=r["rejected"],
                probe_prompt=str(r["probe_prompt"]),
                active=bool(r["active"]),
            )
            for r in rows
        ]

    def deactivate_lesson(self, lesson_id: int) -> bool:
        cur = self.conn.execute("UPDATE lessons SET active = 0 WHERE id = ?", (lesson_id,))
        self.conn.commit()
        return cur.rowcount > 0

    def update_lesson(self, lesson_id: int, chosen: str, rejected: str | None = None) -> bool:
        chosen_s, _ = scrub_secrets(chosen)
        rejected_s = scrub_secrets(rejected)[0] if rejected is not None else None
        cur = self.conn.execute(
            "UPDATE lessons SET chosen = ?, rejected = COALESCE(?, rejected) WHERE id = ?",
            (chosen_s, rejected_s, lesson_id),
        )
        self.conn.commit()
        return cur.rowcount > 0

    def search_lessons(self, query: str, limit: int = 3) -> list[dict[str, Any]]:
        fts_q = _fts_query(query)
        if not fts_q:
            return []
        rows = self.conn.execute(
            """
            SELECT l.id, l.prompt, l.chosen, l.kind
            FROM lessons_fts fts
            JOIN lessons l ON l.id = fts.rowid
            WHERE lessons_fts MATCH ? AND l.active = 1
            ORDER BY rank
            LIMIT ?
            """,
            (fts_q, limit),
        ).fetchall()
        return [dict(r) for r in rows]

    # Facts
    def upsert_fact(self, key: str, value: str, source: str = "user") -> bool:
        clean_val, redacted = scrub_secrets(value)
        if redacted:
            return False
        self.conn.execute(
            """
            INSERT INTO facts (updated_at, key, value, source)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(key) DO UPDATE SET updated_at = excluded.updated_at, value = excluded.value, source = excluded.source
            """,
            (time.time(), key.strip(), clean_val.strip(), source),
        )
        self.conn.commit()
        return True

    def search_facts(self, query: str, limit: int = 5) -> list[dict[str, Any]]:
        fts_q = _fts_query(query)
        if not fts_q:
            return []
        rows = self.conn.execute(
            """
            SELECT f.key, f.value, f.source, f.updated_at
            FROM facts_fts fts
            JOIN facts f ON f.id = fts.rowid
            WHERE facts_fts MATCH ?
            ORDER BY rank
            LIMIT ?
            """,
            (fts_q, limit),
        ).fetchall()
        return [dict(r) for r in rows]

    def delete_fact(self, key: str) -> bool:
        cur = self.conn.execute("DELETE FROM facts WHERE key = ?", (key.strip(),))
        self.conn.commit()
        return cur.rowcount > 0

    # Snapshots
    def record_snapshot(
        self,
        kind: str,
        adapter_path: str,
        experts: list[str],
        metrics: dict[str, Any],
        accepted: bool,
    ) -> int:
        cur = self.conn.execute(
            """
            INSERT INTO snapshots (created_at, kind, adapter_path, experts_json, metrics_json, accepted)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (time.time(), kind, adapter_path, json.dumps(experts), json.dumps(metrics), int(accepted)),
        )
        self.conn.commit()
        return int(cur.lastrowid)

    def latest_snapshot(self, accepted_only: bool = True) -> dict[str, Any] | None:
        sql = (
            "SELECT * FROM snapshots WHERE accepted = 1 ORDER BY id DESC LIMIT 1"
            if accepted_only
            else "SELECT * FROM snapshots ORDER BY id DESC LIMIT 1"
        )
        row = self.conn.execute(sql).fetchone()
        if not row:
            return None
        d = dict(row)
        d["experts"] = json.loads(d.pop("experts_json"))
        d["metrics"] = json.loads(d.pop("metrics_json"))
        d["accepted"] = bool(d["accepted"])
        return d

    def stats(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for name, sql in (
            ("traces", "SELECT COUNT(*) FROM traces"),
            ("lessons_active", "SELECT COUNT(*) FROM lessons WHERE active = 1"),
            ("lessons_total", "SELECT COUNT(*) FROM lessons"),
            ("facts", "SELECT COUNT(*) FROM facts"),
            ("snapshots_accepted", "SELECT COUNT(*) FROM snapshots WHERE accepted = 1"),
        ):
            out[name] = int(self.conn.execute(sql).fetchone()[0])
        return out
