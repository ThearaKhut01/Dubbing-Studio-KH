"""SQLite persistence for the Gemini Chat account pool (accounts, activity, jobs).

Accounts are the user's own Google accounts managed through isolated Playwright
browser profiles. Nothing here ever extracts credentials, cookies or tokens from
any browser profile - only statuses and metadata are stored.
"""

from __future__ import annotations

import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Optional

# Statuses required by the pool spec. LIMIT_REACHED is only ever set from a
# limit/restriction message visibly shown by Gemini itself; quota amounts are
# never inferred because Google does not expose reliable per-account numbers.
STATUS_AVAILABLE = "AVAILABLE"
STATUS_CONNECTED = "CONNECTED"
STATUS_DISCONNECTED = "DISCONNECTED"
STATUS_LOGIN_REQUIRED = "LOGIN_REQUIRED"
STATUS_SESSION_EXPIRED = "SESSION_EXPIRED"
STATUS_NEEDS_ATTENTION = "NEEDS_ATTENTION"
STATUS_LIMIT_REACHED = "LIMIT_REACHED"
STATUS_DISABLED = "DISABLED"

ALL_STATUSES = {
    STATUS_AVAILABLE,
    STATUS_CONNECTED,
    STATUS_DISCONNECTED,
    STATUS_LOGIN_REQUIRED,
    STATUS_SESSION_EXPIRED,
    STATUS_NEEDS_ATTENTION,
    STATUS_LIMIT_REACHED,
    STATUS_DISABLED,
}

# Statuses an automatic scheduler may pick for a NEW job (never used to rotate
# a running job past a limit - pausing is the only allowed reaction there).
ELIGIBLE_STATUSES = {STATUS_AVAILABLE, STATUS_CONNECTED, STATUS_DISCONNECTED}
PREFERRED_ORDER = {STATUS_AVAILABLE: 0, STATUS_CONNECTED: 1, STATUS_DISCONNECTED: 2}

BLOCKING_STATUSES = {
    STATUS_DISABLED,
    STATUS_LIMIT_REACHED,
    STATUS_NEEDS_ATTENTION,
    STATUS_SESSION_EXPIRED,
    STATUS_LOGIN_REQUIRED,
}

JOB_ACTIVE = "active"
JOB_PAUSED = "paused"
JOB_COMPLETED = "completed"
JOB_ERROR = "error"


class PoolStore:
    """Thread-safe SQLite wrapper. One short-lived connection per operation."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        with self._conn() as conn:
            self._migrate(conn)

    def _conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=10.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        return conn

    @staticmethod
    def _migrate(conn: sqlite3.Connection) -> None:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS accounts (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                label       TEXT NOT NULL,
                email       TEXT NOT NULL DEFAULT '',
                status      TEXT NOT NULL DEFAULT 'DISCONNECTED',
                enabled     INTEGER NOT NULL DEFAULT 1,
                note        TEXT NOT NULL DEFAULT '',
                created_at  REAL NOT NULL,
                last_used_at REAL NOT NULL DEFAULT 0,
                last_checked_at REAL NOT NULL DEFAULT 0
            );
            CREATE TABLE IF NOT EXISTS activity (
                id         INTEGER PRIMARY KEY AUTOINCREMENT,
                ts         REAL NOT NULL,
                account_id INTEGER,
                event      TEXT NOT NULL,
                detail     TEXT NOT NULL DEFAULT ''
            );
            CREATE INDEX IF NOT EXISTS idx_activity_ts ON activity(ts DESC);
            CREATE TABLE IF NOT EXISTS jobs (
                id           INTEGER PRIMARY KEY AUTOINCREMENT,
                project_id   TEXT NOT NULL UNIQUE,
                project_name TEXT NOT NULL DEFAULT '',
                account_id   INTEGER,
                total_batches INTEGER NOT NULL DEFAULT 0,
                done_batches  INTEGER NOT NULL DEFAULT 0,
                status       TEXT NOT NULL DEFAULT 'active',
                detail       TEXT NOT NULL DEFAULT '',
                created_at   REAL NOT NULL,
                updated_at   REAL NOT NULL
            );
            CREATE TABLE IF NOT EXISTS job_batches (
                job_id      INTEGER NOT NULL,
                batch_index INTEGER NOT NULL,
                account_id  INTEGER,
                done_at     REAL NOT NULL,
                PRIMARY KEY (job_id, batch_index)
            );
            """
        )
        conn.commit()

    # ------------------------------------------------------------------
    # Accounts
    # ------------------------------------------------------------------
    def add_account(self, label: str) -> dict[str, Any]:
        with self._lock, self._conn() as conn:
            cur = conn.execute(
                "INSERT INTO accounts (label, status, created_at) VALUES (?, ?, ?)",
                (label.strip() or f"Account {int(time.time())}", STATUS_DISCONNECTED, time.time()),
            )
            conn.commit()
            return dict(conn.execute("SELECT * FROM accounts WHERE id = ?", (cur.lastrowid,)).fetchone())

    def rename_account(self, account_id: int, label: str) -> None:
        with self._lock, self._conn() as conn:
            conn.execute("UPDATE accounts SET label = ? WHERE id = ?", (label.strip(), account_id))
            conn.commit()

    def set_account_email(self, account_id: int, email: str) -> None:
        with self._lock, self._conn() as conn:
            conn.execute("UPDATE accounts SET email = ? WHERE id = ?", (email.strip(), account_id))
            conn.commit()

    def set_account_enabled(self, account_id: int, enabled: bool) -> None:
        with self._lock, self._conn() as conn:
            conn.execute("UPDATE accounts SET enabled = ? WHERE id = ?", (1 if enabled else 0, account_id))
            conn.commit()

    def remove_account(self, account_id: int) -> None:
        with self._lock, self._conn() as conn:
            conn.execute("DELETE FROM accounts WHERE id = ?", (account_id,))
            conn.execute("DELETE FROM activity WHERE account_id = ?", (account_id,))
            conn.commit()

    def set_status(
        self,
        account_id: int,
        status: str,
        note: str = "",
        bump_last_checked: bool = False,
    ) -> None:
        if status not in ALL_STATUSES:
            raise ValueError(f"Unknown account status: {status!r}")
        with self._lock, self._conn() as conn:
            if bump_last_checked:
                conn.execute(
                    "UPDATE accounts SET status = ?, note = ?, last_checked_at = ? WHERE id = ?",
                    (status, note, time.time(), account_id),
                )
            else:
                conn.execute(
                    "UPDATE accounts SET status = ?, note = ? WHERE id = ?",
                    (status, note, account_id),
                )
            conn.commit()

    def touch_used(self, account_id: int) -> None:
        with self._lock, self._conn() as conn:
            conn.execute("UPDATE accounts SET last_used_at = ? WHERE id = ?", (time.time(), account_id))
            conn.commit()

    def get_account(self, account_id: int) -> Optional[dict[str, Any]]:
        with self._lock, self._conn() as conn:
            row = conn.execute("SELECT * FROM accounts WHERE id = ?", (account_id,)).fetchone()
            return dict(row) if row else None

    def list_accounts(self) -> list[dict[str, Any]]:
        with self._lock, self._conn() as conn:
            rows = conn.execute("SELECT * FROM accounts ORDER BY id").fetchall()
            return [dict(r) for r in rows]

    def list_eligible_accounts(self) -> list[dict[str, Any]]:
        """Enabled accounts the scheduler may pick for NEW jobs (best-first)."""
        accounts = [a for a in self.list_accounts() if a["enabled"] and a["status"] in ELIGIBLE_STATUSES]
        accounts.sort(
            key=lambda a: (
                PREFERRED_ORDER.get(a["status"], 9),
                a["last_used_at"],  # least recently used first (fair rotation for new jobs)
            )
        )
        return accounts

    def count_status(self, statuses: set[str]) -> int:
        with self._lock, self._conn() as conn:
            marks = ",".join("?" for _ in statuses)
            row = conn.execute(
                f"SELECT COUNT(*) AS n FROM accounts WHERE enabled = 1 AND status IN ({marks})",
                tuple(statuses),
            ).fetchone()
            return int(row["n"])

    # ------------------------------------------------------------------
    # Activity log
    # ------------------------------------------------------------------
    def log_event(self, event: str, account_id: Optional[int] = None, detail: str = "") -> None:
        with self._lock, self._conn() as conn:
            conn.execute(
                "INSERT INTO activity (ts, account_id, event, detail) VALUES (?, ?, ?, ?)",
                (time.time(), account_id, event, detail),
            )
            conn.commit()

    def recent_activity(self, limit: int = 40) -> list[dict[str, Any]]:
        with self._lock, self._conn() as conn:
            rows = conn.execute(
                "SELECT a.*, acc.label AS account_label FROM activity a "
                "LEFT JOIN accounts acc ON acc.id = a.account_id "
                "ORDER BY a.id DESC LIMIT ?",
                (limit,),
            ).fetchall()
            return [dict(r) for r in rows]

    # ------------------------------------------------------------------
    # Jobs
    # ------------------------------------------------------------------
    def ensure_job(self, project_id: str, project_name: str, total_batches: int) -> dict[str, Any]:
        """Create the job if missing, refresh totals; returns current job row."""
        now = time.time()
        with self._lock, self._conn() as conn:
            row = conn.execute("SELECT * FROM jobs WHERE project_id = ?", (project_id,)).fetchone()
            if row is None:
                conn.execute(
                    "INSERT INTO jobs (project_id, project_name, total_batches, status, created_at, updated_at) "
                    "VALUES (?, ?, ?, ?, ?, ?)",
                    (project_id, project_name, total_batches, JOB_ACTIVE, now, now),
                )
            else:
                conn.execute(
                    "UPDATE jobs SET project_name = ?, total_batches = ?, updated_at = ? WHERE project_id = ?",
                    (project_name, total_batches, now, project_id),
                )
            conn.commit()
            return dict(conn.execute("SELECT * FROM jobs WHERE project_id = ?", (project_id,)).fetchone())

    def get_job(self, project_id: str) -> Optional[dict[str, Any]]:
        with self._lock, self._conn() as conn:
            row = conn.execute("SELECT * FROM jobs WHERE project_id = ?", (project_id,)).fetchone()
            return dict(row) if row else None

    def list_jobs(self, limit: int = 25) -> list[dict[str, Any]]:
        with self._lock, self._conn() as conn:
            rows = conn.execute(
                "SELECT j.*, acc.label AS account_label FROM jobs j "
                "LEFT JOIN accounts acc ON acc.id = j.account_id "
                "ORDER BY j.updated_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
            return [dict(r) for r in rows]

    def set_job_fields(self, project_id: str, **fields: Any) -> None:
        if not fields:
            return
        allowed = {"account_id", "status", "detail", "done_batches", "total_batches"}
        updates = {k: v for k, v in fields.items() if k in allowed}
        updates["updated_at"] = time.time()
        sets = ", ".join(f"{k} = ?" for k in updates)
        with self._lock, self._conn() as conn:
            conn.execute(f"UPDATE jobs SET {sets} WHERE project_id = ?", (*updates.values(), project_id))
            conn.commit()

    def mark_batch_done(self, project_id: str, batch_index: int, account_id: Optional[int]) -> bool:
        """Record a completed batch. Returns False when it was already recorded (duplicate)."""
        with self._lock, self._conn() as conn:
            job = conn.execute("SELECT id FROM jobs WHERE project_id = ?", (project_id,)).fetchone()
            if job is None:
                return False
            try:
                conn.execute(
                    "INSERT INTO job_batches (job_id, batch_index, account_id, done_at) VALUES (?, ?, ?, ?)",
                    (job["id"], batch_index, account_id, time.time()),
                )
            except sqlite3.IntegrityError:
                return False  # duplicate batch - already recorded
            conn.execute(
                "UPDATE jobs SET done_batches = done_batches + 1, updated_at = ? WHERE id = ?",
                (time.time(), job["id"]),
            )
            conn.commit()
            return True

    def is_batch_done(self, project_id: str, batch_index: int) -> bool:
        with self._lock, self._conn() as conn:
            row = conn.execute(
                "SELECT 1 FROM job_batches jb JOIN jobs j ON j.id = jb.job_id "
                "WHERE j.project_id = ? AND jb.batch_index = ?",
                (project_id, batch_index),
            ).fetchone()
            return row is not None

    def reset_batches(self, project_id: str) -> None:
        """Clear batch records (e.g. after a force re-translation request)."""
        with self._lock, self._conn() as conn:
            job = conn.execute("SELECT id FROM jobs WHERE project_id = ?", (project_id,)).fetchone()
            if job:
                conn.execute("DELETE FROM job_batches WHERE job_id = ?", (job["id"],))
                conn.execute(
                    "UPDATE jobs SET done_batches = 0, status = ?, detail = '', updated_at = ? WHERE id = ?",
                    (JOB_ACTIVE, time.time(), job["id"]),
                )
                conn.commit()
