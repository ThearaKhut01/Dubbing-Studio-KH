"""Gemini Chat account pool controller.

Coordinates accounts, browser sessions and translation-job scheduling.

Policy encoded here (per requirements):
- Automatic account selection happens ONLY when a new job starts.
- If an account hits a Gemini limit/restriction, the job is PAUSED with its
  progress saved and the account is marked LIMIT_REACHED. The scheduler never
  rotates to another account to get around Google's limits - resuming is a
  manual decision after the user has reviewed the situation.
"""

from __future__ import annotations

import shutil
import threading
from pathlib import Path
from typing import Any, Callable, Optional

from config import BASE_DIR
from core.gemini_pool.sessions import (
    LimitReachedError,
    LoginRequiredError,
    SessionError,
    SessionWorker,
)
from core.gemini_pool.store import (
    JOB_ACTIVE,
    JOB_PAUSED,
    PoolStore,
    STATUS_AVAILABLE,
    STATUS_CONNECTED,
    STATUS_DISABLED,
    STATUS_LIMIT_REACHED,
    STATUS_LOGIN_REQUIRED,
    STATUS_NEEDS_ATTENTION,
    STATUS_SESSION_EXPIRED,
)

PROFILES_DIR = BASE_DIR / "gemini_profiles"
DB_PATH = BASE_DIR / "gemini_pool.db"
MAX_ACCOUNTS = 5

REPLY_TIMEOUT_SECONDS = 300.0


class PoolPausedError(RuntimeError):
    """Raised when a job cannot continue until the user resumes it."""


class NoAccountAvailableError(RuntimeError):
    """No enabled, eligible account exists for a new job."""


class GeminiPool:
    """Account pool + job scheduler. One instance per application."""

    def __init__(self, db_path: Path = DB_PATH, profiles_dir: Path = PROFILES_DIR) -> None:
        self.store = PoolStore(db_path)
        self.profiles_dir = Path(profiles_dir)
        self.profiles_dir.mkdir(parents=True, exist_ok=True)
        self._sessions: dict[int, SessionWorker] = {}
        self._lock = threading.RLock()

    # ------------------------------------------------------------------
    # Sessions
    # ------------------------------------------------------------------
    def _session(self, account_id: int) -> SessionWorker:
        with self._lock:
            sess = self._sessions.get(account_id)
            if sess is None:
                sess = SessionWorker(account_id, self.profiles_dir)
                self._sessions[account_id] = sess
            return sess

    def _drop_session(self, account_id: int) -> None:
        with self._lock:
            sess = self._sessions.pop(account_id, None)
        if sess is not None:
            sess.shutdown()

    def close_all_sessions(self) -> None:
        for account_id in list(self._sessions.keys()):
            self.close_session(account_id)

    # ------------------------------------------------------------------
    # Account management
    # ------------------------------------------------------------------
    def add_account(self, label: str) -> dict[str, Any]:
        with self._lock:
            if len(self.store.list_accounts()) >= MAX_ACCOUNTS:
                raise ValueError(f"Account pool supports up to {MAX_ACCOUNTS} accounts.")
            account = self.store.add_account(label)
        self.store.log_event("account_added", account["id"], account["label"])
        return account

    def remove_account(self, account_id: int) -> None:
        account = self.store.get_account(account_id)
        self._drop_session(account_id)
        self.store.remove_account(account_id)
        profile = self.profiles_dir / f"account_{account_id}"
        if profile.is_dir():
            shutil.rmtree(profile, ignore_errors=True)
        self.store.log_event("account_removed", None, account["label"] if account else str(account_id))

    def rename_account(self, account_id: int, label: str) -> None:
        self.store.rename_account(account_id, label)
        self.store.log_event("account_renamed", account_id, label)

    def set_enabled(self, account_id: int, enabled: bool) -> None:
        account = self.store.get_account(account_id)
        if not account:
            return
        if enabled:
            self.store.set_status(account_id, STATUS_AVAILABLE, note="", bump_last_checked=False)
            self.store.log_event("account_enabled", account_id, account["label"])
        else:
            self._drop_session(account_id)
            self.store.set_account_enabled(account_id, False)
            self.store.set_status(account_id, STATUS_DISABLED, note="Disabled by user")
            self.store.log_event("account_disabled", account_id, account["label"])

    # ------------------------------------------------------------------
    # Session lifecycle / status monitoring
    # ------------------------------------------------------------------
    def sign_in(self, account_id: int) -> str:
        """Open the visible browser for manual Google sign-in."""
        account = self.store.get_account(account_id)
        if not account or not account["enabled"]:
            raise ValueError("Account is missing or disabled.")
        sess = self._session(account_id)
        result, detail = sess.open_for_login()
        self.store.set_status(account_id, STATUS_CONNECTED, note="Waiting for manual sign-in...")
        self.store.log_event("login_window_opened", account_id, "Sign in inside the opened browser window")
        return f"{result}: {detail}"

    def check_account(self, account_id: int) -> tuple[str, str]:
        """Verify the account state against the live Gemini page."""
        sess = self._session(account_id)
        status, detail = sess.check(headful=False)
        if status == "CONNECTED":
            # Session browser is open and signed in; keep CONNECTED until closed.
            store_status = STATUS_CONNECTED
        elif status == "LOGIN_REQUIRED":
            store_status = STATUS_LOGIN_REQUIRED
        elif status == "LIMIT_REACHED":
            store_status = STATUS_LIMIT_REACHED
        else:
            store_status = STATUS_NEEDS_ATTENTION
        self.store.set_status(account_id, store_status, note=detail[:200], bump_last_checked=True)
        self.store.log_event("status_check", account_id, f"{store_status}: {detail[:120]}")
        return store_status, detail

    def confirm_sign_in(self, account_id: int) -> tuple[str, str]:
        """Call after the user has signed in inside the opened browser window."""
        result = self.check_account(account_id)
        status, detail = result
        if status == STATUS_CONNECTED:
            self.store.log_event("sign_in_confirmed", account_id, detail[:120])
        return result

    def close_session(self, account_id: int) -> None:
        self._drop_session(account_id)
        account = self.store.get_account(account_id)
        if account and account["status"] == STATUS_CONNECTED:
            self.store.set_status(account_id, STATUS_AVAILABLE, note="Session closed; login saved in profile")
            self.store.log_event("session_closed", account_id, account["label"])

    def clear_limit(self, account_id: int) -> None:
        """Manual acknowledgement that an account may be used again."""
        self.store.set_status(account_id, STATUS_AVAILABLE, note="Limit cleared by user", bump_last_checked=False)
        self.store.log_event("limit_cleared", account_id, "User marked the account as available")

    def check_all_accounts(self) -> list[dict[str, Any]]:
        results = []
        for account in self.store.list_accounts():
            if not account["enabled"]:
                continue
            try:
                status, detail = self.check_account(account["id"])
            except Exception as exc:  # noqa: BLE001
                status, detail = STATUS_NEEDS_ATTENTION, f"{type(exc).__name__}: {exc}"
                self.store.set_status(account["id"], status, note=detail[:200], bump_last_checked=True)
            results.append({"account_id": account["id"], "label": account["label"], "status": status, "detail": detail})
        return results

    def stats(self) -> dict[str, int]:
        accounts = self.store.list_accounts()
        jobs = self.store.list_jobs(limit=100)
        return {
            "total": len(accounts),
            "connected": sum(1 for a in accounts if a["status"] == STATUS_CONNECTED),
            "available": sum(1 for a in accounts if a["enabled"] and a["status"] in (STATUS_AVAILABLE, STATUS_CONNECTED)),
            "attention": sum(1 for a in accounts if a["status"] in (STATUS_NEEDS_ATTENTION, STATUS_LOGIN_REQUIRED, STATUS_SESSION_EXPIRED, STATUS_LIMIT_REACHED)),
            "active_jobs": sum(1 for j in jobs if j["status"] == JOB_ACTIVE),
            "paused_jobs": sum(1 for j in jobs if j["status"] == JOB_PAUSED),
        }

    # ------------------------------------------------------------------
    # Translation job scheduler
    # ------------------------------------------------------------------
    def _pick_account(self, preferred_id: Optional[int]) -> dict[str, Any]:
        """Manual assignment wins when valid; otherwise least-recently-used eligible."""
        if preferred_id:
            account = self.store.get_account(preferred_id)
            if not account:
                raise NoAccountAvailableError(f"Assigned account #{preferred_id} no longer exists.")
            if not account["enabled"]:
                raise NoAccountAvailableError(f"Assigned account '{account['label']}' is disabled.")
            if account["status"] in (STATUS_DISABLED, STATUS_LIMIT_REACHED, STATUS_LOGIN_REQUIRED):
                raise NoAccountAvailableError(
                    f"Assigned account '{account['label']}' is {account['status']} - resume it from the Gemini Pool panel."
                )
            return account
        eligible = self.store.list_eligible_accounts()
        if not eligible:
            raise NoAccountAvailableError(
                "No eligible Gemini Chat account. Add accounts and complete sign-in in the Gemini Pool panel."
            )
        return eligible[0]

    def begin_job(
        self,
        project: Any,
        total_batches: int,
        preferred_account_id: Optional[int] = None,
    ) -> dict[str, Any]:
        """Register/refresh a translation job and assign an account (new jobs only)."""
        job = self.store.ensure_job(str(project.project_id), project.video_name, total_batches)
        if job["status"] == JOB_PAUSED:
            raise PoolPausedError(
                f"Job for '{project.video_name}' is paused: {job['detail'] or 'needs attention'}"
            )
        if not job["account_id"]:
            account = self._pick_account(preferred_account_id)
            self.store.set_job_fields(str(project.project_id), account_id=account["id"])
            self.store.log_event(
                "job_account_assigned", account["id"],
                f"'{project.video_name}' -> {account['label']} (auto-selected for new job)",
            )
        self.store.set_job_fields(str(project.project_id), status=JOB_ACTIVE, total_batches=total_batches)
        self.store.log_event(
            "job_started", None,
            f"{project.video_name}: {total_batches} batches via Gemini Chat pool",
        )
        return self.store.get_job(str(project.project_id))  # type: ignore[return-value]

    def reassign_job(self, project_id: str, account_id: int) -> None:
        """Manual reassignment - the user decides, even to a blocking-status account."""
        account = self.store.get_account(account_id)
        if not account:
            raise ValueError("Account not found.")
        self.store.set_job_fields(project_id, account_id=account_id, status=JOB_ACTIVE, detail="")
        self.store.log_event("job_reassigned", account_id, f"{project_id} -> {account['label']} (manual)")

    def pause_job(self, project_id: str, reason: str) -> None:
        self.store.set_job_fields(project_id, status=JOB_PAUSED, detail=reason[:200])
        self.store.log_event("job_paused", None, f"{project_id}: {reason[:120]}")

    def complete_job(self, project_id: str) -> None:
        self.store.set_job_fields(project_id, status="completed", detail="")
        self.store.log_event("job_completed", None, project_id)

    def translate_batch_via_chat(
        self,
        project: Any,
        prompt: str,
        batch_index: int,
        total_batches: int,
        progress_cb: Optional[Callable[[str, float], None]] = None,
    ) -> str:
        """Run one translation batch through the assigned account's Gemini Chat session."""
        project_id = str(project.project_id)
        job = self.begin_job(project, total_batches)
        if self.store.is_batch_done(project_id, batch_index):
            # Duplicate protection: this batch is already recorded as done.
            return ""

        account = self.store.get_account(job["account_id"])
        if not account:
            account = self._pick_account(None)
            self.store.set_job_fields(project_id, account_id=account["id"])
        if account["status"] == STATUS_LIMIT_REACHED:
            self.pause_job(project_id, f"Assigned account '{account['label']}' is LIMIT_REACHED.")
            raise PoolPausedError(
                f"Account '{account['label']}' reached a Gemini limit. Review it in the Gemini Pool panel, then resume."
            )

        if progress_cb:
            progress_cb(
                f"Gemini Chat: sending batch {batch_index + 1}/{total_batches} via '{account['label']}'...",
                0.0,
            )
        sess = self._session(account["id"])
        try:
            response_text = sess.send_prompt(prompt, reply_timeout=REPLY_TIMEOUT_SECONDS)
        except LimitReachedError as exc:
            self.store.set_status(account["id"], STATUS_LIMIT_REACHED, note=str(exc)[:200], bump_last_checked=True)
            self.pause_job(project_id, f"Gemini limit reached on '{account['label']}'. Progress saved.")
            raise PoolPausedError(
                f"Google showed a limit/restriction message for '{account['label']}'. "
                "The job is paused with all progress saved - no automatic account rotation."
            ) from exc
        except LoginRequiredError as exc:
            self.store.set_status(account["id"], STATUS_LOGIN_REQUIRED, note=str(exc)[:200], bump_last_checked=True)
            self.pause_job(project_id, f"Sign-in required for '{account['label']}'.")
            raise PoolPausedError(
                f"Account '{account['label']}' needs sign-in. Sign in from the Gemini Pool panel, then resume the job."
            ) from exc
        except SessionError as exc:
            self.store.set_status(account["id"], STATUS_NEEDS_ATTENTION, note=str(exc)[:200], bump_last_checked=True)
            self.pause_job(project_id, f"Session error on '{account['label']}': {exc}")
            raise PoolPausedError(f"Gemini Chat session error on '{account['label']}': {exc}") from exc

        self.store.touch_used(account["id"])
        return response_text

    def record_batch_success(self, project_id: str, batch_index: int) -> bool:
        """Record a batch after its translations were applied to the project.

        Returns False when the batch was already recorded (duplicate protection).
        """
        job = self.store.get_job(project_id)
        if job is None:
            return False
        recorded = self.store.mark_batch_done(project_id, batch_index, job["account_id"])
        if recorded:
            self.store.log_event(
                "translation_batch_done",
                job["account_id"],
                f"{job['project_name']} batch {batch_index + 1}",
            )
        return recorded

    def resume_job(self, project_id: str) -> None:
        self.store.set_job_fields(project_id, status=JOB_ACTIVE, detail="")
        self.store.log_event("job_resumed", None, project_id)

    def activity_log(self, limit: int = 40) -> list[dict[str, Any]]:
        return self.store.recent_activity(limit)


# ----------------------------------------------------------------------
# Module-level singleton (lazily created so importing is side-effect free)
# ----------------------------------------------------------------------
_pool: Optional[GeminiPool] = None
_pool_lock = threading.Lock()


def get_pool() -> GeminiPool:
    global _pool
    with _pool_lock:
        if _pool is None:
            _pool = GeminiPool()
        return _pool
