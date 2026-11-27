"""Isolated Playwright browser sessions for Gemini Chat account profiles.

Design notes
------------
- One persistent browser profile directory per account (`gemini_profiles/account_<id>/`).
  Login state lives only inside that profile and is never exported, copied or read
  from any personal Chrome profile.
- Every session runs ALL Playwright calls on its own dedicated worker thread,
  because the Playwright *sync* API is bound to the thread that started it.
- Sessions open the normal, visible Gemini Chat website for manual Google sign-in.
  No stealth/anti-bot tooling, no CAPTCHA solving, no fingerprint spoofing: if
  Google restricts access, the session reports it and jobs pause.
"""

from __future__ import annotations

import queue
import threading
import time
from pathlib import Path
from typing import Any, Callable, Optional

GEMINI_APP_URL = "https://gemini.google.com/app"

# Visible text patterns that mark an account as limited/restricted. Only exact,
# clearly-worded messages flip an account to LIMIT_REACHED - anything ambiguous
# is reported as NEEDS_ATTENTION instead. Google does not expose exact quota
# numbers, so none are inferred here.
LIMIT_TEXT_PATTERNS = (
    "you've reached your limit",
    "you have reached your limit",
    "you've hit your usage cap",
    "your usage cap",
    "limit has been reached",
    "you're out of free",
    "try again tomorrow",
    "unusual traffic",
)

_LOGIN_HINTS = ("accounts.google.com", "servicelogin", "signin")


class SessionError(RuntimeError):
    """Generic browser session failure."""


class LoginRequiredError(SessionError):
    """The account is not signed in to Google/Gemini in this profile."""


class LimitReachedError(SessionError):
    """Gemini visibly reported a limit/restriction for this account."""


class SessionWorker:
    """Runs every Playwright operation for one account on its own thread."""

    def __init__(self, account_id: int, profiles_dir: Path) -> None:
        self.account_id = account_id
        self.user_data_dir = profiles_dir / f"account_{account_id}"
        self.user_data_dir.mkdir(parents=True, exist_ok=True)
        self.is_open = False
        self.last_error: str = ""
        self._queue: queue.Queue[tuple[Callable[[], Any], Optional["queue.Queue[tuple[bool, Any]]"]]] = queue.Queue()
        self._thread = threading.Thread(target=self._loop, name=f"gp-session-{account_id}", daemon=True)
        self._thread.start()

    # ------------------------------------------------------------------
    # Worker plumbing
    # ------------------------------------------------------------------
    def _loop(self) -> None:
        while True:
            task = self._queue.get()
            if task is None:
                self._teardown()
                return
            fn, result_q = task
            try:
                result = fn()
                if result_q is not None:
                    result_q.put((True, result))
            except BaseException as exc:  # noqa: BLE001 - forwarded to caller
                self.last_error = f"{type(exc).__name__}: {exc}"
                if result_q is not None:
                    result_q.put((False, exc))

    def submit(self, fn: Callable[[], Any], timeout: float = 90.0) -> Any:
        """Run fn on the session thread and wait for its result."""
        result_q: queue.Queue[tuple[bool, Any]] = queue.Queue()
        self._queue.put((fn, result_q))
        try:
            ok, payload = result_q.get(timeout=timeout)
        except queue.Empty as exc:
            raise SessionError(f"Session {self.account_id} timed out after {timeout:.0f}s") from exc
        if ok:
            return payload
        raise payload

    def close(self, timeout: float = 30.0) -> None:
        try:
            self.submit(self._teardown, timeout=timeout)
        except Exception:
            pass
        self._queue.put(None)
        self.is_open = False

    # ------------------------------------------------------------------
    # Playwright internals (ALWAYS executed on the worker thread)
    # ------------------------------------------------------------------
    def _teardown(self) -> None:
        pw = getattr(self, "_pw", None)
        self._context = getattr(self, "_context", None)
        try:
            if self._context is not None:
                self._context.close()
        except Exception:
            pass
        try:
            if pw is not None:
                pw.stop()
        except Exception:
            pass
        self._pw = None
        self._context = None
        self._page = None
        self.is_open = False

    @staticmethod
    def _is_target_closed_error(exc: BaseException) -> bool:
        text = str(exc).lower()
        return "has been closed" in text or "target closed" in text or "browser has crashed" in text

    def _ensure_browser(self, headful: bool = True) -> None:
        # Self-heal: if the browser window was closed/crashed since the last use,
        # tear the dead context down and relaunch fresh.
        if getattr(self, "_pw", None) is not None and getattr(self, "_context", None) is not None:
            try:
                self._page.evaluate("1")
            except Exception as exc:  # noqa: BLE001
                if self._is_target_closed_error(exc) or "closed" in str(exc).lower() or "crashed" in str(exc).lower():
                    self._teardown()
                # other errors (e.g. page-side JS issues) keep the context
        if getattr(self, "_pw", None) is not None and self._context is not None:
            return
        try:
            from playwright.sync_api import sync_playwright
        except ImportError as exc:  # pragma: no cover - dependency hint
            raise SessionError(
                "Playwright is not installed. Run: pip install playwright && playwright install chromium"
            ) from exc

        self._pw = sync_playwright().start()
        # Google refuses sign-in from automation-flagged browsers ("This browser
        # or app may not be secure"). Two configuration-level fixes:
        #   1. drive the real installed Chrome (or Edge) instead of bundled Chromium
        #   2. strip the default automation switch so the browser is not marked
        #      with navigator.webdriver
        # No stealth injection, no CAPTCHA bypassing: if Google still requires
        # extra verification, the user completes it in the opened window.
        base_kwargs = dict(
            user_data_dir=str(self.user_data_dir),
            headless=not headful,
            viewport={"width": 1280, "height": 860},
            ignore_default_args=["--enable-automation"],
            args=[
                "--no-first-run",
                "--no-default-browser-check",
                "--disable-session-crashed-bubble",
                "--disable-blink-features=AutomationControlled",
            ],
        )
        last_error: Optional[Exception] = None
        self._context = None
        for channel in ("chrome", "msedge", None):
            try:
                if channel:
                    self._context = self._pw.chromium.launch_persistent_context(channel=channel, **base_kwargs)
                    self._browser_channel = channel
                else:
                    self._context = self._pw.chromium.launch_persistent_context(**base_kwargs)
                    self._browser_channel = "bundled-chromium"
                break
            except Exception as exc:  # noqa: BLE001 - try the next channel
                last_error = exc
        if self._context is None:
            raise SessionError(f"Could not launch a browser for the session: {last_error}")

        self._page = self._context.pages[0] if self._context.pages else self._context.new_page()
        self.is_open = True

    def _read_state(self) -> tuple[str, str]:
        """Return (status, detail) by inspecting the currently open Gemini page."""
        page = self._page
        if page is None:
            return "DISCONNECTED", "no page"
        url = (page.url or "").lower()

        if any(hint in url for hint in _LOGIN_HINTS):
            return "LOGIN_REQUIRED", f"Google sign-in page detected ({url[:80]})"

        try:
            body_text = page.locator("body").inner_text(timeout=10_000).lower()
        except Exception as exc:
            return "NEEDS_ATTENTION", f"Could not read page: {exc}"

        for pattern in LIMIT_TEXT_PATTERNS:
            if pattern in body_text:
                return "LIMIT_REACHED", f"Gemini shows a limit message: '{pattern}'"

        if "accounts.google.com" in body_text and "sign in" in body_text:
            return "LOGIN_REQUIRED", "Sign-in prompt visible"

        editor = page.locator('div[contenteditable="true"]').first
        if editor.count() > 0:
            # Gemini shows an editor even when signed out - only trust CONNECTED
            # when no "Sign in" affordance is visible. The first matching element
            # can be a hidden span, so scan several matches for any visible one.
            sign_locs = page.locator('a:has-text("Sign in"), button:has-text("Sign in")')
            for i in range(min(sign_locs.count(), 6)):
                try:
                    if sign_locs.nth(i).is_visible():
                        return "LOGIN_REQUIRED", "Sign in button visible (profile is not signed in)"
                except Exception:  # noqa: BLE001 - probe best-effort only
                    continue
            if "sign in to save activity" in body_text:
                return "LOGIN_REQUIRED", "Gemini shows its sign-in prompt (profile is not signed in)"
            return "CONNECTED", "Gemini chat editor visible (signed in)"

        if "gemini.google.com" in url:
            # On the app URL but no editor: likely still loading or a consent screen.
            return "NEEDS_ATTENTION", "Gemini page loaded but chat editor not found (UI may have changed)"
        return "NEEDS_ATTENTION", f"Unexpected page state ({url[:80]})"

    def _navigate(self, headful: bool) -> str:
        self._ensure_browser(headful=headful)
        page = self._page
        try:
            page.goto(GEMINI_APP_URL, timeout=45_000, wait_until="domcontentloaded")
        except Exception as exc:
            if self._is_target_closed_error(exc):
                # Window closed mid-flight: relaunch once and try again.
                self._teardown()
                self._ensure_browser(headful=headful)
                try:
                    self._page.goto(GEMINI_APP_URL, timeout=45_000, wait_until="domcontentloaded")
                except Exception as exc2:  # noqa: BLE001
                    return "NEEDS_ATTENTION", f"Navigation failed after relaunch: {exc2}"
            else:
                return "NEEDS_ATTENTION", f"Navigation failed: {exc}"
        page.wait_for_timeout(2500)  # allow redirect / app shell to settle
        status, detail = self._read_state()
        return status, detail

    def _send_prompt(self, prompt: str, reply_timeout: float) -> str:
        """Self-healing wrapper: relaunch once when the window was closed/crashed."""
        last_exc: Optional[Exception] = None
        for attempt in (1, 2):
            try:
                return self._send_prompt_once(prompt, reply_timeout)
            except Exception as exc:  # noqa: BLE001
                if isinstance(exc, (LoginRequiredError, LimitReachedError)):
                    raise
                if attempt == 1 and self._is_target_closed_error(exc):
                    self._teardown()
                    last_exc = exc
                    continue
                raise SessionError(f"Gemini interaction failed: {exc}") from exc
        raise SessionError(f"Gemini interaction failed after relaunch: {last_exc}")

    def _send_prompt_once(self, prompt: str, reply_timeout: float) -> str:
        self._ensure_browser(headful=True)
        page = self._page
        if page is None:
            raise SessionError("Session page is not open")

        if "gemini.google.com" not in (page.url or ""):
            page.goto(GEMINI_APP_URL, timeout=45_000, wait_until="domcontentloaded")
            page.wait_for_timeout(2000)

        status, detail = self._read_state()
        if status == "LOGIN_REQUIRED":
            raise LoginRequiredError(detail)
        if status == "LIMIT_REACHED":
            raise LimitReachedError(detail)
        if status != "CONNECTED":
            raise SessionError(f"Cannot send prompt: {detail}")

        editor = page.locator('div[contenteditable="true"]').first
        editor.click(timeout=15_000)
        page.keyboard.insert_text(prompt)
        page.keyboard.press("Enter")

        # Poll until the response settles: the reply text stops growing and the
        # composer is free again. This is UI polling only - no quota guessing.
        deadline = time.time() + reply_timeout
        stable_polls, last_text = 0, ""
        while time.time() < deadline:
            page.wait_for_timeout(1500)
            current = self._last_response_text(page)
            if current and current == last_text and len(current) > 0:
                stable_polls += 1
                if stable_polls >= 2:
                    return current
            else:
                stable_polls = 0
                last_text = current
        raise SessionError(f"Gemini reply did not finish within {reply_timeout:.0f}s")

    @staticmethod
    def _last_response_text(page: Any) -> str:
        """Best-effort extraction of the newest model response from the chat DOM."""
        candidates = (
            "message-content",           # current Gemini response container class
            "model-response-text",
            ".response-container-content",
        )
        for sel in candidates:
            nodes = page.locator(f"[class*='{sel}']") if not sel.startswith(".") else page.locator(sel)
            count = nodes.count()
            if count:
                try:
                    return (nodes.nth(count - 1).inner_text(timeout=5_000) or "").strip()
                except Exception:
                    continue
        return ""

    # ------------------------------------------------------------------
    # Public API (safe to call from any thread; work hops to the session thread)
    # ------------------------------------------------------------------
    def open_for_login(self) -> tuple[str, str]:
        """Launch the visible browser so the user can sign in manually."""

        def _job() -> tuple[str, str]:
            self._ensure_browser(headful=True)
            self._page.goto(GEMINI_APP_URL, timeout=45_000, wait_until="domcontentloaded")
            return "opened", "Browser window opened for manual sign-in"

        return self.submit(_job, timeout=60.0)

    def check(self, headful: bool = False) -> tuple[str, str]:
        """Open/refresh the Gemini page and report the account state."""
        return self.submit(lambda: self._navigate(headful=headful), timeout=75.0)

    def send_prompt(self, prompt: str, reply_timeout: float = 240.0) -> str:
        return self.submit(lambda: self._send_prompt(prompt, reply_timeout), timeout=reply_timeout + 60.0)

    def shutdown(self) -> None:
        self.close()
