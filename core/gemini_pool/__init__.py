"""Gemini Chat account pool (browser-based, no Gemini API dependency)."""

from core.gemini_pool.controller import (
    GeminiPool,
    NoAccountAvailableError,
    PoolPausedError,
    get_pool,
)
from core.gemini_pool.sessions import (
    LimitReachedError,
    LoginRequiredError,
    SessionError,
)
from core.gemini_pool.store import (
    JOB_ACTIVE,
    JOB_COMPLETED,
    JOB_ERROR,
    JOB_PAUSED,
    STATUS_AVAILABLE,
    STATUS_CONNECTED,
    STATUS_DISABLED,
    STATUS_DISCONNECTED,
    STATUS_LIMIT_REACHED,
    STATUS_LOGIN_REQUIRED,
    STATUS_NEEDS_ATTENTION,
    STATUS_SESSION_EXPIRED,
    ALL_STATUSES,
)

__all__ = [
    "GeminiPool",
    "PoolPausedError",
    "NoAccountAvailableError",
    "SessionError",
    "LoginRequiredError",
    "LimitReachedError",
    "get_pool",
    "ALL_STATUSES",
    "JOB_ACTIVE",
    "JOB_PAUSED",
    "JOB_COMPLETED",
    "JOB_ERROR",
    "STATUS_AVAILABLE",
    "STATUS_CONNECTED",
    "STATUS_DISCONNECTED",
    "STATUS_DISABLED",
    "STATUS_LIMIT_REACHED",
    "STATUS_LOGIN_REQUIRED",
    "STATUS_NEEDS_ATTENTION",
    "STATUS_SESSION_EXPIRED",
]
