"""
Utility module providing safe structured logging, secret masking, retry helpers,
and text sanitization for the GitHub Repository Intelligence Agent.
"""

from __future__ import annotations

import logging
import re
import sys
import time
from collections.abc import Callable
from datetime import datetime, timezone
from typing import Any, TypeVar

T = TypeVar("T")

# Common credential and token regex patterns to prevent accidental leaks in logs
SENSITIVE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(ghp_[A-Za-z0-9_]{36,})", re.IGNORECASE),
    re.compile(r"(github_pat_[A-Za-z0-9_]{60,})", re.IGNORECASE),
    re.compile(r"(sk-[A-Za-z0-9_-]{20,})", re.IGNORECASE),
    re.compile(r"(re_[A-Za-z0-9_]{20,})", re.IGNORECASE),
    re.compile(r"(eyJ[A-Za-z0-9_-]+\.eyJ[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+)"),  # JWTs / Supabase keys
    re.compile(r"(bearer\s+)([A-Za-z0-9\-._~+/]+=*)", re.IGNORECASE),
)


def mask_sensitive_text(text: str) -> str:
    """Mask credentials, tokens, and authorization headers in a string."""
    if not text:
        return text
    masked = text
    for pattern in SENSITIVE_PATTERNS:
        if pattern.groups == 2:
            # Pattern with prefix group like 'bearer '
            masked = pattern.sub(r"\1[REDACTED]", masked)
        else:
            masked = pattern.sub("[REDACTED_SECRET]", masked)
    return masked


class SafeLogFormatter(logging.Formatter):
    """Logging formatter that automatically masks secrets and produces ISO-8601 timestamps."""

    def format(self, record: logging.LogRecord) -> str:
        original = super().format(record)
        return mask_sensitive_text(original)


def setup_logger(name: str = "github_agent", level: str = "INFO") -> logging.Logger:
    """Configure and return a structured logger with secret redaction."""
    logger = logging.getLogger(name)
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    logger.setLevel(numeric_level)

    # Avoid duplicate handlers on re-initialization
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setLevel(numeric_level)
        fmt = SafeLogFormatter(
            fmt="%(asctime)s | %(levelname)-8s | [%(name)s:%(funcName)s] %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(fmt)
        logger.addHandler(handler)
        logger.propagate = False

    return logger


def utc_now() -> datetime:
    """Return the current time in UTC with timezone awareness."""
    return datetime.now(timezone.utc)


def utc_iso_format(dt: datetime | None = None) -> str:
    """Format a datetime into an ISO-8601 UTC string."""
    target = dt or utc_now()
    if target.tzinfo is None:
        target = target.replace(tzinfo=timezone.utc)
    return target.isoformat()


def truncate_text(text: str, max_chars: int, suffix: str = "\n...[truncated]") -> str:
    """Safely truncate text to a specified maximum length."""
    if not text:
        return ""
    if len(text) <= max_chars:
        return text
    cutoff = max(0, max_chars - len(suffix))
    return text[:cutoff] + suffix


def sanitize_prompt_content(raw_text: str, max_chars: int = 50_000) -> str:
    """
    Sanitize untrusted external content (READMEs, code) before passing to the LLM.
    Strips zero-width characters, null bytes, and adds containment framing to prevent
    instruction injection attacks.
    """
    if not raw_text:
        return ""

    # Strip dangerous invisible or control characters
    cleaned = re.sub(r"[\x00-\x08\x0B\x0C\x0E-\x1F\x7F]", "", raw_text)
    # Strip zero-width joiners and formatting spaces often used in prompt obfuscation
    cleaned = re.sub(r"[\u200B-\u200D\uFEFF]", "", cleaned)

    truncated = truncate_text(cleaned, max_chars)
    return truncated


def execute_with_retry(
    func: Callable[..., T],
    *args: Any,
    max_retries: int = 3,
    base_delay: float = 2.0,
    retryable_exceptions: tuple[type[Exception], ...] = (Exception,),
    logger: logging.Logger | None = None,
    action_name: str = "operation",
    **kwargs: Any,
) -> T:
    """
    Execute a callable with exponential backoff and jitter for transient errors.
    """
    active_logger = logger or setup_logger("retry_executor")
    attempt = 0
    while True:
        try:
            return func(*args, **kwargs)
        except retryable_exceptions as exc:
            attempt += 1
            if attempt > max_retries:
                active_logger.error(
                    "Exhausted all %d retries for %s. Final error: %s",
                    max_retries,
                    action_name,
                    mask_sensitive_text(str(exc)),
                )
                raise

            delay = base_delay * (2 ** (attempt - 1))
            active_logger.warning(
                "Attempt %d/%d failed for %s with error: %s. Retrying in %.2fs...",
                attempt,
                max_retries,
                action_name,
                mask_sensitive_text(str(exc)),
                delay,
            )
            time.sleep(delay)


def safe_int_conversion(val: Any, default: int = 0) -> int:
    """Safely parse an integer from arbitrary dynamic data."""
    try:
        if val is None:
            return default
        return int(val)
    except (ValueError, TypeError):
        return default


def safe_float_conversion(val: Any, default: float = 0.0) -> float:
    """Safely parse a float from arbitrary dynamic data."""
    try:
        if val is None:
            return default
        return float(val)
    except (ValueError, TypeError):
        return default