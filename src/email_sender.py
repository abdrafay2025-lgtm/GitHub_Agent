"""
Email Sender Engine.

Dispatches intelligence reports via Resend REST API using httpx.
Includes delivery idempotency, exponential backoff retries, recipient validation,
and comprehensive error logging.
"""

from __future__ import annotations

from typing import Any

import httpx

from config.settings import Settings
from src.utils import execute_with_retry, setup_logger

logger = setup_logger("email_sender")


class EmailSender:
    """Dispatches multipart HTML & text intelligence emails using Resend."""

    RESEND_API_URL = "https://api.resend.com/emails"

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.headers = {
            "Authorization": f"Bearer {self.settings.resend_api_key.get_secret_value()}",
            "Content-Type": "application/json",
            "User-Agent": "GitHub-Intelligence-Agent/1.0",
        }

    def send_report(
        self,
        subject: str,
        html_content: str,
        text_content: str,
        idempotency_key: str | None = None,
    ) -> dict[str, Any]:
        """
        Send HTML and plain-text report to configured recipients via Resend.
        """
        if self.settings.dry_run:
            logger.info("DRY_RUN is enabled. Skipping actual email dispatch to %s", self.settings.email_to)
            return {"id": "dry_run_mock_id", "status": "dry_run"}

        recipients = self.settings.email_recipients
        if not recipients:
            raise ValueError("No recipient email addresses configured in EMAIL_TO.")

        payload: dict[str, Any] = {
            "from": self.settings.email_from,
            "to": recipients,
            "subject": subject,
            "html": html_content,
            "text": text_content,
        }

        request_headers = dict(self.headers)
        if idempotency_key:
            # Prevents duplicate email delivery in the event of HTTP retries
            request_headers["Idempotency-Key"] = idempotency_key

        def _dispatch() -> dict[str, Any]:
            with httpx.Client(timeout=self.settings.request_timeout_seconds) as client:
                response = client.post(
                    self.RESEND_API_URL,
                    json=payload,
                    headers=request_headers,
                )
                if response.status_code >= 400:
                    logger.error("Resend API rejected message with HTTP %d: %s", response.status_code, response.text)
                response.raise_for_status()
                return response.json()

        try:
            result = execute_with_retry(
                _dispatch,
                max_retries=self.settings.max_retries,
                base_delay=self.settings.retry_base_delay_seconds,
                logger=logger,
                action_name=f"Send email via Resend to {recipients}",
            )
            email_id = result.get("id", "unknown")
            logger.info("Intelligence report successfully dispatched via Resend. Email ID: %s", email_id)
            return result
        except Exception as exc:
            logger.error("Failed to send email report via Resend: %s", exc)
            raise