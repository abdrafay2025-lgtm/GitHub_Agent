"""
Database Persistence Layer.

Manages interactions with Supabase PostgreSQL using Supabase Python Client.
Implements idempotency, stores star/fork historical snapshots, updates repository
records, and records run logs and execution errors.
"""

from __future__ import annotations

import json
from typing import Any

from supabase import Client, create_client

from config.settings import Settings
from src.ai_analyzer import RepositoryAnalysisReport
from src.github_discovery import DiscoveredRepoCandidate
from src.scoring_engine import ScoreBreakdown
from src.utils import execute_with_retry, setup_logger, utc_iso_format

logger = setup_logger("database")


class DatabaseClient:
    """Supabase PostgreSQL persistence provider."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.supabase: Client = create_client(
            supabase_url=self.settings.supabase_url,
            supabase_key=self.settings.supabase_key.get_secret_value(),
        )

    def get_known_repositories(self) -> dict[int, dict[str, Any]]:
        """Fetch all previously recorded repository IDs and metadata to prevent duplicates."""
        def _fetch() -> list[dict[str, Any]]:
            resp = self.supabase.table("repositories").select("github_id, full_name, last_analyzed_at, stars_count").execute()
            return resp.data or []

        try:
            records = execute_with_retry(
                _fetch,
                max_retries=self.settings.max_retries,
                base_delay=self.settings.retry_base_delay_seconds,
                logger=logger,
                action_name="Fetch known repositories from Supabase",
            )
            return {int(row["github_id"]): row for row in records if row.get("github_id") is not None}
        except Exception as exc:
            logger.error("Failed to query known repositories from Supabase: %s", exc)
            return {}

    def upsert_repository_record(
        self,
        candidate: DiscoveredRepoCandidate,
        ai_report: RepositoryAnalysisReport,
        score_breakdown: ScoreBreakdown,
    ) -> None:
        """
        Persist or update repository intelligence record and record star growth snapshots.
        """
        now_iso = utc_iso_format()

        # Serialize structured components safely for JSONB storage
        record_payload = {
            "github_id": candidate.github_id,
            "full_name": candidate.full_name,
            "name": candidate.name,
            "owner": candidate.owner,
            "html_url": candidate.html_url,
            "description": candidate.description,
            "language": candidate.language,
            "topics": candidate.topics,
            "stars_count": candidate.stars_count,
            "forks_count": candidate.forks_count,
            "open_issues_count": candidate.open_issues_count,
            "category": candidate.discovered_category,
            "license_spdx": candidate.license_spdx,
            "default_branch": candidate.default_branch,
            "repo_created_at": candidate.created_at,
            "repo_updated_at": candidate.updated_at,
            "repo_pushed_at": candidate.pushed_at,
            "last_discovered_at": now_iso,
            "last_analyzed_at": now_iso,
            # AI findings
            "executive_summary": ai_report.executive_summary,
            "project_overview": ai_report.project_overview.model_dump(),
            "main_features": ai_report.main_features.model_dump(),
            "technical_architecture": ai_report.technical_architecture.model_dump(),
            "drawbacks_and_limitations": [d.model_dump() for d in ai_report.drawbacks_and_limitations],
            "improvement_opportunities": ai_report.improvement_opportunities.model_dump(),
            "competitive_analysis": ai_report.competitive_analysis.model_dump(),
            # Scores & Confidence
            "technical_quality_score": score_breakdown.technical_quality,
            "documentation_score": score_breakdown.documentation,
            "maintainability_score": score_breakdown.maintainability,
            "innovation_score": score_breakdown.innovation,
            "testing_score": score_breakdown.testing,
            "community_score": score_breakdown.community_activity,
            "overall_score": score_breakdown.final_weighted_score,
            "confidence_rating": score_breakdown.confidence_rating,
            "score_breakdown": score_breakdown.model_dump(),
            "evidence_notes": ai_report.evidence_notes,
            "updated_at": now_iso,
        }

        def _upsert() -> None:
            # Upsert repository by unique github_id
            self.supabase.table("repositories").upsert(
                record_payload,
                on_conflict="github_id",
            ).execute()

            # Record historical snapshot for star & fork growth analytics
            self.supabase.table("repository_snapshots").insert(
                {
                    "github_id": candidate.github_id,
                    "stars_count": candidate.stars_count,
                    "forks_count": candidate.forks_count,
                    "recorded_at": now_iso,
                }
            ).execute()

        try:
            execute_with_retry(
                _upsert,
                max_retries=self.settings.max_retries,
                base_delay=self.settings.retry_base_delay_seconds,
                logger=logger,
                action_name=f"Upsert repository {candidate.full_name}",
            )
            logger.info("Successfully persisted analysis for %s in Supabase", candidate.full_name)
        except Exception as exc:
            logger.error("Failed to upsert repository %s: %s", candidate.full_name, exc)
            raise

    def record_execution_run(
        self,
        run_id: str,
        total_discovered: int,
        total_analyzed: int,
        top_repo_ids: list[int],
        status: str,
        error_message: str | None = None,
        duration_seconds: float = 0.0,
    ) -> None:
        """Record batch execution run metadata into the database."""
        payload = {
            "run_id": run_id,
            "executed_at": utc_iso_format(),
            "total_discovered": total_discovered,
            "total_analyzed": total_analyzed,
            "top_repo_ids": top_repo_ids,
            "status": status,
            "error_message": error_message,
            "duration_seconds": round(duration_seconds, 2),
        }

        try:
            self.supabase.table("execution_runs").insert(payload).execute()
        except Exception as exc:
            logger.warning("Failed to record execution run log: %s", exc)

    def record_error_log(self, run_id: str, context: str, error_msg: str) -> None:
        """Safely write error traces to the error_logs table."""
        try:
            self.supabase.table("error_logs").insert(
                {
                    "run_id": run_id,
                    "context": context,
                    "error_message": error_msg[:2000],
                    "created_at": utc_iso_format(),
                }
            ).execute()
        except Exception as exc:
            logger.debug("Failed saving error log to DB: %s", exc)