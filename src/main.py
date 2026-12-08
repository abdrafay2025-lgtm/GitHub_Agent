"""
Main Orchestrator for the GitHub Repository Intelligence Agent.

Coordinates discovery, deduplication, safe file inspection, structured AI analysis,
scoring calculations, Supabase persistence, report generation, and Resend email delivery.
Ensures single-repository failures do not crash the run and records telemetry.
"""

from __future__ import annotations

import sys
import time
import uuid
from datetime import timezone

from config.settings import get_settings
from src.ai_analyzer import AIAnalyzer
from src.database import DatabaseClient
from src.email_sender import EmailSender
from src.github_discovery import GitHubDiscoveryEngine
from src.report_generator import AnalyzedRepositoryEntry, ReportGenerator, RunStatistics
from src.repository_analyzer import RepositoryAnalyzer
from src.repository_filter import RepositoryFilter
from src.scoring_engine import ScoringEngine
from src.utils import mask_sensitive_text, setup_logger, utc_now

logger = setup_logger("main_orchestrator")


def run_pipeline() -> int:
    """
    Execute a single autonomous cycle of the GitHub Intelligence Agent.
    Returns 0 on success, 1 on critical unhandled failure.
    """
    run_id = str(uuid.uuid4())
    start_time = utc_now()
    perf_start = time.perf_counter()

    logger.info("==================================================================")
    logger.info("Starting GitHub Intelligence Agent Run ID: %s", run_id)
    logger.info("Cycle Start Timestamp: %s", start_time.isoformat())
    logger.info("==================================================================")

    try:
        settings = get_settings()
        logger.info("Configuration loaded: %s", settings.masked_summary())
    except Exception as exc:
        logger.critical("Failed to load or validate application settings: %s", exc)
        return 1

    # Initialize modules
    db = DatabaseClient(settings)
    discovery = GitHubDiscoveryEngine(settings)
    repo_filter = RepositoryFilter(settings)
    analyzer = RepositoryAnalyzer(settings)
    ai_analyzer = AIAnalyzer(settings)
    scoring = ScoringEngine(settings)
    report_gen = ReportGenerator(settings.reports_dir)
    email_sender = EmailSender(settings)

    failed_repos: list[str] = []
    analyzed_entries: list[AnalyzedRepositoryEntry] = []
    total_discovered_count = 0
    new_repos_count = 0

    try:
        # STEP 1: Fetch known repositories from Supabase to prevent duplicates
        logger.info("Fetching previously analyzed repositories from Supabase...")
        known_repos = db.get_known_repositories()
        logger.info("Found %d existing repositories in database records.", len(known_repos))

        # STEP 2: Execute multi-strategy GitHub discovery
        logger.info("Beginning repository discovery across all target categories...")
        discovered_candidates = discovery.discover_candidates()
        total_discovered_count = len(discovered_candidates)

        # Count truly new repositories not yet seen in DB
        for c in discovered_candidates:
            if c.github_id not in known_repos:
                new_repos_count += 1

        # STEP 3: Apply filtering, spam removal, and re-analysis checks
        selected_candidates = repo_filter.filter_and_rank_candidates(
            candidates=discovered_candidates,
            known_repos_by_id=known_repos,
        )
        skipped_count = total_discovered_count - len(selected_candidates)

        # STEP 4: Inspect, analyze with AI, score, and persist selected repositories
        logger.info("Proceeding to deep inspection of %d candidate repositories...", len(selected_candidates))

        for idx, candidate in enumerate(selected_candidates, start=1):
            logger.info(
                "[%d/%d] Inspecting candidate: %s (★ %d)",
                idx,
                len(selected_candidates),
                candidate.full_name,
                candidate.stars_count,
            )

            try:
                # 4a. Safe representative file sampling via REST
                repo_context = analyzer.inspect_repository(candidate)

                # 4b. AI structured reasoning
                ai_report = ai_analyzer.analyze_repository(repo_context)

                # 4c. Weighted multi-dimensional scoring
                scores = scoring.compute_scores(repo_context, ai_report)

                # 4d. Persist results in Supabase (unless dry_run is active)
                if not settings.dry_run:
                    db.upsert_repository_record(
                        candidate=candidate,
                        ai_report=ai_report,
                        score_breakdown=scores,
                    )

                analyzed_entries.append(
                    AnalyzedRepositoryEntry(
                        candidate=candidate,
                        ai_report=ai_report,
                        scores=scores,
                    )
                )

            except Exception as repo_exc:
                logger.error(
                    "Error inspecting %s: %s. Continuing with next candidate.",
                    candidate.full_name,
                    mask_sensitive_text(str(repo_exc)),
                )
                failed_repos.append(candidate.full_name)
                db.record_error_log(run_id, f"Analyze {candidate.full_name}", str(repo_exc))
                continue

        # Sort analyzed entries by final overall score descending
        analyzed_entries.sort(key=lambda e: e.scores.final_weighted_score, reverse=True)
        top_10 = analyzed_entries[:10]

        # STEP 5: Compile run telemetry
        completed_at = utc_now()
        duration_seconds = time.perf_counter() - perf_start

        stats = RunStatistics(
            run_id=run_id,
            started_at=start_time,
            completed_at=completed_at,
            duration_seconds=duration_seconds,
            total_discovered=total_discovered_count,
            total_analyzed=len(analyzed_entries),
            new_repositories_count=new_repos_count,
            skipped_count=skipped_count,
            errors_count=len(failed_repos),
            failed_repos=failed_repos,
        )

        # Record execution run summary to database
        if not settings.dry_run:
            top_ids = [entry.candidate.github_id for entry in top_10]
            db.record_execution_run(
                run_id=run_id,
                total_discovered=total_discovered_count,
                total_analyzed=len(analyzed_entries),
                top_repo_ids=top_ids,
                status="completed" if not failed_repos else "completed_with_errors",
                error_message=f"{len(failed_repos)} repos failed" if failed_repos else None,
                duration_seconds=duration_seconds,
            )

        # STEP 6: Generate reports & dispatch email
        logger.info("Generating multi-format intelligence reports...")
        html_report = report_gen.generate_html_report(top_10, stats)
        text_report = report_gen.generate_plain_text_report(top_10, stats)
        report_gen.save_reports_locally(html_report, text_report, run_id)

        subject = (
            f"GitHub Intelligence Briefing — {completed_at.strftime('%b %d, %H:%M UTC')} "
            f"({len(top_10)} Top Projects)"
        )

        logger.info("Dispatching briefing email via Resend...")
        email_sender.send_report(
            subject=subject,
            html_content=html_report,
            text_content=text_report,
            idempotency_key=f"run-{run_id}",
        )

        logger.info("==================================================================")
        logger.info("Run %s completed successfully in %.2f seconds.", run_id, duration_seconds)
        logger.info("==================================================================")
        return 0

    except Exception as fatal_exc:
        logger.critical("Fatal failure during intelligence run: %s", fatal_exc, exc_info=True)
        try:
            db.record_error_log(run_id, "Fatal Pipeline Failure", str(fatal_exc))
            db.record_execution_run(
                run_id=run_id,
                total_discovered=total_discovered_count,
                total_analyzed=len(analyzed_entries),
                top_repo_ids=[],
                status="fatal_error",
                error_message=str(fatal_exc),
                duration_seconds=time.perf_counter() - perf_start,
            )
        except Exception:
            pass
        return 1

    finally:
        discovery.close()
        analyzer.close()


if __name__ == "__main__":
    sys.exit(run_pipeline())