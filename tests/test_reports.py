"""
Unit tests for ReportGenerator and EmailSender.

Validates HTML email compilation, text summary structure, file saving,
and Resend API dispatch with idempotency headers.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import httpx
import pytest
from pydantic import SecretStr
import respx

from config.settings import Settings
from src.ai_analyzer import (
    CompetitiveAnalysis,
    DrawbackItem,
    ImprovementOpportunities,
    MainFeatures,
    ProjectOverview,
    RepositoryAnalysisReport,
    ScoringScores,
    TechnicalArchitecture,
)
from src.email_sender import EmailSender
from src.github_discovery import DiscoveredRepoCandidate
from src.report_generator import AnalyzedRepositoryEntry, ReportGenerator, RunStatistics
from src.scoring_engine import ScoreBreakdown


@pytest.fixture
def test_entry() -> AnalyzedRepositoryEntry:
    cand = DiscoveredRepoCandidate(
        github_id=9001,
        name="agentic-flow",
        full_name="acme/agentic-flow",
        owner="acme",
        html_url="https://github.com/acme/agentic-flow",
        description="Autonomous multi-agent orchestration framework",
        language="Python",
        topics=["ai-agent", "rag"],
        stars_count=120,
        forks_count=15,
        default_branch="main",
        created_at="2025-01-01T00:00:00Z",
        updated_at="2025-01-02T00:00:00Z",
        pushed_at="2025-01-02T00:00:00Z",
        discovery_strategy="new_ai_agents_and_mcp",
        discovered_category="AI Agents",
    )
    ai_rep = RepositoryAnalysisReport(
        repo_full_name="acme/agentic-flow",
        github_id=9001,
        executive_summary="Orchestration library for complex LLM tasks.",
        project_overview=ProjectOverview(
            what_it_does="Coordinates parallel LLM calls",
            problem_it_solves="Reduces prompt pipeline latency",
            intended_users=["AI Engineers"],
        ),
        main_features=MainFeatures(
            core_features=["Async agent graph", "State checkpointing"],
            advanced_features=["Adaptive retries"],
            integrations=["OpenAI", "Pinecone"],
            supported_platforms=["Linux", "Docker"],
        ),
        technical_architecture=TechnicalArchitecture(
            primary_language="Python",
            frameworks=["Pydantic", "FastAPI"],
            libraries=["httpx"],
            architecture_style="Directed Acyclic Graph (DAG)",
            external_dependencies=["PostgreSQL"],
        ),
        drawbacks_and_limitations=[
            DrawbackItem(
                category="documentation",
                evidence_status="confirmed_drawback",
                description="Missing documentation for distributed mode",
                file_reference="docs/cluster.md",
            )
        ],
        improvement_opportunities=ImprovementOpportunities(
            suggested_features=["Web dashboard"],
            architecture_improvements=["Event-bus decoupling"],
            developer_experience_improvements=["Jupyter notebook tutorial"],
        ),
        competitive_analysis=CompetitiveAnalysis(
            unique_selling_point="Minimal memory footprint",
            strengths=["Native asyncio support"],
            potential_alternatives=["LangGraph"],
        ),
        scores=ScoringScores(
            technical_quality=8.8,
            documentation=7.0,
            maintainability=8.5,
            innovation=8.9,
            overall_score=8.4,
            confidence="high",
        ),
    )
    scores = ScoreBreakdown(
        technical_quality=8.8,
        innovation=8.9,
        documentation=7.0,
        maintainability=8.5,
        testing=8.0,
        community_activity=7.5,
        final_weighted_score=8.4,
        confidence_rating="high",
        applied_weights={"technical_quality": 0.25},
    )
    return AnalyzedRepositoryEntry(candidate=cand, ai_report=ai_rep, scores=scores)


@pytest.fixture
def mock_run_stats() -> RunStatistics:
    now = datetime.now(timezone.utc)
    return RunStatistics(
        run_id="test-run-12345678",
        started_at=now,
        completed_at=now,
        duration_seconds=12.4,
        total_discovered=35,
        total_analyzed=1,
        new_repositories_count=1,
        skipped_count=34,
        errors_count=0,
    )


def test_report_generator_html_and_text_content(
    tmp_path: Path,
    test_entry: AnalyzedRepositoryEntry,
    mock_run_stats: RunStatistics,
) -> None:
    generator = ReportGenerator(reports_dir=tmp_path)
    html_out = generator.generate_html_report([test_entry], mock_run_stats)
    text_out = generator.generate_plain_text_report([test_entry], mock_run_stats)

    assert "acme/agentic-flow" in html_out
    assert "8.4 / 10" in html_out
    assert "HIGH CONFIDENCE" in html_out.upper()
    assert "Missing documentation for distributed mode" in html_out

    assert "acme/agentic-flow" in text_out.lower()
    assert "Run ID: test-run-12345678" in text_out

    # Test file saving
    h_path, t_path = generator.save_reports_locally(html_out, text_out, "test-run-12345678")
    assert h_path.exists()
    assert t_path.exists()


@respx.mock
def test_email_sender_dispatches_with_idempotency_key() -> None:
    settings = Settings(
        github_token=SecretStr("mock-token"),
        openai_api_key=SecretStr("mock-key"),
        supabase_url="https://test.supabase.co",
        supabase_key=SecretStr("mock-key"),
        resend_api_key=SecretStr("mock-resend-key"),
        email_from="agent@domain.com",
        email_to="dev@domain.com",
        dry_run=False,
    )

    resend_route = respx.post("https://api.resend.com/emails").respond(
        200,
        json={"id": "email_msg_98765"},
    )

    sender = EmailSender(settings)
    result = sender.send_report(
        subject="Intelligence Report",
        html_content="<p>Report</p>",
        text_content="Report",
        idempotency_key="unique-cycle-key-1",
    )

    assert result["id"] == "email_msg_98765"
    assert resend_route.called
    request = resend_route.calls.last.request
    assert request.headers.get("Idempotency-Key") == "unique-cycle-key-1"