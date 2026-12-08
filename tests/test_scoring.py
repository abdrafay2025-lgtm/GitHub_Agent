"""
Unit tests for ScoringEngine.

Validates multi-dimensional weighted score calculation, dynamic community activity
scoring, transparent adjustment for missing documentation or CI/CD, and confidence evaluation.
"""

from __future__ import annotations

import pytest
from pydantic import SecretStr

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
from src.github_discovery import DiscoveredRepoCandidate
from src.repository_analyzer import InspectedFile, RepositoryContext
from src.scoring_engine import ScoringEngine
from src.utils import utc_iso_format


@pytest.fixture
def scoring_settings() -> Settings:
    return Settings(
        github_token=SecretStr("mock-token"),
        openai_api_key=SecretStr("mock-key"),
        supabase_url="https://test.supabase.co",
        supabase_key=SecretStr("mock-key"),
        resend_api_key=SecretStr("mock-key"),
        email_from="agent@test.com",
        email_to="recipient@test.com",
        weight_technical_quality=0.25,
        weight_innovation=0.20,
        weight_documentation=0.15,
        weight_maintainability=0.15,
        weight_testing=0.10,
        weight_community_activity=0.15,
    )


def build_mock_context(
    stars: int = 50,
    has_tests: bool = True,
    has_ci_cd: bool = True,
    has_readme: bool = True,
) -> RepositoryContext:
    now_iso = utc_iso_format()
    candidate = DiscoveredRepoCandidate(
        github_id=5001,
        name="test-project",
        full_name="org/test-project",
        owner="org",
        html_url="https://github.com/org/test-project",
        description="A great tool",
        language="TypeScript",
        topics=["ai-agent", "mcp"],
        stars_count=stars,
        forks_count=10,
        open_issues_count=3,
        default_branch="main",
        created_at=now_iso,
        updated_at=now_iso,
        pushed_at=now_iso,
        discovery_strategy="test_strategy",
        discovered_category="AI Agents",
    )
    return RepositoryContext(
        candidate=candidate,
        readme_content="# Readme Content" if has_readme else "",
        directory_tree_sample=["src/index.ts", "package.json"],
        inspected_files=[
            InspectedFile(path="package.json", size_bytes=500, content="{}"),
            InspectedFile(path="src/index.ts", size_bytes=1000, content="console.log('hi');"),
        ],
        total_files_in_tree=20,
        detected_ecosystems=["Node/TypeScript"],
        has_tests=has_tests,
        has_ci_cd=has_ci_cd,
        has_docker=True,
    )


def build_mock_ai_report() -> RepositoryAnalysisReport:
    return RepositoryAnalysisReport(
        repo_full_name="org/test-project",
        github_id=5001,
        executive_summary="Solid framework.",
        project_overview=ProjectOverview(
            what_it_does="Workflow orchestration",
            problem_it_solves="Task coordination",
            intended_users=["Developers"],
        ),
        main_features=MainFeatures(
            core_features=["Fast routing"],
            advanced_features=["Event loops"],
            integrations=["Redis"],
            supported_platforms=["Docker"],
        ),
        technical_architecture=TechnicalArchitecture(
            primary_language="TypeScript",
            frameworks=["Node.js"],
            libraries=["Axios"],
            architecture_style="Modular",
            external_dependencies=["Redis"],
        ),
        drawbacks_and_limitations=[
            DrawbackItem(
                category="testing",
                evidence_status="confirmed_drawback",
                description="Zero unit tests found in repository",
                file_reference="tests/",
            )
        ],
        improvement_opportunities=ImprovementOpportunities(
            suggested_features=["CLI installer"],
            architecture_improvements=["Dependency injection"],
            developer_experience_improvements=["Add examples"],
        ),
        competitive_analysis=CompetitiveAnalysis(
            unique_selling_point="Lightweight footprint",
            strengths=["Simple configuration"],
            potential_alternatives=["Temporal"],
        ),
        scores=ScoringScores(
            technical_quality=8.0,
            documentation=7.5,
            maintainability=8.0,
            innovation=8.5,
            overall_score=8.0,
            confidence="high",
        ),
    )


def test_compute_scores_valid_range(scoring_settings: Settings) -> None:
    engine = ScoringEngine(scoring_settings)
    ctx = build_mock_context()
    ai_rep = build_mock_ai_report()

    breakdown = engine.compute_scores(ctx, ai_rep)

    assert 0.0 <= breakdown.final_weighted_score <= 10.0
    assert 0.0 <= breakdown.technical_quality <= 10.0
    assert breakdown.confidence_rating in {"high", "medium", "low"}
    assert len(breakdown.applied_weights) == 6


def test_missing_readme_applies_transparent_penalty(scoring_settings: Settings) -> None:
    engine = ScoringEngine(scoring_settings)
    ctx_no_readme = build_mock_context(has_readme=False)
    ai_rep = build_mock_ai_report()

    breakdown = engine.compute_scores(ctx_no_readme, ai_rep)

    # Documentation score should be reduced and an adjustment logged
    assert any("Documentation penalized" in adj for adj in breakdown.score_adjustments)
    assert breakdown.documentation < ai_rep.scores.documentation


def test_community_activity_scoring_scales_with_stars(scoring_settings: Settings) -> None:
    engine = ScoringEngine(scoring_settings)
    low_ctx = build_mock_context(stars=2)
    high_ctx = build_mock_context(stars=500)

    low_score = engine.calculate_community_activity_score(low_ctx)
    high_score = engine.calculate_community_activity_score(high_ctx)

    assert high_score > low_score
    assert low_score >= 1.0  # Does not zero-out low star repos