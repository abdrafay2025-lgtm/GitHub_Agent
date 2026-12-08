"""
Unit tests for RepositoryAnalyzer and AIAnalyzer.

Verifies safe file selection (binary and secret exclusion), README fetching,
and OpenAI Structured Outputs validation with mocked HTTP responses.
"""

from __future__ import annotations

import base64
import httpx
from pydantic import SecretStr
import pytest
import respx

from config.settings import Settings
from src.ai_analyzer import AIAnalyzer, RepositoryAnalysisReport
from src.github_discovery import DiscoveredRepoCandidate
from src.repository_analyzer import RepositoryAnalyzer, RepositoryContext
from src.utils import utc_iso_format


@pytest.fixture
def mock_settings() -> Settings:
    return Settings(
        github_token=SecretStr("mock-token"),
        openai_api_key=SecretStr("mock-openai-key"),
        supabase_url="https://test.supabase.co",
        supabase_key=SecretStr("mock-supabase-key"),
        resend_api_key=SecretStr("mock-resend-key"),
        email_from="agent@test.com",
        email_to="recipient@test.com",
        max_files_per_repo=5,
        max_file_size_bytes=10_000,
        request_timeout_seconds=5.0,
    )


def test_is_file_eligible_excludes_sensitive_and_binary_files(mock_settings: Settings) -> None:
    analyzer = RepositoryAnalyzer(mock_settings)

    # Excluded files
    assert analyzer.is_file_eligible(".env", 50) is False
    assert analyzer.is_file_eligible("secrets.json", 100) is False
    assert analyzer.is_file_eligible("id_rsa", 1200) is False
    assert analyzer.is_file_eligible("model.pt", 500) is False
    assert analyzer.is_file_eligible("node_modules/lib.js", 50) is False
    assert analyzer.is_file_eligible("large_file.py", 999_999) is False  # Exceeds max_file_size_bytes

    # Eligible files
    assert analyzer.is_file_eligible("pyproject.toml", 800) is True
    assert analyzer.is_file_eligible("package.json", 600) is True
    assert analyzer.is_file_eligible("src/main.rs", 1500) is True
    assert analyzer.is_file_eligible(".github/workflows/ci.yml", 400) is True


@respx.mock
def test_fetch_readme_decodes_base64(mock_settings: Settings) -> None:
    raw_markdown = "# Awesome Framework\nA high-performance library."
    encoded_bytes = base64.b64encode(raw_markdown.encode("utf-8")).decode("ascii")

    respx.get("https://api.github.com/repos/org/repo/readme").return_value = httpx.Response(
        200,
        json={"content": encoded_bytes, "encoding": "base64"},
    )

    analyzer = RepositoryAnalyzer(mock_settings)
    readme = analyzer.fetch_readme("org", "repo")
    assert "Awesome Framework" in readme


def test_select_representative_files_prioritizes_manifests_and_ci(mock_settings: Settings) -> None:
    analyzer = RepositoryAnalyzer(mock_settings)
    tree = [
        {"path": "random_image.png", "type": "blob", "size": 100},
        {"path": "package.json", "type": "blob", "size": 500},
        {"path": ".github/workflows/test.yml", "type": "blob", "size": 300},
        {"path": "tests/test_core.py", "type": "blob", "size": 700},
        {"path": "src/core.py", "type": "blob", "size": 1200},
        {"path": "src/helper.py", "type": "blob", "size": 900},
    ]

    selected = analyzer.select_representative_files(tree)
    selected_paths = [item["path"] for item in selected]

    assert "package.json" in selected_paths
    assert ".github/workflows/test.yml" in selected_paths
    assert "tests/test_core.py" in selected_paths
    assert len(selected) <= mock_settings.max_files_per_repo


def test_ai_analyzer_pydantic_schema_integrity() -> None:
    """Validate RepositoryAnalysisReport schema instantiation and validation."""
    report_dict = {
        "repo_full_name": "test-org/fast-agent",
        "github_id": 12345,
        "executive_summary": "High speed agent framework written in Rust.",
        "project_overview": {
            "what_it_does": "Provides concurrent agent routing",
            "problem_it_solves": "Reduces LLM invocation latency",
            "intended_users": ["AI Systems Engineers"],
        },
        "main_features": {
            "core_features": ["Actor concurrency", "Zero-copy serialization"],
            "advanced_features": ["Dynamic prompt cache"],
            "integrations": ["OpenAI", "Anthropic"],
            "supported_platforms": ["Linux", "macOS", "Docker"],
        },
        "technical_architecture": {
            "primary_language": "Rust",
            "frameworks": ["Tokio", "Axum"],
            "libraries": ["serde", "reqwest"],
            "architecture_style": "Async Event-Driven Actor System",
            "external_dependencies": ["Redis"],
        },
        "drawbacks_and_limitations": [
            {
                "category": "documentation",
                "evidence_status": "potential_concern",
                "description": "API reference documentation is minimal",
                "file_reference": "README.md",
            }
        ],
        "improvement_opportunities": {
            "suggested_features": ["Add WebSocket telemetry stream"],
            "architecture_improvements": ["Abstract LLM client behind a trait"],
            "developer_experience_improvements": ["Add Docker Compose quickstart"],
        },
        "competitive_analysis": {
            "unique_selling_point": "Built with native Rust async runtime",
            "strengths": ["Extreme throughput and low memory footprint"],
            "potential_alternatives": ["LangGraph", "AutoGPT"],
        },
        "scores": {
            "technical_quality": 9.0,
            "documentation": 6.5,
            "maintainability": 8.5,
            "innovation": 9.2,
            "overall_score": 8.5,
            "confidence": "high",
        },
        "evidence_notes": ["Analyzed Cargo.toml and src/lib.rs"],
    }

    report = RepositoryAnalysisReport.model_validate(report_dict)
    assert report.github_id == 12345
    assert report.scores.confidence == "high"
    assert report.drawbacks_and_limitations[0].evidence_status == "potential_concern"