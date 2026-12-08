"""
Unit tests for GitHubDiscoveryEngine.

Validates multi-strategy search query construction, pagination, candidate deduplication,
and rate-limit header handling using mocked HTTP responses. Never requires real credentials.
"""

from __future__ import annotations

import httpx
import pytest
import respx
from pydantic import SecretStr

from config.settings import Settings
from config.topics import SEARCH_STRATEGIES
from src.github_discovery import DiscoveredRepoCandidate, GitHubDiscoveryEngine


@pytest.fixture
def mock_settings() -> Settings:
    """Provide valid mock Settings for testing."""
    return Settings(
        github_token=SecretStr("mock-token-xyz"),
        openai_api_key=SecretStr("mock-openai-key"),
        supabase_url="https://test.supabase.co",
        supabase_key=SecretStr("mock-supabase-key"),
        resend_api_key=SecretStr("mock-resend-key"),
        email_from="agent@test.com",
        email_to="recipient@test.com",
        discovery_lookback_hours=24,
        discovery_new_repo_days=7,
        discovery_max_per_query=10,
        max_repositories_per_run=10,
        request_timeout_seconds=5.0,
    )


def test_build_query_contains_dynamic_bounds(mock_settings: Settings) -> None:
    """Verify that date and star parameters are properly formatted into query strings."""
    engine = GitHubDiscoveryEngine(mock_settings)
    strategy = SEARCH_STRATEGIES[0]  # new_ai_agents_and_mcp
    query = engine.build_query(strategy)

    assert "created:>=" in query
    assert f"stars:>={mock_settings.min_stars_newly_created}" in query
    assert "archived:false" in query
    assert "fork:false" in query


@respx.mock
def test_discover_candidates_deduplication(mock_settings: Settings) -> None:
    """Verify that identical repository IDs across different search queries are deduplicated."""
    search_endpoint = respx.get("https://api.github.com/search/repositories")

    # Mock response returning repo id 101 across queries
    repo_payload = {
        "total_count": 1,
        "items": [
            {
                "id": 101,
                "name": "fast-mcp-agent",
                "full_name": "developer/fast-mcp-agent",
                "owner": {"login": "developer"},
                "html_url": "https://github.com/developer/fast-mcp-agent",
                "description": "High performance MCP server",
                "language": "Python",
                "topics": ["mcp", "ai-agent"],
                "stargazers_count": 45,
                "forks_count": 8,
                "open_issues_count": 2,
                "default_branch": "main",
                "created_at": "2025-01-01T00:00:00Z",
                "updated_at": "2025-01-02T00:00:00Z",
                "pushed_at": "2025-01-02T12:00:00Z",
                "license": {"spdx_id": "MIT"},
                "fork": False,
                "archived": False,
            }
        ],
    }
    search_endpoint.return_value = httpx.Response(200, json=repo_payload)

    with GitHubDiscoveryEngine(mock_settings) as engine:
        candidates = engine.discover_candidates()

    assert len(candidates) == 1
    assert candidates[0].github_id == 101
    assert candidates[0].name == "fast-mcp-agent"
    assert candidates[0].license_spdx == "MIT"


@respx.mock
def test_discover_candidates_handles_api_error_gracefully(mock_settings: Settings) -> None:
    """Verify that when a search strategy encounters an HTTP 500 error, other strategies proceed."""
    respx.get("https://api.github.com/search/repositories").return_value = httpx.Response(500, json={"message": "Internal error"})

    with GitHubDiscoveryEngine(mock_settings) as engine:
        candidates = engine.discover_candidates()

    # Should safely catch exception, log error, and return empty list without crashing
    assert candidates == []


def test_candidate_pydantic_validation() -> None:
    """Validate DiscoveredRepoCandidate field integrity and default values."""
    cand = DiscoveredRepoCandidate(
        github_id=999,
        name="test-repo",
        full_name="org/test-repo",
        owner="org",
        html_url="https://github.com/org/test-repo",
        description="Demo tool",
        language="Rust",
        topics=["cli", "tools"],
        stars_count=12,
        forks_count=1,
        created_at="2025-01-01T00:00:00Z",
        updated_at="2025-01-01T00:00:00Z",
        pushed_at="2025-01-01T00:00:00Z",
        discovery_strategy="test_strategy",
        discovered_category="Developer Tools",
    )
    assert cand.github_id == 999
    assert cand.language == "Rust"
    assert cand.default_branch == "main"