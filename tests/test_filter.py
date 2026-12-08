"""
Unit tests for RepositoryFilter.

Tests noise detection, category classification across multiple ecosystems,
and incremental re-analysis skipping logic.
"""

from __future__ import annotations

import datetime
from pydantic import SecretStr
import pytest

from config.settings import Settings
from src.github_discovery import DiscoveredRepoCandidate
from src.repository_filter import RepositoryFilter
from src.utils import utc_iso_format, utc_now


@pytest.fixture
def test_settings() -> Settings:
    return Settings(
        github_token=SecretStr("mock-token"),
        openai_api_key=SecretStr("mock-openai-key"),
        supabase_url="https://test.supabase.co",
        supabase_key=SecretStr("mock-supabase-key"),
        resend_api_key=SecretStr("mock-resend-key"),
        email_from="agent@test.com",
        email_to="recipient@test.com",
        reanalyze_after_hours=72,
        max_repositories_per_run=10,
    )


def make_candidate(
    github_id: int = 1,
    name: str = "project-alpha",
    description: str = "A valid AI agent tool",
    topics: list[str] | None = None,
    stars: int = 50,
    is_fork: bool = False,
    is_archived: bool = False,
    pushed_at: str | None = None,
) -> DiscoveredRepoCandidate:
    now_iso = utc_iso_format()
    return DiscoveredRepoCandidate(
        github_id=github_id,
        name=name,
        full_name=f"owner/{name}",
        owner="owner",
        html_url=f"https://github.com/owner/{name}",
        description=description,
        topics=topics or ["ai-agent"],
        stars_count=stars,
        forks_count=5,
        default_branch="main",
        created_at=now_iso,
        updated_at=now_iso,
        pushed_at=pushed_at or now_iso,
        is_fork=is_fork,
        is_archived=is_archived,
        discovery_strategy="test_strategy",
        discovered_category="AI Agents",
    )


def test_is_spam_or_noise_detects_forks_and_archived(test_settings: Settings) -> None:
    filter_engine = RepositoryFilter(test_settings)

    fork_candidate = make_candidate(is_fork=True)
    is_noise, reason = filter_engine.is_spam_or_noise(fork_candidate)
    assert is_noise is True
    assert "fork" in reason.lower()

    archived_candidate = make_candidate(is_archived=True)
    is_noise, reason = filter_engine.is_spam_or_noise(archived_candidate)
    assert is_noise is True
    assert "archived" in reason.lower()


def test_is_spam_or_noise_detects_awesome_lists_and_cheat_sheets(test_settings: Settings) -> None:
    filter_engine = RepositoryFilter(test_settings)

    awesome_repo = make_candidate(name="awesome-deep-learning", description="Curated list of resources")
    is_noise, reason = filter_engine.is_spam_or_noise(awesome_repo)
    assert is_noise is True

    cheat_sheet = make_candidate(name="interview-cheatsheet", description="Coding questions")
    is_noise, reason = filter_engine.is_spam_or_noise(cheat_sheet)
    assert is_noise is True


def test_classify_category_accurate_matching(test_settings: Settings) -> None:
    filter_engine = RepositoryFilter(test_settings)

    mcp_candidate = make_candidate(name="my-mcp-server", topics=["model-context-protocol"])
    assert filter_engine.classify_category(mcp_candidate) == "MCP Servers"

    rag_candidate = make_candidate(name="vectordb-indexer", topics=["rag", "vector-search"])
    assert filter_engine.classify_category(rag_candidate) == "RAG Projects"

    cli_candidate = make_candidate(name="rust-debugger", topics=["cli", "developer-tools"])
    assert filter_engine.classify_category(cli_candidate) == "Developer Tools"


def test_should_reanalyze_skips_recently_analyzed_repo(test_settings: Settings) -> None:
    filter_engine = RepositoryFilter(test_settings)
    cand = make_candidate(github_id=42)

    # Repository analyzed 10 hours ago (< 72h limit)
    ten_hours_ago = (utc_now() - datetime.timedelta(hours=10)).isoformat()
    existing_record = {
        "github_id": 42,
        "last_analyzed_at": ten_hours_ago,
    }

    should_run, reason = filter_engine.should_reanalyze(cand, existing_record)
    assert should_run is False
    assert "recently" in reason


def test_should_reanalyze_triggers_on_expired_window_with_new_push(test_settings: Settings) -> None:
    filter_engine = RepositoryFilter(test_settings)
    now = utc_now()
    four_days_ago = (now - datetime.timedelta(days=4)).isoformat()
    two_hours_ago = (now - datetime.timedelta(hours=2)).isoformat()

    cand = make_candidate(github_id=42, pushed_at=two_hours_ago)
    existing_record = {
        "github_id": 42,
        "last_analyzed_at": four_days_ago,
    }

    should_run, reason = filter_engine.should_reanalyze(cand, existing_record)
    assert should_run is True
    assert "expired" in reason