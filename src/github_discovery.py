"""
GitHub Repository Discovery Engine.

Executes multi-strategy GitHub REST API searches across all programming languages,
handles rate-limits with backoff, manages pagination, and collects repository metadata
without claiming official trending status.
"""

from __future__ import annotations

import datetime
from datetime import timezone
import time
from typing import Any

import httpx
from pydantic import BaseModel, Field

from config.settings import Settings
from config.topics import SEARCH_STRATEGIES, SearchStrategy
from src.utils import execute_with_retry, setup_logger, utc_now

logger = setup_logger("github_discovery")


class DiscoveredRepoCandidate(BaseModel):
    """Raw repository candidate discovered via GitHub REST API."""

    github_id: int
    name: str
    full_name: str
    owner: str
    html_url: str
    description: str = ""
    language: str | None = None
    topics: list[str] = Field(default_factory=list)
    stars_count: int = 0
    forks_count: int = 0
    open_issues_count: int = 0
    watchers_count: int = 0
    default_branch: str = "main"
    created_at: str
    updated_at: str
    pushed_at: str
    license_spdx: str | None = None
    is_fork: bool = False
    is_archived: bool = False
    discovery_strategy: str
    discovered_category: str
    discovery_timestamp: str = Field(default_factory=lambda: utc_now().isoformat())


class GitHubDiscoveryEngine:
    """Client for discovering emerging repositories using GitHub REST API."""

    BASE_URL = "https://api.github.com"

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.headers = {
            "Accept": "application/vnd.github.v3+json",
            "Authorization": f"Bearer {self.settings.github_token.get_secret_value()}",
            "User-Agent": "GitHub-Intelligence-Agent/1.0",
        }
        self.client = httpx.Client(
            base_url=self.BASE_URL,
            headers=self.headers,
            timeout=self.settings.request_timeout_seconds,
        )

    def close(self) -> None:
        """Close the underlying HTTP client."""
        self.client.close()

    def __enter__(self) -> "GitHubDiscoveryEngine":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def _handle_rate_limit(self, response: httpx.Response) -> None:
        """Check rate-limit headers and sleep if depleted."""
        remaining = response.headers.get("x-ratelimit-remaining")
        reset_time = response.headers.get("x-ratelimit-reset")

        if remaining is not None and int(remaining) <= 1:
            if reset_time:
                now_epoch = int(time.time())
                sleep_duration = max(1, int(reset_time) - now_epoch + 2)
                logger.warning(
                    "GitHub API rate limit nearly exhausted (remaining: %s). Sleeping for %d seconds...",
                    remaining,
                    sleep_duration,
                )
                time.sleep(min(sleep_duration, 120))
            else:
                time.sleep(10)

    def _execute_search_request(self, query: str, sort: str, order: str, per_page: int) -> dict[str, Any]:
        """Perform a single search API request with exponential backoff and rate-limit guard."""
        params = {
            "q": query,
            "sort": sort,
            "order": order,
            "per_page": min(per_page, 100),
            "page": 1,
        }

        def _make_req() -> dict[str, Any]:
            resp = self.client.get("/search/repositories", params=params)
            self._handle_rate_limit(resp)

            if resp.status_code == 403 and "rate limit exceeded" in resp.text.lower():
                reset_header = resp.headers.get("x-ratelimit-reset")
                wait_sec = 60
                if reset_header:
                    wait_sec = max(5, int(reset_header) - int(time.time()) + 2)
                logger.warning("Hit 403 Rate Limit on Search. Pausing %d seconds...", wait_sec)
                time.sleep(min(wait_sec, 60))
                resp = self.client.get("/search/repositories", params=params)

            resp.raise_for_status()
            return resp.json()

        return execute_with_retry(
            _make_req,
            max_retries=self.settings.max_retries,
            base_delay=self.settings.retry_base_delay_seconds,
            logger=logger,
            action_name=f"GitHub Search ({query[:30]}...)",
        )

    def build_query(self, strategy: SearchStrategy) -> str:
        """Format dynamic date and star thresholds into the strategy's query template."""
        now = utc_now()
        created_since_dt = now - datetime.timedelta(days=self.settings.discovery_new_repo_days)
        pushed_since_dt = now - datetime.timedelta(hours=self.settings.discovery_lookback_hours)

        created_since = created_since_dt.strftime("%Y-%m-%d")
        pushed_since = pushed_since_dt.strftime("%Y-%m-%d")

        query = strategy.query_template.format(
            created_since=created_since,
            pushed_since=pushed_since,
            min_stars_new=self.settings.min_stars_newly_created,
            min_stars_updated=self.settings.min_stars_recently_updated,
            emerging_min=self.settings.emerging_min_stars,
            emerging_max=self.settings.emerging_max_stars,
        )
        return query

    def discover_candidates(self) -> list[DiscoveredRepoCandidate]:
        """
        Run all configured search strategies, deduplicate by repository ID,
        and collect candidate records.
        """
        discovered: dict[int, DiscoveredRepoCandidate] = {}
        logger.info("Initiating GitHub discovery across %d search strategies...", len(SEARCH_STRATEGIES))

        for strategy in SEARCH_STRATEGIES:
            query = self.build_query(strategy)
            logger.info("Executing strategy '%s' [sort=%s]: %s", strategy.name, strategy.sort, query)

            try:
                result = self._execute_search_request(
                    query=query,
                    sort=strategy.sort,
                    order=strategy.order,
                    per_page=self.settings.discovery_max_per_query,
                )
            except Exception as exc:
                logger.error("Strategy '%s' failed: %s. Continuing with next...", strategy.name, exc)
                continue

            items = result.get("items") or []
            total_count = result.get("total_count", 0)
            logger.info("Strategy '%s' returned %d items (total matches: %d)", strategy.name, len(items), total_count)

            for item in items:
                repo_id = item["id"]
                if repo_id in discovered:
                    continue

                license_info = item.get("license") or {}
                spdx_id = license_info.get("spdx_id") if isinstance(license_info, dict) else None

                candidate = DiscoveredRepoCandidate(
                    github_id=repo_id,
                    name=item.get("name", ""),
                    full_name=item.get("full_name", ""),
                    owner=item.get("owner", {}).get("login", "") if item.get("owner") else "",
                    html_url=item.get("html_url", ""),
                    description=item.get("description") or "",
                    language=item.get("language"),
                    topics=item.get("topics") or [],
                    stars_count=item.get("stargazers_count", 0),
                    forks_count=item.get("forks_count", 0),
                    open_issues_count=item.get("open_issues_count", 0),
                    watchers_count=item.get("watchers_count", 0),
                    default_branch=item.get("default_branch", "main"),
                    created_at=item.get("created_at", utc_now().isoformat()),
                    updated_at=item.get("updated_at", utc_now().isoformat()),
                    pushed_at=item.get("pushed_at", utc_now().isoformat()),
                    license_spdx=spdx_id if spdx_id != "NOASSERTION" else None,
                    is_fork=bool(item.get("fork", False)),
                    is_archived=bool(item.get("archived", False)),
                    discovery_strategy=strategy.name,
                    discovered_category=strategy.default_category,
                )
                discovered[repo_id] = candidate

        candidates_list = list(discovered.values())
        logger.info("Discovery complete. Total unique candidates discovered: %d", len(candidates_list))
        return candidates_list