"""
Repository Filter & Categorization Engine.

Applies spam detection, quality filters, determines exact technical categories
across multiple ecosystems, and checks historical records to avoid redundant analyses.
"""

from __future__ import annotations

import datetime
from datetime import timezone
from typing import Any

from config.settings import Settings
from config.topics import CATEGORY_SIGNALS, TARGET_CATEGORIES
from src.github_discovery import DiscoveredRepoCandidate
from src.utils import setup_logger, utc_now

logger = setup_logger("repository_filter")

# Noise keywords commonly found in spam, course homework, mirror clones, and awesome-lists
SPAM_AND_NOISE_KEYWORDS: frozenset[str] = frozenset(
    {
        "awesome-",
        "curated list",
        "tutorial-",
        "homework",
        "assignment",
        "cheat-sheet",
        "cheatsheet",
        "cheat",
        "interview-prep",
        "leetcode",
        "free-course",
        "follow-for-follow",
        "crack-",
        "keygen",
        "activator",
        "botnet",
    }
)


class RepositoryFilter:
    """Filters, deduplicates, classifies, and limits candidates for full AI inspection."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def is_spam_or_noise(self, candidate: DiscoveredRepoCandidate) -> tuple[bool, str]:
        """Check for low-value, duplicate, archived, or spam repos."""
        if candidate.is_archived:
            return True, "Repository is archived"

        if candidate.is_fork:
            return True, "Repository is a fork"

        lower_name = candidate.name.lower()
        lower_desc = candidate.description.lower()
        full_text = f"{lower_name} {lower_desc}"

        for keyword in SPAM_AND_NOISE_KEYWORDS:
            if keyword in full_text:
                return True, f"Matched noise pattern: '{keyword}'"

        # Check for empty description on low-star repo
        if not candidate.description.strip() and candidate.stars_count < 10:
            return True, "No description provided and stars count < 10"

        return False, ""

    def classify_category(self, candidate: DiscoveredRepoCandidate) -> str:
        """
        Classify repository category using metadata topics, description, and repository name.
        Defaults to the discovery strategy's assigned category if no specific signals match.
        """
        topics_str = " ".join([t.lower() for t in candidate.topics])
        full_context = f"{candidate.name.lower()} {candidate.description.lower()} {topics_str}"

        # Evaluate priority categories
        for category, signals in CATEGORY_SIGNALS.items():
            for signal in signals:
                if f" {signal} " in f" {full_context} " or signal in candidate.topics:
                    return category

        if candidate.discovered_category in TARGET_CATEGORIES:
            return candidate.discovered_category

        return "Trending Open Source Projects"

    def should_reanalyze(
        self,
        candidate: DiscoveredRepoCandidate,
        existing_record: dict[str, Any] | None,
    ) -> tuple[bool, str]:
        """
        Determine whether an already-known repository should be re-analyzed based on
        elapsed time and push updates.
        """
        if not existing_record:
            return True, "New repository not previously recorded"

        last_analyzed_at_str = existing_record.get("last_analyzed_at")
        if not last_analyzed_at_str:
            return True, "Repository recorded but never analyzed by AI"

        try:
            last_analyzed_dt = datetime.datetime.fromisoformat(last_analyzed_at_str.replace("Z", "+00:00"))
        except ValueError:
            return True, "Invalid last_analyzed_at timestamp in database"

        now = utc_now()
        hours_since_analysis = (now - last_analyzed_dt).total_seconds() / 3600.0

        if hours_since_analysis < self.settings.reanalyze_after_hours:
            return False, f"Analyzed recently ({hours_since_analysis:.1f}h ago < {self.settings.reanalyze_after_hours}h limit)"

        # Check if code was actually pushed since the last analysis
        try:
            pushed_at_dt = datetime.datetime.fromisoformat(candidate.pushed_at.replace("Z", "+00:00"))
            if pushed_at_dt <= last_analyzed_dt:
                return False, "No new commits pushed since last analysis"
        except ValueError:
            pass

        return True, f"Analysis expired ({hours_since_analysis:.1f}h ago) and new commits detected"

    def filter_and_rank_candidates(
        self,
        candidates: list[DiscoveredRepoCandidate],
        known_repos_by_id: dict[int, dict[str, Any]],
    ) -> list[DiscoveredRepoCandidate]:
        """
        Applies filtering rules, classifies categories, eliminates duplicates,
        and caps results to max_repositories_per_run.
        """
        eligible: list[DiscoveredRepoCandidate] = []
        skipped_count = 0

        for candidate in candidates:
            # 1. Noise / Spam check
            is_noise, reason = self.is_spam_or_noise(candidate)
            if is_noise:
                logger.debug("Skipping %s: %s", candidate.full_name, reason)
                skipped_count += 1
                continue

            # 2. Check incremental re-analysis logic
            existing = known_repos_by_id.get(candidate.github_id)
            need_analysis, reanalyze_reason = self.should_reanalyze(candidate, existing)
            if not need_analysis:
                logger.debug("Skipping %s: %s", candidate.full_name, reanalyze_reason)
                skipped_count += 1
                continue

            # 3. Refine technical category
            candidate.discovered_category = self.classify_category(candidate)
            eligible.append(candidate)

        # Sort eligible candidates by star count and recency (balanced priority)
        eligible.sort(
            key=lambda c: (
                c.stars_count,
                c.forks_count,
                c.pushed_at,
            ),
            reverse=True,
        )

        final_selection = eligible[: self.settings.max_repositories_per_run]
        logger.info(
            "Filter stage: Started with %d candidates -> Skipped %d -> Selected top %d for full inspection",
            len(candidates),
            skipped_count,
            len(final_selection),
        )
        return final_selection