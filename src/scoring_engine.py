"""
Scoring Engine.

Computes multi-dimensional, weighted technical scores for repositories.
Supports dynamic weight adjustments, transparently penalizes or preserves missing
evidence without automatically defaulting to zero, and calculates confidence ratings.
"""

from __future__ import annotations

import math
from typing import Any, Literal

from pydantic import BaseModel, Field

from config.settings import Settings
from src.ai_analyzer import RepositoryAnalysisReport
from src.repository_analyzer import RepositoryContext
from src.utils import setup_logger

logger = setup_logger("scoring_engine")


class ScoreBreakdown(BaseModel):
    """Detailed dimension-level scoring breakdown with audit transparency."""

    technical_quality: float = Field(..., ge=0.0, le=10.0)
    innovation: float = Field(..., ge=0.0, le=10.0)
    documentation: float = Field(..., ge=0.0, le=10.0)
    maintainability: float = Field(..., ge=0.0, le=10.0)
    testing: float = Field(..., ge=0.0, le=10.0)
    community_activity: float = Field(..., ge=0.0, le=10.0)
    final_weighted_score: float = Field(..., ge=0.0, le=10.0)
    confidence_rating: Literal["high", "medium", "low"]
    applied_weights: dict[str, float]
    score_adjustments: list[str] = Field(default_factory=list)


class ScoringEngine:
    """Calculates weighted holistic scores combining AI observations and repository heuristics."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.weights = settings.scoring_weights

    def calculate_community_activity_score(self, context: RepositoryContext) -> float:
        """
        Derive an objective community/activity score based on stars, forks,
        and recent commit cadence on a 0-10 scale.
        """
        c = context.candidate
        # Logarithmic scaling for stars to accommodate both low-star gems and high-star repos
        stars = max(0, c.stars_count)
        forks = max(0, c.forks_count)

        # Star component (0 to 6 points)
        if stars <= 5:
            star_points = 1.0 + (stars / 5.0) * 1.5
        elif stars <= 100:
            star_points = 2.5 + (math.log10(stars) / 2.0) * 2.0
        else:
            star_points = min(6.0, 4.5 + (math.log10(stars) - 2.0) * 1.5)

        # Fork component (0 to 2 points)
        fork_points = min(2.0, (forks / 20.0) * 2.0)

        # Open issues / interaction component (0 to 2 points)
        issue_points = 1.0 if c.open_issues_count > 0 else 0.5
        if context.has_ci_cd:
            issue_points += 1.0

        raw_score = star_points + fork_points + issue_points
        return round(min(10.0, max(0.0, raw_score)), 2)

    def calculate_testing_score(self, context: RepositoryContext, ai_report: RepositoryAnalysisReport) -> float:
        """Calculate testing score combining file presence and AI findings."""
        score = 5.0  # Base neutral assumption
        adjustments = []

        if context.has_tests:
            score += 3.0
        else:
            # Check if AI identified lack of tests as a confirmed drawback
            has_confirmed_no_tests = any(
                item.category == "testing" and item.evidence_status == "confirmed_drawback"
                for item in ai_report.drawbacks_and_limitations
            )
            if has_confirmed_no_tests:
                score -= 3.5
            else:
                score -= 1.5  # Potential concern or unverified

        if context.has_ci_cd:
            score += 2.0

        return round(min(10.0, max(0.5, score)), 2)

    def determine_confidence(
        self,
        context: RepositoryContext,
        ai_confidence: str,
    ) -> Literal["high", "medium", "low"]:
        """Determine overall confidence level based on file coverage and AI assessment."""
        if len(context.analysis_limitations) >= 2 or context.total_files_in_tree == 0:
            return "low"

        if len(context.inspected_files) >= 5 and bool(context.readme_content):
            if ai_confidence.lower() == "high":
                return "high"
            return "medium"

        if ai_confidence.lower() == "low":
            return "low"

        return "medium"

    def compute_scores(
        self,
        context: RepositoryContext,
        ai_report: RepositoryAnalysisReport,
    ) -> ScoreBreakdown:
        """
        Synthesize AI evaluation and quantitative heuristics into a calibrated score breakdown.
        """
        adjustments: list[str] = []

        # 1. Base AI scores
        tech_quality = float(ai_report.scores.technical_quality)
        innovation = float(ai_report.scores.innovation)
        docs = float(ai_report.scores.documentation)
        maintainability = float(ai_report.scores.maintainability)

        # 2. Heuristic scores
        community = self.calculate_community_activity_score(context)
        testing = self.calculate_testing_score(context, ai_report)

        # 3. Transparent missing evidence adjustments
        if not context.readme_content or context.readme_content.strip() == "README not provided.":
            docs = max(1.0, docs - 3.0)
            adjustments.append("Documentation penalized: No README file discovered")

        if not context.has_ci_cd:
            maintainability = max(1.0, maintainability - 1.0)
            adjustments.append("Maintainability adjusted: No CI/CD workflows detected in .github/workflows/")

        # 4. Weighted computation
        w = self.weights
        final_score = (
            (tech_quality * w["technical_quality"])
            + (innovation * w["innovation"])
            + (docs * w["documentation"])
            + (maintainability * w["maintainability"])
            + (testing * w["testing"])
            + (community * w["community_activity"])
        )

        final_clamped = round(min(10.0, max(0.5, final_score)), 2)
        confidence = self.determine_confidence(context, ai_report.scores.confidence)

        breakdown = ScoreBreakdown(
            technical_quality=round(tech_quality, 2),
            innovation=round(innovation, 2),
            documentation=round(docs, 2),
            maintainability=round(maintainability, 2),
            testing=round(testing, 2),
            community_activity=round(community, 2),
            final_weighted_score=final_clamped,
            confidence_rating=confidence,
            applied_weights=self.weights,
            score_adjustments=adjustments,
        )

        logger.debug(
            "Computed score for %s: Overall=%.2f, Confidence=%s",
            context.candidate.full_name,
            final_clamped,
            confidence,
        )
        return breakdown