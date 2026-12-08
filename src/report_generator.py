"""
Report Generator Engine.

Generates responsive, professional HTML, plain-text, and Markdown intelligence reports.
Includes executive summaries, Top 10 ranked repositories, detailed feature and drawback
breakdowns, evidence citations, and execution telemetry.
"""

from __future__ import annotations

import html
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from src.ai_analyzer import RepositoryAnalysisReport
from src.github_discovery import DiscoveredRepoCandidate
from src.scoring_engine import ScoreBreakdown
from src.utils import setup_logger, utc_now

logger = setup_logger("report_generator")


@dataclass
class AnalyzedRepositoryEntry:
    """Consolidated repository record ready for report generation."""

    candidate: DiscoveredRepoCandidate
    ai_report: RepositoryAnalysisReport
    scores: ScoreBreakdown


class RunStatistics(BaseModel):
    """Execution telemetry captured during the discovery and analysis cycle."""

    run_id: str
    started_at: datetime
    completed_at: datetime
    duration_seconds: float
    total_discovered: int
    total_analyzed: int
    new_repositories_count: int
    skipped_count: int
    errors_count: int
    failed_repos: list[str] = []


class ReportGenerator:
    """Generates multi-format intelligence reports from analyzed repositories."""

    def __init__(self, reports_dir: Path | str = "reports") -> None:
        self.reports_dir = Path(reports_dir)
        self.reports_dir.mkdir(parents=True, exist_ok=True)

    def _badge_confidence(self, confidence: str) -> str:
        color = "#10b981" if confidence == "high" else ("#f59e0b" if confidence == "medium" else "#ef4444")
        return (
            f'<span style="background-color: {color}20; color: {color}; '
            f'padding: 3px 8px; border-radius: 12px; font-size: 11px; '
            f'font-weight: 600; text-transform: uppercase; border: 1px solid {color}40;">'
            f'{html.escape(confidence)} confidence</span>'
        )

    def _render_score_pill(self, score: float) -> str:
        color = "#10b981" if score >= 8.0 else ("#3b82f6" if score >= 6.5 else "#f59e0b")
        return (
            f'<span style="background-color: {color}; color: #ffffff; '
            f'padding: 4px 10px; border-radius: 6px; font-weight: 700; font-size: 14px;">'
            f'{score:.1f} / 10</span>'
        )

    def generate_html_report(
        self,
        top_entries: list[AnalyzedRepositoryEntry],
        stats: RunStatistics,
    ) -> str:
        """Construct a responsive, email-compatible HTML report."""
        now_str = stats.completed_at.strftime("%B %d, %Y - %H:%M UTC")

        repo_cards_html = []
        for rank, entry in enumerate(top_entries, start=1):
            c = entry.candidate
            rep = entry.ai_report
            sc = entry.scores

            features_li = "".join(f"<li style='margin-bottom: 4px;'>{html.escape(f)}</li>" for f in rep.main_features.core_features[:4])
            
            drawbacks_li = []
            for d in rep.drawbacks_and_limitations[:4]:
                badge_type = d.evidence_status.replace("_", " ").title()
                badge_color = "#dc2626" if d.evidence_status == "confirmed_drawback" else "#d97706"
                ref_txt = f" (Ref: <code>{html.escape(d.file_reference)}</code>)" if d.file_reference != "N/A" else ""
                drawbacks_li.append(
                    f"<li style='margin-bottom: 5px;'>"
                    f"<span style='color: {badge_color}; font-weight: 600;'>[{badge_type}]</span> "
                    f"{html.escape(d.description)}{ref_txt}"
                    f"</li>"
                )
            drawbacks_html = "".join(drawbacks_li) or "<li>No critical drawbacks identified from sampled files.</li>"

            topics_badges = " ".join(
                f'<span style="background-color: #f1f5f9; color: #475569; font-size: 11px; padding: 2px 6px; border-radius: 4px; margin-right: 4px;">#{html.escape(t)}</span>'
                for t in c.topics[:5]
            )

            card = f"""
            <div style="background-color: #ffffff; border: 1px solid #e2e8f0; border-radius: 8px; margin-bottom: 24px; padding: 20px; box-shadow: 0 1px 3px rgba(0,0,0,0.05);">
                <div style="display: flex; justify-content: space-between; align-items: flex-start; margin-bottom: 12px; border-bottom: 1px solid #f1f5f9; padding-bottom: 12px;">
                    <div>
                        <span style="font-size: 18px; font-weight: 700; color: #0f172a;">#{rank} </span>
                        <a href="{html.escape(c.html_url)}" style="font-size: 18px; font-weight: 700; color: #2563eb; text-decoration: none;" target="_blank">
                            {html.escape(c.full_name)}
                        </a>
                        <div style="margin-top: 4px;">
                            <span style="font-size: 12px; color: #64748b; margin-right: 12px;">★ {c.stars_count:,} stars</span>
                            <span style="font-size: 12px; color: #64748b; margin-right: 12px;">⑂ {c.forks_count:,} forks</span>
                            <span style="font-size: 12px; color: #64748b; margin-right: 12px;">🏷️ {html.escape(c.language or 'All Languages')}</span>
                            <span style="font-size: 12px; color: #64748b; margin-right: 12px;">📂 {html.escape(c.discovered_category)}</span>
                            {self._badge_confidence(sc.confidence_rating)}
                        </div>
                    </div>
                    <div style="text-align: right;">
                        {self._render_score_pill(sc.final_weighted_score)}
                    </div>
                </div>

                <div style="margin-bottom: 12px; color: #334155; font-size: 14px; line-height: 1.5;">
                    <strong>Executive Brief:</strong> {html.escape(rep.executive_summary)}
                </div>

                <div style="margin-bottom: 10px; font-size: 13px; color: #475569;">
                    <strong>Problem Solved:</strong> {html.escape(rep.project_overview.problem_it_solves)}
                </div>

                <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 16px; margin-top: 14px;">
                    <div style="background-color: #f8fafc; padding: 12px; border-radius: 6px; font-size: 13px;">
                        <strong style="color: #0f172a; display: block; margin-bottom: 6px;">✨ Core Features:</strong>
                        <ul style="margin: 0; padding-left: 18px; color: #334155;">
                            {features_li}
                        </ul>
                    </div>
                    <div style="background-color: #fef2f2; padding: 12px; border-radius: 6px; font-size: 13px;">
                        <strong style="color: #991b1b; display: block; margin-bottom: 6px;">⚠️ Drawbacks & Limitations:</strong>
                        <ul style="margin: 0; padding-left: 18px; color: #7f1d1d;">
                            {drawbacks_html}
                        </ul>
                    </div>
                </div>

                <div style="margin-top: 12px; font-size: 12px; color: #64748b; border-top: 1px solid #f1f5f9; padding-top: 8px;">
                    <strong>Architecture:</strong> {html.escape(rep.technical_architecture.architecture_style)} | 
                    <strong>Frameworks:</strong> {html.escape(', '.join(rep.technical_architecture.frameworks) or 'None detected')} |
                    <strong>USP:</strong> {html.escape(rep.competitive_analysis.unique_selling_point)}
                </div>

                <div style="margin-top: 8px;">
                    {topics_badges}
                </div>
            </div>
            """
            repo_cards_html.append(card)

        all_cards = "\n".join(repo_cards_html) if repo_cards_html else (
            "<p style='color: #64748b; text-align: center; padding: 30px;'>No new repositories met inspection thresholds during this 6-hour cycle.</p>"
        )

        failures_banner = ""
        if stats.failed_repos:
            failed_list = ", ".join(stats.failed_repos)
            failures_banner = f"""
            <div style="background-color: #fff1f2; border: 1px solid #fecdd3; border-radius: 6px; padding: 10px 14px; margin-bottom: 20px; font-size: 13px; color: #9f1239;">
                <strong>Notice:</strong> {len(stats.failed_repos)} repositories failed inspection due to rate limits or API timeouts: {html.escape(failed_list)}
            </div>
            """

        html_template = f"""<!DOCTYPE html>
<html>
<head>
    <meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>GitHub Intelligence Report - {now_str}</title>
</head>
<body style="font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif; background-color: #f8fafc; margin: 0; padding: 24px; color: #1e293b;">
    <div style="max-width: 840px; margin: 0 auto;">
        
        <!-- Header Banner -->
        <div style="background: linear-gradient(135deg, #1e293b 0%, #0f172a 100%); color: #ffffff; padding: 24px; border-radius: 8px; margin-bottom: 20px;">
            <div style="display: flex; justify-content: space-between; align-items: center;">
                <div>
                    <h1 style="margin: 0 0 6px 0; font-size: 22px; font-weight: 700; color: #f8fafc;">Autonomous GitHub Intelligence Report</h1>
                    <p style="margin: 0; font-size: 13px; color: #94a3b8;">Cycle Completed: {now_str} (Every 6 Hours)</p>
                </div>
                <div style="background-color: #3b82f6; color: white; padding: 6px 12px; border-radius: 6px; font-size: 12px; font-weight: 600;">
                    Run #{stats.run_id[:8]}
                </div>
            </div>
        </div>

        {failures_banner}

        <!-- Execution Telemetry KPI Strip -->
        <table style="width: 100%; border-collapse: separate; border-spacing: 8px; margin-bottom: 20px;">
            <tr>
                <td style="background-color: #ffffff; border: 1px solid #e2e8f0; border-radius: 6px; padding: 14px; text-align: center;">
                    <div style="font-size: 11px; text-transform: uppercase; color: #64748b; font-weight: 600;">Discovered</div>
                    <div style="font-size: 20px; font-weight: 700; color: #0f172a;">{stats.total_discovered}</div>
                </td>
                <td style="background-color: #ffffff; border: 1px solid #e2e8f0; border-radius: 6px; padding: 14px; text-align: center;">
                    <div style="font-size: 11px; text-transform: uppercase; color: #64748b; font-weight: 600;">Deep Analyzed</div>
                    <div style="font-size: 20px; font-weight: 700; color: #2563eb;">{stats.total_analyzed}</div>
                </td>
                <td style="background-color: #ffffff; border: 1px solid #e2e8f0; border-radius: 6px; padding: 14px; text-align: center;">
                    <div style="font-size: 11px; text-transform: uppercase; color: #64748b; font-weight: 600;">New Additions</div>
                    <div style="font-size: 20px; font-weight: 700; color: #10b981;">{stats.new_repositories_count}</div>
                </td>
                <td style="background-color: #ffffff; border: 1px solid #e2e8f0; border-radius: 6px; padding: 14px; text-align: center;">
                    <div style="font-size: 11px; text-transform: uppercase; color: #64748b; font-weight: 600;">Skipped/Filtered</div>
                    <div style="font-size: 20px; font-weight: 700; color: #64748b;">{stats.skipped_count}</div>
                </td>
                <td style="background-color: #ffffff; border: 1px solid #e2e8f0; border-radius: 6px; padding: 14px; text-align: center;">
                    <div style="font-size: 11px; text-transform: uppercase; color: #64748b; font-weight: 600;">Duration</div>
                    <div style="font-size: 20px; font-weight: 700; color: #0f172a;">{stats.duration_seconds:.1f}s</div>
                </td>
            </tr>
        </table>

        <!-- Section Title -->
        <h2 style="font-size: 16px; font-weight: 700; color: #0f172a; margin: 24px 0 14px 0; border-left: 4px solid #2563eb; padding-left: 10px;">
            Top {len(top_entries)} Selected Projects
        </h2>

        <!-- Repository Cards -->
        {all_cards}

        <!-- Footer -->
        <div style="border-top: 1px solid #e2e8f0; padding-top: 16px; margin-top: 30px; text-align: center; font-size: 12px; color: #94a3b8;">
            GitHub Repository Intelligence Agent • Multi-language Autonomous Engine • Powered by OpenAI & Supabase
        </div>

    </div>
</body>
</html>
"""
        return html_template

    def generate_plain_text_report(
        self,
        top_entries: list[AnalyzedRepositoryEntry],
        stats: RunStatistics,
    ) -> str:
        """Construct a formatted plain-text intelligence report."""
        lines = [
            "=" * 70,
            f"GITHUB INTELLIGENCE REPORT - {stats.completed_at.strftime('%Y-%m-%d %H:%M UTC')}",
            f"Run ID: {stats.run_id} | Duration: {stats.duration_seconds:.1f}s",
            f"Discovered: {stats.total_discovered} | Analyzed: {stats.total_analyzed} | New: {stats.new_repositories_count} | Skipped: {stats.skipped_count}",
            "=" * 70,
            "",
        ]

        if not top_entries:
            lines.append("No repositories met inspection thresholds for this cycle.")
            return "\n".join(lines)

        for rank, entry in enumerate(top_entries, start=1):
            c = entry.candidate
            rep = entry.ai_report
            sc = entry.scores

            lines.extend([
                f"#{rank} {c.full_name.upper()} (Score: {sc.final_weighted_score:.1f}/10 | {sc.confidence_rating.upper()} CONFIDENCE)",
                f"URL: {c.html_url}",
                f"Language: {c.language or 'None'} | Category: {c.discovered_category} | Stars: {c.stars_count} | Forks: {c.forks_count}",
                f"Summary: {rep.executive_summary}",
                f"Problem: {rep.project_overview.problem_it_solves}",
                "Features:",
            ])
            for feat in rep.main_features.core_features[:3]:
                lines.append(f"  * {feat}")

            lines.append("Drawbacks & Limitations:")
            for d in rep.drawbacks_and_limitations[:3]:
                lines.append(f"  * [{d.evidence_status.upper()}] {d.description} (Ref: {d.file_reference})")

            lines.append(f"Architecture: {rep.technical_architecture.architecture_style}")
            lines.append("-" * 70)
            lines.append("")

        return "\n".join(lines)

    def save_reports_locally(
        self,
        html_content: str,
        text_content: str,
        run_id: str,
    ) -> tuple[Path, Path]:
        """Save HTML and text reports locally in the reports directory."""
        timestamp = utc_now().strftime("%Y%m%d_%H%M%S")
        html_path = self.reports_dir / f"intelligence_report_{timestamp}_{run_id[:8]}.html"
        text_path = self.reports_dir / f"intelligence_report_{timestamp}_{run_id[:8]}.txt"

        html_path.write_text(html_content, encoding="utf-8")
        text_path.write_text(text_content, encoding="utf-8")

        # Also write latest symlink/file for artifact convenience
        latest_html = self.reports_dir / "latest_report.html"
        latest_text = self.reports_dir / "latest_report.txt"
        latest_html.write_text(html_content, encoding="utf-8")
        latest_text.write_text(text_content, encoding="utf-8")

        logger.info("Saved local reports: %s and %s", html_path.name, text_path.name)
        return html_path, text_path