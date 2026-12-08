"""
Repository Analysis Engine.

Safely fetches repository file trees, README content, manifests, and representative
source code files across all languages via GitHub REST API without downloading
archives or executing untrusted code.
"""

from __future__ import annotations

import base64
from typing import Any

import httpx
from pydantic import BaseModel, Field

from config.settings import Settings
from config.topics import (
    HIGH_PRIORITY_FILENAMES,
    IGNORED_DIRECTORIES,
    IGNORED_EXACT_FILENAMES,
    IGNORED_EXTENSIONS,
    IMPORTANT_PATH_PREFIXES,
    SOURCE_CODE_EXTENSIONS,
)
from src.github_discovery import DiscoveredRepoCandidate
from src.utils import execute_with_retry, setup_logger, truncate_text

logger = setup_logger("repository_analyzer")


class InspectedFile(BaseModel):
    """A single representative file inspected from the repository."""

    path: str
    size_bytes: int
    content: str
    is_truncated: bool = False
    priority_category: str = "source_code"  # readme | manifest | config | ci_cd | test | source_code


class RepositoryContext(BaseModel):
    """Aggregated structural and textual context prepared for AI analysis."""

    candidate: DiscoveredRepoCandidate
    readme_content: str = ""
    directory_tree_sample: list[str] = Field(default_factory=list)
    inspected_files: list[InspectedFile] = Field(default_factory=list)
    total_files_in_tree: int = 0
    detected_ecosystems: list[str] = Field(default_factory=list)
    has_tests: bool = False
    has_ci_cd: bool = False
    has_docker: bool = False
    analysis_limitations: list[str] = Field(default_factory=list)


class RepositoryAnalyzer:
    """Safely extracts repository structure and representative files via GitHub REST API."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.headers = {
            "Accept": "application/vnd.github.v3+json",
            "Authorization": f"Bearer {self.settings.github_token.get_secret_value()}",
            "User-Agent": "GitHub-Intelligence-Agent/1.0",
        }
        self.client = httpx.Client(
            base_url="https://api.github.com",
            headers=self.headers,
            timeout=self.settings.request_timeout_seconds,
        )

    def close(self) -> None:
        """Close the underlying HTTP client."""
        self.client.close()

    def __enter__(self) -> "RepositoryAnalyzer":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def fetch_readme(self, owner: str, repo: str) -> str:
        """Fetch README.md contents via GitHub REST contents endpoint."""
        url = f"/repos/{owner}/{repo}/readme"

        def _req() -> httpx.Response:
            resp = self.client.get(url)
            if resp.status_code == 404:
                return resp
            resp.raise_for_status()
            return resp

        try:
            resp = execute_with_retry(
                _req,
                max_retries=self.settings.max_retries,
                base_delay=self.settings.retry_base_delay_seconds,
                logger=logger,
                action_name=f"Fetch README for {owner}/{repo}",
            )
            if resp.status_code == 404:
                return "README not provided."

            data = resp.json()
            raw_b64 = data.get("content", "")
            if not raw_b64:
                return ""
            decoded = base64.b64decode(raw_b64).decode("utf-8", errors="replace")
            return truncate_text(decoded, self.settings.max_readme_chars)
        except Exception as exc:
            logger.warning("Could not retrieve README for %s/%s: %s", owner, repo, exc)
            return "README retrieval encountered an error or was unavailable."

    def fetch_git_tree(self, owner: str, repo: str, default_branch: str) -> tuple[list[dict[str, Any]], bool]:
        """
        Fetch recursive repository git tree up to limit.
        Returns a tuple: (list of tree items, is_truncated).
        """
        url = f"/repos/{owner}/{repo}/git/trees/{default_branch}?recursive=1"

        def _req() -> httpx.Response:
            resp = self.client.get(url)
            resp.raise_for_status()
            return resp

        try:
            resp = execute_with_retry(
                _req,
                max_retries=self.settings.max_retries,
                base_delay=self.settings.retry_base_delay_seconds,
                logger=logger,
                action_name=f"Fetch Git Tree for {owner}/{repo}",
            )
            data = resp.json()
            tree = data.get("tree", [])
            truncated = bool(data.get("truncated", False))
            return tree, truncated
        except Exception as exc:
            logger.warning("Failed to fetch recursive tree for %s/%s: %s", owner, repo, exc)
            return [], False

    def is_file_eligible(self, path: str, size: int) -> bool:
        """Filter out binaries, sensitive files, ignored directories, and oversized files."""
        lower_path = path.lower()
        parts = lower_path.split("/")

        # Directory check (explicitly permit .github/workflows)
        for part in parts[:-1]:
            if part in IGNORED_DIRECTORIES:
                return False
            if part.startswith(".") and part != ".github":
                return False

        filename = parts[-1]

        # Explicit filename exclusions
        if filename in IGNORED_EXACT_FILENAMES:
            return False

        for ext in IGNORED_EXTENSIONS:
            if filename.endswith(ext):
                return False

        # Exclude file size beyond limit
        if size > self.settings.max_file_size_bytes:
            return False

        # Include if manifest or priority config
        if filename in HIGH_PRIORITY_FILENAMES:
            return True

        # Include if workflow file
        if lower_path.startswith(".github/workflows/"):
            return True

        # Include if recognized source code extension
        for ext in SOURCE_CODE_EXTENSIONS:
            if filename.endswith(ext):
                return True

        return False

    def select_representative_files(self, tree: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """
        Select an intelligent cross-section of manifests, entrypoints, and core source files
        capped at max_files_per_repo.
        """
        manifests: list[dict[str, Any]] = []
        ci_cd_files: list[dict[str, Any]] = []
        test_files: list[dict[str, Any]] = []
        source_files: list[dict[str, Any]] = []

        for item in tree:
            if item.get("type") != "blob":
                continue

            path = item.get("path", "")
            size = item.get("size", 0)

            if not self.is_file_eligible(path, size):
                continue

            lower_path = path.lower()
            filename = lower_path.split("/")[-1]

            if filename in HIGH_PRIORITY_FILENAMES:
                manifests.append(item)
            elif lower_path.startswith(".github/workflows/"):
                ci_cd_files.append(item)
            elif "test" in lower_path or "spec" in lower_path:
                test_files.append(item)
            elif any(lower_path.startswith(prefix) for prefix in IMPORTANT_PATH_PREFIXES):
                source_files.append(item)
            elif any(lower_path.endswith(ext) for ext in SOURCE_CODE_EXTENSIONS):
                source_files.append(item)

        # Allocate slots prioritizing architecture understanding
        selected: list[dict[str, Any]] = []
        selected.extend(manifests[:6])
        selected.extend(ci_cd_files[:2])
        selected.extend(test_files[:4])

        remaining_slots = max(0, self.settings.max_files_per_repo - len(selected))
        selected.extend(source_files[:remaining_slots])

        return selected[: self.settings.max_files_per_repo]

    def fetch_file_content(self, owner: str, repo: str, file_path: str) -> str:
        """Fetch raw blob content safely using the GitHub REST API."""
        url = f"/repos/{owner}/{repo}/contents/{file_path}"

        def _req() -> httpx.Response:
            resp = self.client.get(url)
            resp.raise_for_status()
            return resp

        try:
            resp = execute_with_retry(
                _req,
                max_retries=self.settings.max_retries,
                base_delay=self.settings.retry_base_delay_seconds,
                logger=logger,
                action_name=f"Fetch file {file_path}",
            )
            data = resp.json()
            raw_b64 = data.get("content", "")
            if not raw_b64:
                return ""
            decoded = base64.b64decode(raw_b64).decode("utf-8", errors="replace")
            return decoded
        except Exception as exc:
            logger.debug("Failed reading file content for %s: %s", file_path, exc)
            return ""

    def inspect_repository(self, candidate: DiscoveredRepoCandidate) -> RepositoryContext:
        """Run full safe inspection on a discovered candidate."""
        logger.info("Inspecting repository structure: %s", candidate.full_name)

        limitations: list[str] = []
        readme = self.fetch_readme(candidate.owner, candidate.name)

        tree, is_truncated = self.fetch_git_tree(candidate.owner, candidate.name, candidate.default_branch)
        if is_truncated:
            limitations.append("Repository git tree exceeded GitHub 100,000 item limit and was truncated by API.")

        tree_paths = [item["path"] for item in tree if item.get("path")]
        selected_file_meta = self.select_representative_files(tree)

        if len(tree_paths) > len(selected_file_meta):
            limitations.append(
                f"Repository contains {len(tree_paths)} files; representative sample of "
                f"{len(selected_file_meta)} files analyzed to stay within token limits."
            )

        inspected_files: list[InspectedFile] = []
        detected_ecosystems: set[str] = set()
        has_tests = False
        has_ci_cd = False
        has_docker = False

        for meta in selected_file_meta:
            path = meta["path"]
            size = meta.get("size", 0)
            content = self.fetch_file_content(candidate.owner, candidate.name, path)
            if not content.strip():
                continue

            truncated_content = truncate_text(content, 3500)
            is_trunc = len(truncated_content) < len(content)

            # Categorize priority for prompt structure
            lower_path = path.lower()
            fname = lower_path.split("/")[-1]
            cat = "source_code"
            if fname in HIGH_PRIORITY_FILENAMES:
                cat = "manifest"
            elif lower_path.startswith(".github/workflows/"):
                cat = "ci_cd"
                has_ci_cd = True
            elif "test" in lower_path or "spec" in lower_path:
                cat = "test"
                has_tests = True

            if "dockerfile" in lower_path or "docker-compose" in lower_path:
                has_docker = True

            # Ecosystem hints
            if "pyproject.toml" in fname or "setup.py" in fname or "requirements.txt" in fname:
                detected_ecosystems.add("Python")
            elif "package.json" in fname:
                detected_ecosystems.add("Node/TypeScript")
            elif "cargo.toml" in fname:
                detected_ecosystems.add("Rust")
            elif "go.mod" in fname:
                detected_ecosystems.add("Go")
            elif "cmakelists.txt" in fname or fname.endswith((".c", ".cpp")):
                detected_ecosystems.add("C/C++")
            elif "pom.xml" in fname or "build.gradle" in fname:
                detected_ecosystems.add("Java/Kotlin")

            inspected_files.append(
                InspectedFile(
                    path=path,
                    size_bytes=size,
                    content=truncated_content,
                    is_truncated=is_trunc,
                    priority_category=cat,
                )
            )

        # Detect tests/ci-cd from full tree even if not sampled
        for p in tree_paths:
            lp = p.lower()
            if ".github/workflows/" in lp:
                has_ci_cd = True
            if "/test" in lp or "/tests" in lp or "test_" in lp or "_test" in lp:
                has_tests = True
            if "dockerfile" in lp:
                has_docker = True

        context = RepositoryContext(
            candidate=candidate,
            readme_content=readme,
            directory_tree_sample=tree_paths[:150],
            inspected_files=inspected_files,
            total_files_in_tree=len(tree_paths),
            detected_ecosystems=sorted(detected_ecosystems),
            has_tests=has_tests,
            has_ci_cd=has_ci_cd,
            has_docker=has_docker,
            analysis_limitations=limitations,
        )
        return context