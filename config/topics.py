"""
Discovery strategies, repository categories, ecosystem definitions, and safe-inspection rules.

All search queries intentionally omit programming language filters so repositories across
every language ecosystem (Python, TypeScript, Go, Rust, Java, C++, Swift, etc.) are discovered.
"""

from __future__ import annotations

from dataclasses import dataclass


TARGET_CATEGORIES: tuple[str, ...] = (
    "AI Agents",
    "LLM Projects",
    "AI Automation",
    "Machine Learning",
    "Developer Tools",
    "RAG Projects",
    "MCP Servers",
    "Trending Open Source Projects",
    "Other Emerging Technical Projects",
)


@dataclass(frozen=True)
class SearchStrategy:
    """Definition of a single GitHub Search API discovery strategy."""

    name: str
    strategy_type: str  # newly_created | recently_updated | topic | emerging | active_candidates
    query_template: str
    sort: str
    order: str = "desc"
    default_category: str = "Other Emerging Technical Projects"
    description: str = ""


# Note: Placeholders {created_since}, {pushed_since}, {min_stars_new},
# {min_stars_updated}, {emerging_min}, {emerging_max} are formatted dynamically.
# GitHub Search API results reflect search/sort criteria (stars/updated), NOT an official
# GitHub Trending ranking.
SEARCH_STRATEGIES: tuple[SearchStrategy, ...] = (
    SearchStrategy(
        name="new_ai_agents_and_mcp",
        strategy_type="newly_created",
        query_template=(
            '(topic:ai-agent OR topic:ai-agents OR topic:mcp OR topic:mcp-server OR '
            '"model context protocol" OR "autonomous agent") '
            "created:>={created_since} stars:>={min_stars_new} archived:false fork:false"
        ),
        sort="stars",
        default_category="AI Agents",
        description="Recently created AI Agent and MCP Server repositories across all languages.",
    ),
    SearchStrategy(
        name="new_llm_and_rag",
        strategy_type="newly_created",
        query_template=(
            "(topic:llm OR topic:rag OR topic:retrieval-augmented-generation OR "
            '"vector search" OR "llm") '
            "created:>={created_since} stars:>={min_stars_new} archived:false fork:false"
        ),
        sort="stars",
        default_category="LLM Projects",
        description="Recently created LLM and RAG projects across all languages.",
    ),
    SearchStrategy(
        name="new_dev_tools_and_automation",
        strategy_type="newly_created",
        query_template=(
            "(topic:developer-tools OR topic:devtools OR topic:cli OR topic:automation OR "
            "topic:ai-automation OR topic:workflow) "
            "created:>={created_since} stars:>={min_stars_new} archived:false fork:false"
        ),
        sort="stars",
        default_category="Developer Tools",
        description="Recently created developer tools and automation repositories.",
    ),
    SearchStrategy(
        name="new_machine_learning",
        strategy_type="newly_created",
        query_template=(
            "(topic:machine-learning OR topic:deep-learning OR topic:mlops OR "
            "topic:inference) "
            "created:>={created_since} stars:>={min_stars_new} archived:false fork:false"
        ),
        sort="stars",
        default_category="Machine Learning",
        description="Recently created machine learning frameworks, models, and MLOps tools.",
    ),
    SearchStrategy(
        name="recently_updated_high_activity_ai",
        strategy_type="recently_updated",
        query_template=(
            "(topic:ai-agents OR topic:llm OR topic:rag OR topic:mcp-server OR "
            "topic:ai-automation) "
            "pushed:>={pushed_since} stars:>={min_stars_updated} archived:false fork:false"
        ),
        sort="updated",
        default_category="LLM Projects",
        description="Recently updated AI/LLM/MCP repositories showing active engineering.",
    ),
    SearchStrategy(
        name="active_general_open_source_candidates",
        strategy_type="active_candidates",
        query_template=(
            "created:>={created_since} pushed:>={pushed_since} "
            "stars:>={min_stars_updated} archived:false fork:false"
        ),
        sort="stars",
        default_category="Trending Open Source Projects",
        description=(
            "High-star recently created and actively pushed repositories across all topics "
            "and languages (search-based candidates, not an official trending ranking)."
        ),
    ),
    SearchStrategy(
        name="emerging_technical_gems",
        strategy_type="emerging",
        query_template=(
            "(topic:developer-tools OR topic:compiler OR topic:database OR topic:rust OR "
            "topic:wasm OR topic:distributed-systems OR topic:security OR topic:mcp) "
            "created:>={created_since} pushed:>={pushed_since} "
            "stars:{emerging_min}..{emerging_max} archived:false fork:false"
        ),
        sort="updated",
        default_category="Other Emerging Technical Projects",
        description="Emerging technical repositories with modest star counts and recent commits.",
    ),
)


# Keyword & topic signals used for deterministic initial classification
CATEGORY_SIGNALS: dict[str, tuple[str, ...]] = {
    "MCP Servers": (
        "mcp",
        "mcp-server",
        "model-context-protocol",
        "model context protocol",
        "fastmcp",
    ),
    "AI Agents": (
        "ai-agent",
        "ai-agents",
        "autonomous-agent",
        "multi-agent",
        "agentic",
        "crewai",
        "langgraph",
        "autogen",
        "tool-use",
    ),
    "RAG Projects": (
        "rag",
        "retrieval-augmented-generation",
        "vector-database",
        "vectordb",
        "hybrid-search",
        "graphrag",
        "knowledge-graph",
        "chunking",
    ),
    "AI Automation": (
        "ai-automation",
        "workflow-automation",
        "browser-automation",
        "rpa",
        "n8n",
        "zapier",
        "agent-workflow",
    ),
    "LLM Projects": (
        "llm",
        "large-language-model",
        "fine-tuning",
        "quantization",
        "vllm",
        "ollama",
        "inference-engine",
        "prompt-engineering",
        "structured-output",
    ),
    "Machine Learning": (
        "machine-learning",
        "deep-learning",
        "pytorch",
        "tensorflow",
        "jax",
        "mlops",
        "neural-network",
        "reinforcement-learning",
        "computer-vision",
        "transformer",
    ),
    "Developer Tools": (
        "developer-tools",
        "devtools",
        "cli",
        "sdk",
        "linter",
        "debugger",
        "lsp",
        "code-generation",
        "terminal",
        "tui",
        "profiler",
        "build-tool",
    ),
}


# Priority dependency manifests, build configs, CI/CD, and docs across all ecosystems
HIGH_PRIORITY_FILENAMES: frozenset[str] = frozenset(
    {
        # Documentation & Licensing
        "readme.md",
        "readme.rst",
        "readme.txt",
        "architecture.md",
        "contributing.md",
        "security.md",
        "changelog.md",
        "license",
        "license.md",
        "license.txt",
        # Python
        "pyproject.toml",
        "requirements.txt",
        "setup.py",
        "setup.cfg",
        "pipfile",
        # JS / TS
        "package.json",
        "tsconfig.json",
        "deno.json",
        "bun.lockb",
        # Rust / Go / Zig
        "cargo.toml",
        "go.mod",
        "build.zig",
        # Java / Kotlin / Scala
        "pom.xml",
        "build.gradle",
        "build.gradle.kts",
        "settings.gradle",
        # C / C++
        "cmakelists.txt",
        "makefile",
        "meson.build",
        # Ruby / PHP / C# / Swift
        "gemfile",
        "composer.json",
        "package.swift",
        # Containers & CI/CD
        "dockerfile",
        "docker-compose.yml",
        "docker-compose.yaml",
        ".pre-commit-config.yaml",
    }
)

IMPORTANT_PATH_PREFIXES: tuple[str, ...] = (
    ".github/workflows/",
    "src/",
    "lib/",
    "app/",
    "cmd/",
    "pkg/",
    "internal/",
    "core/",
    "agent/",
    "agents/",
    "server/",
    "tests/",
    "test/",
    "spec/",
    "docs/",
)

SOURCE_CODE_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".py",
        ".ts",
        ".tsx",
        ".js",
        ".jsx",
        ".mjs",
        ".go",
        ".rs",
        ".java",
        ".kt",
        ".kts",
        ".c",
        ".cc",
        ".cpp",
        ".h",
        ".hpp",
        ".cs",
        ".rb",
        ".php",
        ".swift",
        ".scala",
        ".zig",
        ".ex",
        ".exs",
        ".lua",
        ".sh",
        ".sql",
        ".proto",
        ".graphql",
        ".yaml",
        ".yml",
        ".toml",
        ".md",
    }
)

# Directories excluded from inspection (vendored dependencies, artifacts, caches)
IGNORED_DIRECTORIES: frozenset[str] = frozenset(
    {
        ".git",
        ".hg",
        ".svn",
        "node_modules",
        "vendor",
        "venv",
        ".venv",
        "env",
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        "dist",
        "build",
        "target",
        "out",
        "bin",
        "obj",
        ".next",
        ".nuxt",
        "coverage",
        "htmlcov",
        "third_party",
        "external",
        "assets",
        "static",
        "public",
        "fonts",
        "images",
        "img",
        "media",
        "locales",
        "i18n",
    }
)

# Files and extensions excluded for security, noise, and binary protection
IGNORED_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".png",
        ".jpg",
        ".jpeg",
        ".gif",
        ".webp",
        ".ico",
        ".svg",
        ".bmp",
        ".pdf",
        ".zip",
        ".tar",
        ".gz",
        ".bz2",
        ".xz",
        ".7z",
        ".rar",
        ".exe",
        ".dll",
        ".so",
        ".dylib",
        ".a",
        ".o",
        ".obj",
        ".class",
        ".jar",
        ".war",
        ".pyc",
        ".pyo",
        ".wasm",
        ".bin",
        ".dat",
        ".db",
        ".sqlite",
        ".sqlite3",
        ".parquet",
        ".safetensors",
        ".pt",
        ".pth",
        ".onnx",
        ".gguf",
        ".mp3",
        ".mp4",
        ".wav",
        ".mov",
        ".avi",
        ".ttf",
        ".otf",
        ".woff",
        ".woff2",
        ".eot",
        ".min.js",
        ".min.css",
        ".map",
        ".pem",
        ".key",
        ".p12",
        ".pfx",
        ".crt",
        ".cer",
        ".der",
        ".jks",
    }
)

IGNORED_EXACT_FILENAMES: frozenset[str] = frozenset(
    {
        "package-lock.json",
        "yarn.lock",
        "pnpm-lock.yaml",
        "poetry.lock",
        "pipfile.lock",
        "cargo.lock",
        "composer.lock",
        "gemfile.lock",
        "go.sum",
        "flake.lock",
        ".env",
        ".env.local",
        ".env.production",
        ".env.development",
        ".env.test",
        "secrets.json",
        "credentials.json",
        "service-account.json",
        "id_rsa",
        "id_ed25519",
        ".npmrc",
        ".pypirc",
        ".netrc",
    }
)