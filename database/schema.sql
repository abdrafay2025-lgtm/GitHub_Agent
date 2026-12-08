-- ============================================================================
-- Supabase PostgreSQL Schema for GitHub Repository Intelligence Agent
-- ============================================================================

-- Ensure required extension for UUID generation is available
CREATE EXTENSION IF NOT EXISTS "uuid-ossp";

-- ----------------------------------------------------------------------------
-- Table 1: Repositories
-- Primary store for analyzed repositories, AI evaluations, scores, and metadata
-- ----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS repositories (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    github_id BIGINT NOT NULL UNIQUE,
    full_name TEXT NOT NULL,
    name TEXT NOT NULL,
    owner TEXT NOT NULL,
    html_url TEXT NOT NULL,
    description TEXT,
    language TEXT,
    topics TEXT[] DEFAULT '{}',
    stars_count INTEGER NOT NULL DEFAULT 0,
    forks_count INTEGER NOT NULL DEFAULT 0,
    open_issues_count INTEGER NOT NULL DEFAULT 0,
    category TEXT NOT NULL,
    license_spdx TEXT,
    default_branch TEXT NOT NULL DEFAULT 'main',
    repo_created_at TIMESTAMPTZ NOT NULL,
    repo_updated_at TIMESTAMPTZ NOT NULL,
    repo_pushed_at TIMESTAMPTZ NOT NULL,
    last_discovered_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    last_analyzed_at TIMESTAMPTZ,
    
    -- AI Analysis Structured Fields (Stored as JSONB for schema flexibility)
    executive_summary TEXT,
    project_overview JSONB,
    main_features JSONB,
    technical_architecture JSONB,
    drawbacks_and_limitations JSONB,
    improvement_opportunities JSONB,
    competitive_analysis JSONB,
    evidence_notes TEXT[] DEFAULT '{}',
    
    -- Calibrated Multi-Dimensional Scores
    technical_quality_score NUMERIC(4, 2),
    documentation_score NUMERIC(4, 2),
    maintainability_score NUMERIC(4, 2),
    innovation_score NUMERIC(4, 2),
    testing_score NUMERIC(4, 2),
    community_score NUMERIC(4, 2),
    overall_score NUMERIC(4, 2),
    confidence_rating TEXT CHECK (confidence_rating IN ('high', 'medium', 'low')),
    score_breakdown JSONB,
    
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- Indexing for rapid queries, rankings, and deduplication
CREATE INDEX IF NOT EXISTS idx_repositories_github_id ON repositories (github_id);
CREATE INDEX IF NOT EXISTS idx_repositories_overall_score ON repositories (overall_score DESC);
CREATE INDEX IF NOT EXISTS idx_repositories_category ON repositories (category);
CREATE INDEX IF NOT EXISTS idx_repositories_language ON repositories (language);
CREATE INDEX IF NOT EXISTS idx_repositories_last_analyzed_at ON repositories (last_analyzed_at);
CREATE INDEX IF NOT EXISTS idx_repositories_stars ON repositories (stars_count DESC);

-- ----------------------------------------------------------------------------
-- Table 2: Repository Snapshots
-- Time-series observations to track star and fork growth over time
-- ----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS repository_snapshots (
    id BIGSERIAL PRIMARY KEY,
    github_id BIGINT NOT NULL,
    stars_count INTEGER NOT NULL,
    forks_count INTEGER NOT NULL,
    recorded_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CONSTRAINT fk_repo_snapshot FOREIGN KEY (github_id) 
        REFERENCES repositories (github_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_snapshots_github_id_time ON repository_snapshots (github_id, recorded_at DESC);

-- ----------------------------------------------------------------------------
-- Table 3: Execution Runs
-- Telemetry log of every scheduled 6-hour execution cycle
-- ----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS execution_runs (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    run_id TEXT NOT NULL UNIQUE,
    executed_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    total_discovered INTEGER NOT NULL DEFAULT 0,
    total_analyzed INTEGER NOT NULL DEFAULT 0,
    top_repo_ids BIGINT[] DEFAULT '{}',
    status TEXT NOT NULL CHECK (status IN ('completed', 'completed_with_errors', 'fatal_error')),
    error_message TEXT,
    duration_seconds NUMERIC(6, 2) NOT NULL DEFAULT 0.0
);

CREATE INDEX IF NOT EXISTS idx_execution_runs_executed_at ON execution_runs (executed_at DESC);

-- ----------------------------------------------------------------------------
-- Table 4: Error Logs
-- Captures non-fatal repo errors and API rate-limit encounters for auditing
-- ----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS error_logs (
    id BIGSERIAL PRIMARY KEY,
    run_id TEXT NOT NULL,
    context TEXT NOT NULL,
    error_message TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_error_logs_run_id ON error_logs (run_id);
CREATE INDEX IF NOT EXISTS idx_error_logs_created_at ON error_logs (created_at DESC);

-- ----------------------------------------------------------------------------
-- View: Star Growth Calculation
-- Computes star increase between latest two observations for each repository
-- ----------------------------------------------------------------------------
CREATE OR REPLACE VIEW view_repo_star_growth AS
WITH ranked_snapshots AS (
    SELECT 
        github_id,
        stars_count,
        recorded_at,
        ROW_NUMBER() OVER (PARTITION BY github_id ORDER BY recorded_at DESC) as rn
    FROM repository_snapshots
)
SELECT 
    r.github_id,
    r.full_name,
    r.overall_score,
    r.category,
    s1.stars_count AS latest_stars,
    s2.stars_count AS previous_stars,
    COALESCE(s1.stars_count - s2.stars_count, 0) AS stars_growth,
    s1.recorded_at AS latest_recorded_at
FROM repositories r
LEFT JOIN ranked_snapshots s1 ON r.github_id = s1.github_id AND s1.rn = 1
LEFT JOIN ranked_snapshots s2 ON r.github_id = s2.github_id AND s2.rn = 2;