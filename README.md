# GitHub Repository Intelligence Agent

An autonomous, multi-language AI agent that continuously discovers emerging GitHub repositories, performs safe static inspection and structured technical evaluation via OpenAI, stores intelligence in Supabase PostgreSQL, and delivers scheduled briefing reports via Resend every six hours.

---

## 1. System Architecture

```text
┌────────────────────────────────────────────────────────────────────────┐
│                        GitHub Actions (Cron: 0 */6 * * *)               │
└───────────────────────────────────┬────────────────────────────────────┘
                                    │ triggers
                                    ▼
┌────────────────────────────────────────────────────────────────────────┐
│                          src/main.py Orchestrator                      │
├────────────────────────────────────────────────────────────────────────┤
│ 1. Fetch known IDs & snapshots ───► Supabase PostgreSQL                │
│ 2. Multi-strategy discovery   ───► GitHub REST API (all languages)     │
│ 3. Noise & re-analysis filter ───► Filter Engine                       │
│ 4. Safe file tree inspection  ───► Repository Analyzer                 │
│ 5. Structured assessment       ───► OpenAI API (Pydantic Schema)       │
│ 6. Weighted scoring & audit   ───► Scoring Engine                      │
│ 7. Idempotent upsert & history ───► Supabase PostgreSQL                │
│ 8. HTML/Text report rendering ───► Report Generator                    │
│ 9. Briefing email delivery    ───► Resend REST API                     │
└────────────────────────────────────────────────────────────────────────┘