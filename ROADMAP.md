# Roadmap and cutover

## P0: build the foundations first

**Phase 1 (first Codex task):** local Python project, source adapters, SQLite, migration/import, settlement CLI, test fixtures and reconciliation. Recover N24 with official sources, one result at a time. Produce readback and outstanding blocker report. Do not change live workbook by default. Acceptance: `VALIDATION.md` Phase 1. Deliver a tested reproducible CLI and migration log, not just design prose.

Suggested commands (implement, not currently available): `python -m nba_intel import-legacy --dry-run`, `... reconcile`, `... settle --oldest-first --dry-run`, `... settle --oldest-first --commit-local`, `... status`, `pytest`. Add `.env.example`, dependency lock, CI, structured logs, migrations and fixture source manifests. Dry-run first. Only allow outbound writes with explicit `--commit` and configured destination.

**Phase 2:** feature adapters, temporal data snapshots, freeze v3.9 reconstruction, implement v4.0 actual simulation engine and tests. Model version/config manifest and recorded decisions required. Run synthetic demo, then legitimate prospective shadow. No retroactive predictions. Keep external data cross-checks optional when unavailable; record gaps.

**Phase 3:** game-by-game paper-only shadow publication, independent settlement, outbox Sheet sync, daily report. Default stake zero. Run locally before selecting hosting. Validate no silent data failure, no duplicate, official identity and final readback. Owner signs off live writes and scheduler.

**Phase 4:** 100+ paired non-void evaluation; compare control/challenger and uncertainty. Price-verified cohort separate; no paid API until trial confirms player prop coverage and price capture. Review and only then decide whether to use paper stakes with verified pricing. Do not pursue real wagering.

**Phase 5 optional:** custom app/dashboard after model and ops pass. Google Sheets is enough initially.

## Ownership and cutover

The old ChatGPT pregame and settlement tasks were reported paused at export; do not modify automatically. Avoid running overlapping writers. Use isolated local DB, migration dry-run, then shadow read-only comparison. Before replacement live scheduling: owner approves destination/service credentials, backup, timezone, one canonical writer, cutover timestamp, reconciliation. If rollback needed, disable new scheduler before enabling old, export pending IDs and outbox state. Never lose frozen records. Keep manual runbook and audit trail.

## Deployment options (decision deferred)

Local Mac: easy, but sleep/offline makes pregame schedules unreliable. GitHub Actions: convenient CI and initial scheduled tests, not guaranteed exact timing; ephemeral filesystem requires external persistence or safe persistent host. Lightweight persistent cloud service + cron/managed scheduler: suitable when stable access, costs, secrets and backups verified. SQLite requires durable volume and single writer; otherwise choose managed Postgres. Evaluate first with zero paid data commitment. Owner controls costs, external access and deployment.

## Explicit non-goals

No live betting integration, credentialed sportsbook, scraping in violation of terms, forced picks, fabricated odds, historical backfilling, current UI redesign, automatic self-training/promotion, or promise of profit.
