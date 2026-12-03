# Data schema and migration contract

## Existing workbook

https://docs.google.com/spreadsheets/d/11Rrj4bOx5swolaIh3wQ2FZclHQb-AIJI_WCG4HgPquA/edit

Source snapshot exported 3 December 2026 Sydney. Original XLSX preserved; CSVs are values-only derivatives, not substitutes for formulas or metadata. Five tabs: Dashboard (93 rows through last populated row, may contain gaps), Bet Ledger (43 records plus header), Multis (10 + header), Model Learnings (33 + header), Market Screen (106 rows after header including blank ID rows). Inspect original raw cells before migration; do not assume contiguous rows or unique screen IDs without checking.

Bet Ledger columns A:R: ID, Sydney Date, Model, Player, Market, Line, DK decimal odds, Price status, Stake AUD, Result, Net P/L AUD, Running P/L, Model P(win), Confidence, Source, Before tipoff timestamp, Result source, Notes.

Multis A:M: ID, Date, Legs, Bookmaker, Combined Odds, Price status, Paper Stake, Legs result, Net P/L, Model joint p, Version, Timestamp, Notes.

Market Screen A:O: ID, Sydney date, Model version, Game, Player, Market, Exact line, Source odds, P(win), Base EV, Stress EV, Disposition, Outcome, Net P/L (if priced), Reason / source.

Model Learnings A:F: Date, Version, Finding, Next-day change, Mandatory check, Status. Preserve all rows, including externally reported slips not part of prospective ledger.

Dashboard is a presentation view, not canonical. Historic stale totals exist. Keep legacy copy intact and produce a new computed summary with cohort provenance.

## Proposed SQLite schema (implement via numbered migrations)

| Table | Primary/unique key | Essential fields |
|---|---|---|
| raw_import | workbook_hash + tab + row_number | raw cells JSON, original legacy ID, import UTC, source URI; immutable |
| game | NBA game_id | season, away/home IDs, scheduled/actual UTC tip, status, final UTC, source timestamp |
| player | NBA player_id | canonical name, aliases |
| roster_snapshot | player_id + team_id + as_of | team/date evidence, status, source |
| source_snapshot | content_hash | URL, retrieval UTC, published UTC, payload location, provider, permissions, status |
| availability | game_id + player_id + checked_at | status, report source, team submitted, expected role/minutes cap, evidence |
| candidate | candidate_id | game_id, player_id, market code, period, side, exact decimal threshold, provenance, frozen_at UTC, Sydney date, eligibility, raw import link |
| forecast | candidate_id + model_version + config_hash | feature snapshot hash, code hash, expected minutes/stat/opportunities/efficiency, quantiles, P(W/L/P), stress, method, draws, seed, rank inputs |
| selection | selection_id; unique(candidate_id) for daily single | legacy alias, rank at freeze, cohort, status, price_id or null, stake cents, selected model |
| price_snapshot | price_id | candidate_id, bookmaker, line, decimal odds, capture UTC, independent verification, rules snapshot |
| multi | multi_id | Sydney date, frozen UTC, stored combined price only, stake cents, provenance |
| multi_leg | multi_id + leg_id | candidate or external immutable leg, ordinal, snapshot, settlement revision |
| final_stat | game_id + player_id + source_revision + period | minutes seconds, stat components, DNP flag, final confirmation, source hash |
| settlement | candidate_id + revision | actual, outcome, margin, reason, verified at, final source, latest flag, diagnostics |
| cashflow | selection_or_multi_id + settlement_revision | stake cents, net cents, pricing cohort, settlement date, supersedes |
| screen_event | screen_id | candidate_id nullable, selected alias, disposition, reason, source, cutoff; no W/L for nondirectional |
| learning | learning_id | date, version, finding, hypothesis, test cohort, acceptance metric, status |
| run / blocker / outbox | generated UUID / idempotency key | phase, UTC times, exact IDs, blocker age, retry, readback, sheet sync/notify status |

Implement FKs, unique constraints, indexes on pending status/date, transactions, schema version and immutable payload hashes. Separate identity resolution mapping from frozen legacy text. Legacy rows without known IDs are staged and quarantined until verified. Do not automatically rewrite `OKC @ IND` to another game for an unmatched player. Stable canonical candidate identity includes game, player, period, stat, direction, exact line and frozen forecast issuance; allow revisions only before publication by creating new version, not overwriting. Prevent multiple paper selections for the same market on the same day/threshold/side; enforce daily cap atomically. Map selected screen suffix `-S` to its ledger ID, not a second selection. Distinguish eligible screen candidates from opposite-side duplicates if both recorded. No duplicate economic wager for control/challenger, aliases or multi leg copies.

## Migration sequence

1. Hash originals and import raw rows with original number and raw cells. Re-run yields same import count. Dates parse as Sydney time with zoneinfo; ambiguous/invalid timestamps flagged. Use Decimal for thresholds, odds and financial rounding; preserve raw representation.
2. Normalize market codes and status (OPEN/blank -> pending only for directional eligible rows). Attach historical provenance. Keep indicative P/L separate, never promote it to verified.
3. Resolve aliases via official game date/team/player ID; preserve explicit blocker. For old results, import as reported, with verification status distinct; do not overwrite legacy grading until independent audit and correction event.
4. Compare totals by cohort to `data/baseline_audit.json`; flag any mismatch. Keep legacy workbook read-only until owner approves a dry-run Sheet sync plan.
5. SQLite becomes canonical for new engine. Mirror derived totals and settlement fields via idempotent outbox to Sheet; pregame payload immutable, exact ID lookup before write, readback + reconcile. Never assume a successful API response is enough. Back up database before migrations; test restore.
