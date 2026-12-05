# NBA Intelligence | Codex project handover

**Prepared:** 3 December 2026, Australia/Sydney  
**Stage:** research prototype; paper analytics only  
**Owner's objective:** build a reliable, reproducible NBA player-prop forecasting and settlement engine before investing in a custom UI.

## Start here

1. Extract this folder, open it as a new local Codex project (private repository recommended).
2. Read `AGENTS.md`, `ROADMAP.md`, and `START_CODEX.md`. Paste the task in `START_CODEX.md` into Codex.
3. Implement Phase 1 first: import historical records, resolve identity, fetch official finals, settle, reconcile, test. Do not start a dashboard redesign or live paper selection system yet.
4. Preserve the original workbook in `data/`. Use the CSVs for inspection and import; compare them to the workbook before migration. Nothing in the legacy workbook has been changed by this handover.
5. Do not re-enable the old scheduled tasks or enable a replacement scheduler until the migration and write/readback gates pass. Only one process may own settlement/publication at a time.

## nba_edge (v5.0, market-anchored rebuild)

`nba_edge/` is an executable rebuild of the forecasting side that prices real bookmaker lines. Start with `docs/NBA_EDGE.md` and the measured results in `docs/BACKTEST_REPORT.md`. It is paper only and its results are kept apart from the legacy ledger.

## Contents

| File | Purpose |
|---|---|
| `AGENTS.md` | Mandatory engineering rules and source-of-truth hierarchy |
| `START_CODEX.md` | Copy/paste first implementation task |
| `MODEL_V3_9.md` | Reconstructable control and known gaps |
| `MODEL_V4_0.md` | Challenger design and proposed executable specification |
| `DATA_SCHEMA.md` | Canonical IDs, tables, import and Sheet mapping |
| `SETTLEMENT_RULES.md` | Grade and reconcile exactly, recover overdue records |
| `MODEL_LEARNINGS.md` | Historical findings and proposed controlled tests |
| `VALIDATION.md` | Unit, integration, shadow and promotion gates |
| `ROADMAP.md` | Build sequence, ownership and cutover |
| `docs/DATA_SOURCES.md` | Data-source contracts and access risks |
| `docs/OPERATIONS.md` | Scheduling, logging, failures and restart behavior |
| `config/paper_policy.json` | Proposed policy defaults, not executable model |
| `data/` | Original XLSX, CSV values from all five tabs, baseline audit and overdue register |

## Current state

Historical indicative records: 9 decisions, 5 W / 4 L, A$900 paper stake, +A$41.70 indicative net, 4.633% indicative ROI. Independently price-verified stake A$0, verified ROI undefined. Prospective settled records: 19 W / 9 L / 1 VOID, 67.86% across 28 decisions; Brier 0.22702857; mean forecast 55.64286%. These are ledger-derived, not a fresh audit of all official outcomes. Five v3.9 singles and eleven other directional screen candidates from 24 November plus one unpriced multi are unresolved. No v4.0 forecast pairs are recorded.

The previous pregame and review tasks are now reported disabled by the automation service as of this handover; no schedule was changed in creating this pack. On 3 December earlier they were active, but the pregame run stopped before calculations and publication. The first implementation goal is reliability, not improving apparent hit rate.

## Scope and caveats

This is a requirements and migration package, not a working engine. The historical model was largely heuristic. No fully specified v3.9 executable code, complete pregame feature snapshots, verified historical odds, complete injury archive or calibrated v4.0 implementation exists in the supplied data. Do not manufacture those missing facts or use final-game information as pregame inputs. Any new mathematical choice must be documented, versioned and tested. Treat the CSV and XLSX data as private, even though statistics sources may be public.

Suggested stack: Python 3.12, NumPy, SciPy, pandas or Polars as needed, SQLite with migrations, pytest, structured logging, optional Google Sheets adapter. Develop locally first. Deployment environment and data subscriptions are undecided. No actual wagering, real-money account connections, or bet placement.
