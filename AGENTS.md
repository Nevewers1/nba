# AGENTS.md | Project operating instructions

## Mission and non-negotiables

Build a deterministic, testable paper forecasting and analytics pipeline for NBA player markets. No real-money activity, sportsbook login, automated bet placement or payout claims. Never fabricate data, odds, simulations, calibration, sources, timestamped records or completed work. Do not call a run successful until its persisted results and totals are independently read back. Keep the owner informed of blockers by exact record ID, age and reason.

## Order of work

- Start with `START_CODEX.md` and Phase 1 of `ROADMAP.md`. Do not skip settlement, identity resolution, idempotency or migrations.
- Read the five original workbook tabs from `data/legacy_tracker_2026-12-03.xlsx` or CSV derivatives. Keep originals immutable. Reconcile by canonical ID and report discrepancies instead of adjusting legacy records to make totals agree.
- Prefer official NBA game IDs and player IDs. Confirm roster as of game date, opponent, official game final status and player box-score identity. Name matching alone is insufficient. Reject ambiguous/mismatched records rather than auto-correcting frozen predictions. Keep a documented alias map.
- Freeze only before actual tipoff, in UTC with Sydney display date. No retroactive forecast, threshold, price or probability changes. Append correction/audit events, never mutate frozen original payloads. Only a settlement record can be revised for an official stat correction, with previous revision retained.
- Process each final verified record independently; missing input for one game must not block another. Persist and read back each coherent settlement transaction. Run a daily reconciliation against official data and report outstanding IDs.
- Distinguish `UNPRICED`, `INDICATIVE_HISTORICAL`, and `VERIFIED_PRICE`. Only verified, sourced bookmaker lines and stored verified odds qualify for nonzero hypothetical stake, subject to future validation and policy approval. Model-target and heuristic predictions are zero stake.
- Run v3.9 reconstructed control and v4.0 challenger on identical frozen player/game/market/side/line keys, no duplicate stakes. Freeze parameter manifests. No control refitting, market reweighting or promotion before at least 100 prospective paired non-void outcomes. A reconstruction is not the exact historical model.
- Never grade nondirectional or game-only rejections. Grade all eligible directional threshold candidates separately from selections. Do not count screen copies, multi legs or model pairs as extra singles.
- Record simulation seeds, input snapshot hashes, model/code/config version, count actually executed and uncertainty. Missing evidence stays missing. Do not call heuristic probability simulated or calibrated.
- Use dependency injection, provider interfaces, typed models, small functions, transactions, deterministic unit fixtures and network-free CI. No hard-coded secrets, tokens, API credentials or user personal info. Keep raw data and logs out of a public repo.

## Source-of-truth order

Frozen pregame source rows > append-only canonical imported payloads > validated official game facts > computed aggregates > dashboard/old chat summaries. The provided workbook can itself contain incorrect game labels, inconsistent historical totals and indicative results. Its data is authoritative about what was recorded, not about what actually happened. Verify against official sources independently.

## Definition of completion

Every phase requires executable code, tests and documented local invocation. Show real commands, actual test output, data limitations, files changed, and next step. For live runs, list inputs, processed IDs, outcomes, readback, reconciliation, pending reasons, next retry. Never claim inaccessible services work. The owner must approve enabling external writes, paid feeds, hosting or production scheduling.
