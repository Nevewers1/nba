# Claude rebuild: what changed, for independent review

**Written 5 December 2026 (Sydney).** Audience: the owner and Codex, which built the first iteration (`nba_intel`, described in `PROGRAM_REVIEW.md`). This file lists everything Claude did in one session, what was verified, what was not, and where the work departs from `AGENTS.md`.

Branch: `claude/nba-betting-model-review-blq05z`. Base commit: `68740b3`. No pull request was opened.

## 1. Starting point

- The GitHub repo held only the handover docs, `config/` and `data/` (legacy workbook and CSVs). The `nba_intel` package, its tests and the `.phase1`/`.phase2` archives described in `PROGRAM_REVIEW.md` were **not in the repo**, so Claude never read or ran that code. Every statement about the first iteration below comes from `PROGRAM_REVIEW.md` and the repo docs.
- Claude's review of the first iteration, in short: sound record-keeping, but the forecast never met a bookmaker price. It set its own lines at `floor(mean) + 0.5`, picked a side of them, and ranked by an uncalibrated probability. That cannot show whether a bet has value.

## 2. First iteration vs this rebuild

| Area | First iteration (`nba_intel`, per `PROGRAM_REVIEW.md`) | Rebuild (`nba_edge`) |
|---|---|---|
| What is forecast | Model-made lines, `floor(prior mean) + 0.5` | Real bookmaker lines at real prices |
| Prices | None (`UNPRICED`, null odds) | DraftKings via ESPN's feed (free); Sportsbet and other Australian books via The Odds API |
| Selection rule | Top five by model probability above 0.5 | Expected value: blended win probability × price − 1 > 4%; max five, one per player |
| Data source | NBA.com game cards, rosters, injury PDFs, scorer PDFs | ESPN public JSON (box scores, game lines, injuries, props) |
| IDs | Official NBA game and player IDs | ESPN event and athlete IDs |
| History used | 4–12 player games, 7 days of league games | All games since October 2024 (2,944 games, 77,908 player rows) |
| Minutes | Resampled history with regime scenarios | Gradient-boosted regression on form, role, rest, spread, absences |
| Stat model | Poisson attempts × binomial makes, gamma usage factor, Monte Carlo (10,000 draws) | Poisson-loss gradient boosting per market, negative-binomial spread fitted per market, closed form (no simulation) |
| Opponent, pace, game line | Limited or absent | Opponent allowances, pace, spread, total, implied team total |
| Teammate absences | Not modelled | Minutes and production vacated by absent rotation players |
| Calibration | None; fixed 35% shrink in the control | Logistic blend with the bookmaker's margin-free probability, fitted on past settled props |
| Evidence | 54 graded targets on model-made lines | Walk-forward backtest on 41,451 real props, day-clustered intervals |
| Settlement | Manual for prospective slates; SQLite ledger for legacy | `settle` command grades frozen picks from stored box scores; CSV ledger |
| Closing-line value | Not possible (no prices) | Odds snapshots per run; last pre-tip snapshot of the same bookmaker is the close |
| Freeze discipline | Write-once archive with hashes of sources, code and parameters | Write-once slate JSON with a body hash; no source or code manifest |
| Tests | 90 tests | 14 tests |

The rebuild does **not** replace or touch: the legacy import, N24 settlement, SQLite schema, the v3.9/v4.0 paired cohort, or any original data file.

## 3. What was built

All new. 1,334 lines of package code, 171 lines of tests.

| File | Purpose |
|---|---|
| `nba_edge/espn.py` | HTTP client with retries; parsers for scoreboard, game summary (box score), prop odds, injuries, game line |
| `nba_edge/ingest.py` | Incremental build of `data/espn/{games,player_games,props}.csv.gz`; backfill of missing spreads and totals |
| `nba_edge/features.py` | Pregame features from earlier games only; upcoming games use placeholder rows through the same code |
| `nba_edge/model.py` | `PropModel` (minutes, then per-market mean and dispersion), `prob_over`, `Blend` |
| `nba_edge/odds.py` | Pairing ESPN prop entries into over/under rows, margin removal, The Odds API client and parser, name normalisation |
| `nba_edge/backtest.py` | Monthly walk-forward, blend fitted on earlier months only, bet tables, closing checks |
| `nba_edge/slate.py` | Daily slate, credit plan, picks, watch list, snapshots, settlement, closing-line value |
| `nba_edge/__main__.py` | CLI: `update`, `backtest`, `slate`, `settle` |
| `tests/test_nba_edge.py` | 14 network-free tests on synthetic fixtures |
| `data/espn/*.csv.gz` | 2,944 games, 77,908 player-game rows, 237,716 two-way prop rows |
| `data/model/blend.json`, `backtest_summary.json` | Frozen blend weights; full backtest output |
| `docs/NBA_EDGE.md`, `docs/BACKTEST_REPORT.md` | Usage guide; measured results |
| `ledger/` | One frozen slate (6 Dec) and three odds snapshots |
| `requirements.txt`, `.gitignore`, `README.md` | Unpinned dependencies; ignores; a pointer section |

Commits, oldest first: `61cd2e0` (package, data, backtest, ledger), `b28a450` (ignore bundles), `cd90500` (Odds API header auth, `--markets`, same-book closing price), `a719025` (Sportsbet default with credit budget), `83ae4a2` (watch list).

## 4. Method detail a reviewer should check

**Features (`features.build`).** Per player: fast (half-life 3 games) and slow (12) exponentially weighted means of minutes, points, rebounds, assists, threes and attempts, all shifted one game; last minutes; minutes volatility; starter rate; rest days; team games missed. Per team: pace and opponent allowances (half-life 10 games, shifted). Per game: home flag, spread, total, implied team total. Absences: summed slow-form minutes, points, rebounds and assists of rotation teammates (≥10 minutes) assumed out.

**Absence rule.** Historical rows assume a teammate is out only if he missed the team's previous game. Who actually sat in the game being forecast is never used. Live rows use ESPN's injury list (status "Out") instead.

**Model (`model.PropModel`).** `HistGradientBoostingRegressor`, fixed seed. Minutes use squared error. Each of eight markets (PTS, REB, AST, FG3M, PRA, PR, PA, RA) uses Poisson loss with the features plus the minutes projection; training uses 3-fold out-of-fold minutes. Dispersion `alpha` (variance = mu + alpha·mu²) is fitted per market by maximum likelihood on out-of-fold means.

**Blend (`model.Blend`).** Logistic regression of "over won" on model log-odds and bookmaker margin-free log-odds. Live weights: market 0.786, model 0.230, intercept −0.029, fitted on 41,451 out-of-sample props.

**Backtest (`backtest.run`).** For each month with priced props, fit on all earlier games, score that month. The blend for a month is fitted on earlier months' out-of-sample rows and needs at least 4,000 of them, so bet results start in May 2026.

**Live slate (`slate.make_slate`), default `--source sportsbet`.**
1. Free DraftKings prices from ESPN are scored for every game.
2. Game-and-market pairs with a screen edge above 1.5% are requested from The Odds API, best first, up to 12 credits.
3. Picks come from Sportsbet rows only: edge above 4%, projected minutes ≥ 15, no injury flag, one per player, max five.
4. Watch list: next five props with edge above 1%, one per player, excluding picked players. Graded separately.
5. Slate JSON is written once per Sydney date and never overwritten. Later runs save a snapshot and re-price only frozen props.

## 5. Results

From `data/model/backtest_summary.json` (DraftKings, 15 Jan to 5 Dec 2026, 93 game days).

| Measure | Value |
|---|---|
| Brier, model alone / bookmaker / blend | 0.2526 / 0.2477 / 0.2471 (coin flip 0.2500) |
| Points error (MAE), model / recent form / bookmaker line | 5.02 / 5.13 / 4.86 |
| Minutes error (MAE) | 4.84 |
| Opening prices, edge > 4% | 5,219 bets, +4.0% ROI, 95% range −0.9% to +8.3% |
| Opening prices, edge > 6% | 3,103 bets, +8.2% ROI, range +2.4% to +13.6% |
| Closing prices, edge > 4% | 399 bets, −5.3% ROI, range −17.1% to +5.2% |
| Betting every side | −6.5% |
| Side split at 4% | 5,029 Unders (+4.2%), 190 Overs (−1.2%) |
| Closing-line check on opening bets | Line moved our way in 63% of 459 moved lines; same-line bets worth −2.6% at the closing fair price (956 bets) |

Claude's reading: the model alone is worse than the bookmaker. The blend shows a possible edge at opening prices that is not statistically secure at the 4% bar, and none at closing prices. Most of it is a general Under tilt (Overs won about 47%).

## 6. What was verified, and how

- 14 tests pass (`python -m pytest -q`).
- Ingest, line backfill, backtest, slate (all three sources) and settle were each run end to end in this session.
- Over/under labelling: ESPN's feed does not label sides. Treating the first entry as the Over gives a slope of 0.99 between implied probability and results for DraftKings. The same test gives about 0 for the older ESPN BET feed, so those prices are excluded from all priced results.
- Spread sign: 12 games compared between the summary and core odds endpoints, all identical.
- The Odds API: live call on 5 Dec returned props from Sportsbet, PointsBet, Unibet, Neds, Ladbrokes and BetRight for BOS @ DET; 188 of 196 priced props for two games were Sportsbet.
- Slate freeze: a second run on the same date returned `ALREADY_RECORDED` and left the file unchanged.

## 7. Not verified, known weaknesses, and departures from `AGENTS.md`

**Not verified**
- Neither scheduled task has fired yet.
- `settle` has never graded a real pick (no frozen game was final).
- ESPN player and team assignments were not cross-checked against official NBA sources.
- `docs/BACKTEST_REPORT.md` and `backtest_summary.json` were generated at commit `61cd2e0`. Model and feature code are unchanged since, but the backtest was not rerun after later commits.

**Weaknesses**
- Opening prices may not be obtainable in practice; the feed gives no timestamp for them.
- Historical "current" prices were updated after tip for most props, so the closing sample is small (9,839 props) and possibly unrepresentative.
- Blend weights come from DraftKings and are applied to Sportsbet prices unchanged.
- The Sportsbet path only prices markets that looked good at DraftKings, so the pick pool is filtered by another bookmaker.
- The 4% bar, 1.5% screen bar, half-lives and model settings were chosen by judgement, not tuned or pre-registered. The 4% and 6% results were both looked at.
- One model and one blend cover all eight markets' logic; no per-market or per-side blend.
- 33 of 2,977 finals failed to download and are missing.
- ESPN minutes are whole numbers. Overtime is not flagged (the `periods` field came back 0).
- Odds API players are matched to ESPN players by normalised name within a game. Unmatched names are skipped; two players with the same normalised name in one game would not be detected.

**Departures from `AGENTS.md`**
- Official NBA game and player IDs are not used; NBA.com blocks cloud servers. ESPN is not an official source.
- No typed models, provider interfaces or database transactions; tables are gzip CSVs and pandas frames.
- No dependency lock, no CI workflow.
- Slates carry a body hash only: no raw-response hashes, source timestamps, or code and parameter manifests.
- The paired v3.9 control vs v4.0 challenger design is not continued. v5.0 is a third, separate model with its own ledger.
- `price_status` is written as `VERIFIED_PRICE` with `stake_cents` 0. Prices come from a feed, not independently verified against the bookmaker's site.
- Scheduling was enabled at the owner's request in this session (section 8).
- `data/espn` and `ledger` are committed to the repo.

## 8. Changes outside the repo

- **Cloud environment `nba`** (personal): allows `stats.nba.com`, `cdn.nba.com`, `api.the-odds-api.com`, `site.api.espn.com`, `site.web.api.espn.com`, `sports.core.api.espn.com`. The two NBA hosts are allowed but refuse cloud connections.
- **Odds API key**: saved by the owner as a network secret for `api.the-odds-api.com`, sent in the `x-api-key` header. It is not in the repo or any environment variable. 451 of 500 monthly credits remained after testing.
- **Scheduled tasks** (fresh session each run, model `claude-opus-5-5`):
  - "NBA daily paper slate", 6:43am Sydney: `update`, `settle`, `slate`, commit and push, report with push notification.
  - "NBA closing prices snapshot", 10:13am Sydney: `slate` (snapshot only), commit and push, silent.

## 9. Reproduce

```sh
git checkout claude/nba-betting-model-review-blq05z
pip install -r requirements.txt
python -m pytest -q                 # 14 passed
python -m nba_edge backtest         # about 4 minutes, offline; rewrites data/model/*
python -m nba_edge slate --source espn --ledger /tmp/ledger_check   # free, needs ESPN access
```

`backtest` runs entirely from the committed `data/espn` tables. Session environment: Python 3.13.18, numpy 2.5.3, pandas 3.0.5, scipy 1.18.1, scikit-learn 1.9.1.

## 10. Questions for the reviewer

1. Is there any leakage in `features.build` or `_absences`? The test only alters the final game's stats and checks its features are unchanged.
2. Game spread and total are taken as stored (likely closing values) and used as pregame features against **opening** prop prices. Does that leak later information into the opening-price backtest?
3. Is the first-entry-is-Over rule safe for DraftKings in every market, or only on average?
4. Is the blend's edge anything more than "bet Unders"? Compare against a blanket-Under baseline at the same prices.
5. Does `pair_props` ever pair two alternate-line entries as a main line in the DraftKings era?
6. Are the day-clustered intervals wide enough, given several props per player per game?
7. Should the settlement and freeze evidence be brought up to the first iteration's standard (source hashes, manifests, official IDs) before any result is trusted?
8. Is there anything in the first iteration's estimator (regime scenarios, attempt-and-conversion split) worth porting as features here?

## 11. Follow-up after the independent assessment (commit `f9b8ab2` and later)

The assessment's two independent numbers were reproduced from the saved rows: bookmaker-only recalibrated Brier 0.24754 and blanket-Under ROI −3.44%. Section 5's reading that the edge was "mostly a general Under tilt" was wrong and is withdrawn.

**Adopted**

| Assessment point | Change | Result |
|---|---|---|
| Game spread and total may leak into the opening replay | Sensitivity run without the four game-line features | Opening edge unchanged: +4.6% at the 4% bar (range 0.0% to +8.6%) against +4.0% with them |
| Closing test used the latest blend weights | Each month now uses its own walk-forward weights | Closing ROI at 4% is +2.2% (−4.6% to +10.7%), not −5.3%; negative at 6% and 8%. Still no reliable edge |
| ROI covered every qualifying prop, not the live rule | Five a day, one per player, 4% bar, 15 projected minutes | 374 bets, +10.7% (−1.3% to +24.9%) at opening prices |
| Is the model more than a recalibrated bookmaker or an Under tilt? | Both baselines added to the report | Bookmaker-only rule loses at every bar; blanket Under −3.4% |
| Closing run could overspend | 3-credit closing cap; daily allowance from the live balance with a 35-credit reserve | Unit-tested; live closing run used 1 credit |
| Screen blind spot | 3 of the 12 opening credits go to seeded random game-markets outside the shortlist, tagged `sampled` | Live run on 7 Dec recorded two sampled watch-list props |
| Missing player graded void | Missing from the box stays pending; only a listed non-participant is void | Unit-tested |
| Post-tip quotes accepted | Prices stamped at or after tip are dropped | Unit-tested |
| Whole-line pushes | Push mass modelled; EV = win × price + push − 1 | Unit-tested |
| Name and event matching | Duplicate names in a game match neither player; event start must be within 3 hours of the ESPN tip | Unit-tested |
| "Verified" label | `price_status` is now `FEED_PRICE`; slates also record the code commit and the credit plan | Seen in a live slate |

**Not adopted, with reasons**

- Scoring v3.9 and v4.0 on the same Sportsbet quotes: that code is not in this repo and NBA.com is unreachable from the cloud. This needs to be done on the Codex side.
- Mapping to official NBA identities: same access limit.
- A reservation-and-reconcile credit ledger and 28–31 day budget simulations: the balance header and a daily allowance cover a 500-credit plan.
- Appending grade corrections when a box score is later corrected: `ingest` never re-fetches a stored final, so there is no corrected input yet.
- A separate snapshot-only command: a second `slate` run on a frozen date already behaves that way; if no slate exists it freezes one, and the scheduled report flags that.

Tests: 20 pass. The backtest was rerun in full at this commit, so `backtest_summary.json` and `BACKTEST_REPORT.md` now match the code. Running two model fits at once in this 4-core container stalled both; run one job at a time.
