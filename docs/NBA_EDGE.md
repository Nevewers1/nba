# nba_edge: market-anchored prop model (v5.0)

`nba_edge` is a rebuild of the prediction side of this project. It keeps the paper-only, freeze-before-tip discipline of the original handover and changes what is being predicted: every pick is a real bookmaker line at a real price, and the bookmaker's own probability is the starting point.

## What it does

1. **Data.** Box scores, game spreads and totals, injuries and sportsbook prop prices come from ESPN's public JSON endpoints. NBA.com refuses connections from cloud servers, so the official NBA IDs used by the legacy ledger are not used here; ESPN game and athlete IDs are.
2. **Features.** Built only from games that tipped before the game being forecast: fast and slow form for minutes and production, starter rate, rest, opponent allowances, pace, the game's spread and total, and the minutes and production vacated by absent teammates.
3. **Model.** A gradient-boosted minutes projection feeds a Poisson-loss gradient-boosted mean for each market. A negative-binomial spread fitted per market turns the mean into the chance of clearing a line.
4. **Market blend.** A logistic regression combines the model's log-odds with the bookmaker's margin-free log-odds, fitted on past settled props. Current weights are about 0.79 market, 0.23 model (`data/model/blend.json`).
5. **Picks.** A prop is picked only when the blended win probability times the offered price exceeds 1 by the edge bar (default 4%), at most five per day and one per player. Stake is always zero.
6. **Ledger.** `ledger/slates/DATE.json` is written once per Sydney date and never overwritten. Every run also saves an odds snapshot; the last one before tip is the closing price used for closing-line value.

## Commands

```sh
pip install -r requirements.txt
python -m pytest -q                       # 12 network-free tests
python -m nba_edge update                 # new finals, game lines, prop prices (last 7 days)
python -m nba_edge backtest               # walk-forward test; rewrites blend.json and the summary
python -m nba_edge slate                  # freeze today's Sydney-date picks; rerun later to snapshot closing odds
python -m nba_edge slate --date 2026-12-06
python -m nba_edge settle                 # grade picks, paper units, closing-line value
```

A typical day: `update`, `settle`, then `slate` in the morning; `slate` again shortly before the first tip so closing prices are captured.

## Prices

| Source | Flag | Key | Bookmaker | Status |
|---|---|---|---|---|
| ESPN odds feed | `--source espn` (default) | none | DraftKings (US) | Run live and backtested |
| The Odds API | `--source oddsapi` | sent in the `x-api-key` header; from `ODDS_API_KEY`, or injected by the cloud environment when unset | Sportsbet preferred, other Australian books as fallback | Run live on 5 Dec 2026: 188 of 196 priced props for two games came from Sportsbet |

Sportsbet is not scraped. Its site terms and bot protection rule that out, and `AGENTS.md` forbids bypassing access controls. The Odds API is a licensed feed. Each market costs one credit per game (eight markets by default), so a free 500-credit month covers roughly nine full slates; `--markets PTS,REB,AST,FG3M` halves the cost.

The blend weights were fitted on DraftKings prices. Using them on another bookmaker's prices is an assumption until that bookmaker has its own settled sample.

## Known limits

- See `docs/BACKTEST_REPORT.md`. The edge at opening prices is not statistically secure and there is none at closing prices.
- The model alone is overconfident and worse than the bookmaker; only the blend is used for picks.
- ESPN's feed labels neither side of a prop. The first entry is treated as the Over, which the backtest verifies for DraftKings (slope 0.99) and rejects for the earlier ESPN BET feed, whose prices are stored but excluded.
- Historical "current" prices are often updated after tip, so historical closing lines are sparse. Prospective snapshots fix this going forward.
- Injuries: live slates treat ESPN "Out" as out and skip players with any other injury flag. The backtest assumes a teammate who missed the previous game is out.
- 33 of 2,977 finals could not be fetched and are absent from `data/espn`.
- These results are separate from the legacy ledger and the v3.9/v4.0 paired cohort, and must not be merged with them.
