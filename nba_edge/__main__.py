"""Command line: python -m nba_edge {update,backtest,slate,settle}."""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="nba_edge", description=__doc__)
    ap.add_argument("--data", type=Path, default=ROOT / "data" / "espn")
    ap.add_argument("--model-dir", type=Path, default=ROOT / "data" / "model")
    ap.add_argument("--ledger", type=Path, default=ROOT / "ledger")
    sub = ap.add_subparsers(dest="cmd", required=True)
    u = sub.add_parser("update", help="fetch new final box scores, game lines and prop prices")
    u.add_argument("--days", type=int, default=7)
    u.add_argument("--since", help="YYYY-MM-DD (overrides --days)")
    sub.add_parser("backtest", help="walk-forward test against real bookmaker prices; refreshes blend weights")
    s = sub.add_parser("slate", help="freeze today's paper picks from live prices (also snapshots odds)")
    s.add_argument("--source", choices=["sportsbet", "espn", "oddsapi"], default="sportsbet",
                   help="sportsbet: free DraftKings screen, then Sportsbet prices only where promising (default); "
                        "espn: DraftKings only, free; oddsapi: all Australian props, about 8 credits a game")
    s.add_argument("--budget", type=int, default=12, help="max Odds API credits for the opening run (sportsbet source)")
    s.add_argument("--close-budget", type=int, default=3, help="max credits for a later closing-price run")
    s.add_argument("--min-edge", type=float, default=0.04)
    s.add_argument("--markets", help="comma list, e.g. PTS,REB,AST,FG3M (oddsapi: one credit per market per game)")
    s.add_argument("--date", help="Sydney date YYYY-MM-DD (default: today in Sydney)")
    sub.add_parser("settle", help="grade frozen picks and report results and closing-line value")
    a = ap.parse_args(argv)

    if a.cmd == "update":
        from .ingest import backfill_lines, ingest
        end = datetime.now(timezone.utc).date()
        start = datetime.strptime(a.since, "%Y-%m-%d").date() if a.since else end - timedelta(days=a.days)
        out = ingest(a.data, start, end, log=lambda m: print(m, file=sys.stderr))
        out["lines_backfilled"] = backfill_lines(a.data, log=lambda m: print(m, file=sys.stderr))
    elif a.cmd == "backtest":
        from .backtest import run
        out = run(a.data, a.model_dir, log=lambda m: print(m, file=sys.stderr))
    elif a.cmd == "slate":
        from .slate import make_slate
        out = make_slate(a.data, a.ledger, a.model_dir, source=a.source, min_edge=a.min_edge, sydney_date=a.date, budget=a.budget, close_budget=a.close_budget,
                         markets=tuple(a.markets.split(",")) if a.markets else None)
    else:
        from .slate import settle
        out = settle(a.data, a.ledger)
    print(json.dumps(out, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
