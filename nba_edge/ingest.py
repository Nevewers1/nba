"""Build and incrementally update the local tables from ESPN.

Tables (gzip CSV under data/espn/): games, player_games, props. A game is
fetched once after it is final; reruns only fetch what is missing.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

from .espn import Espn, FetchError

TABLES = ("games", "player_games", "props")
ID_COLS = {"game_id": str, "player_id": str, "team_id": str, "home_id": str, "away_id": str}


def load(data_dir: Path) -> dict[str, pd.DataFrame]:
    out = {}
    for t in TABLES:
        p = Path(data_dir) / f"{t}.csv.gz"
        try:
            out[t] = pd.read_csv(p, dtype=ID_COLS) if p.exists() else pd.DataFrame()
        except pd.errors.EmptyDataError:
            out[t] = pd.DataFrame()
    return out


def save(data_dir: Path, tables: dict[str, pd.DataFrame]) -> None:
    Path(data_dir).mkdir(parents=True, exist_ok=True)
    for t, df in tables.items():
        df.to_csv(Path(data_dir) / f"{t}.csv.gz", index=False)


def compact_props(props: pd.DataFrame) -> pd.DataFrame:
    """Keep only two-way markets (a line listed exactly twice); drop one-sided alternate ladders."""
    if not len(props):
        return props
    p = props.dropna(subset=["line_open"])
    n = p.groupby(["game_id", "player_id", "market", "line_open"])["pair_idx"].transform("count")
    return p[n == 2].reset_index(drop=True)


def _days(start: date, end: date):
    d = start
    while d <= end:
        yield d
        d += timedelta(days=1)


def ingest(data_dir: Path, start: date, end: date, espn: Espn | None = None,
           workers: int = 8, with_props: bool = True, log=print) -> dict:
    espn = espn or Espn()
    tables = load(data_dir)
    have = set(tables["games"]["game_id"]) if len(tables["games"]) else set()

    with ThreadPoolExecutor(workers) as ex:
        boards = list(ex.map(lambda d: _safe(espn.scoreboard, d) or [], _days(start, end)))
    todo = [g for day in boards for g in day
            if g["completed"] and g["season_type"] in (2, 3, 5) and g["game_id"] not in have]
    log(f"{len(todo)} new final games to fetch ({len(have)} already stored)")

    def one(g):
        res = _safe(espn.summary, g["game_id"])
        if res is None:
            return None
        game, rows = res
        if not rows:
            return None
        props = (_safe(espn.props, g["game_id"]) or []) if with_props else []
        return game, rows, props

    games, rows, props, failed = [], [], [], 0
    with ThreadPoolExecutor(workers) as ex:
        for i, res in enumerate(ex.map(one, todo), 1):
            if res is None:
                failed += 1
                continue
            games.append(res[0]); rows += res[1]; props += res[2]
            if i % 200 == 0:
                log(f"  {i}/{len(todo)}")
    if games:
        tables["games"] = pd.concat([tables["games"], pd.DataFrame(games)], ignore_index=True)
        tables["player_games"] = pd.concat([tables["player_games"], pd.DataFrame(rows)], ignore_index=True)
        if props:
            tables["props"] = pd.concat([tables["props"], compact_props(pd.DataFrame(props))], ignore_index=True)
        save(data_dir, tables)
    return {"fetched": len(games), "failed": failed, "games": len(tables["games"]),
            "player_rows": len(tables["player_games"]), "prop_rows": len(tables["props"])}


def backfill_lines(data_dir: Path, espn: Espn | None = None, workers: int = 8, log=print) -> int:
    """Fill missing game spread/total from the core odds listing."""
    espn = espn or Espn()
    tables = load(data_dir)
    g = tables["games"]
    miss = g.index[g["spread_home"].isna() | g["total"].isna()]
    with ThreadPoolExecutor(workers) as ex:
        res = list(ex.map(lambda gid: _safe(espn.game_line, gid) or (None, None), g.loc[miss, "game_id"]))
    g.loc[miss, "spread_home"] = pd.to_numeric(pd.Series([r[0] for r in res], index=miss), errors="coerce")
    g.loc[miss, "total"] = pd.to_numeric(pd.Series([r[1] for r in res], index=miss), errors="coerce")
    save(data_dir, tables)
    filled = sum(r[0] is not None for r in res)
    log(f"backfilled lines for {filled}/{len(miss)} games")
    return filled


def _safe(fn, arg):
    try:
        return fn(arg)
    except (FetchError, KeyError, ValueError):
        return None
