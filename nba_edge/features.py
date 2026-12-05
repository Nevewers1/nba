"""Leak-free pregame features.

Every feature for a game is computed only from games that tipped earlier.
Upcoming games are handled by appending placeholder rows (stats NaN) to the
same pipeline, so backtest and live features come from identical code.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

BASE = ["MIN", "PTS", "REB", "AST", "FG3M", "FGA", "FG3A", "FTA"]
TARGETS = {"PTS": ["PTS"], "REB": ["REB"], "AST": ["AST"], "FG3M": ["FG3M"],
           "PRA": ["PTS", "REB", "AST"], "PR": ["PTS", "REB"],
           "PA": ["PTS", "AST"], "RA": ["REB", "AST"]}
FAST, SLOW, TEAM_HL = 3, 12, 10
NEW_ABSENCE_GAMES = 5      # an absence this recent is not yet reflected in teammates' form
ROTATION_MIN = 10.0
STALE_GAMES = 15


def _team_games(pg: pd.DataFrame, games: pd.DataFrame) -> pd.DataFrame:
    """One row per (game, team) with pregame rolling team/opponent context."""
    played = pg[pg["played"] == True]  # noqa: E712
    tot = played.groupby(["game_id", "team_id"])[["PTS", "REB", "AST", "FG3M", "FGA", "FTA", "OREB", "TOV"]].sum()
    tot["POSS"] = tot["FGA"] + 0.44 * tot["FTA"] - tot["OREB"] + tot["TOV"]
    tot = tot.reset_index()
    sides = []
    for me, opp, sign in (("home", "away", 1.0), ("away", "home", -1.0)):
        s = games[["game_id", "tip", "season", f"{me}_id", f"{opp}_id", "spread_home", "total"]].copy()
        s.columns = ["game_id", "tip", "season", "team_id", "opp_id", "spread_home", "total"]
        s["home"] = 1.0 if me == "home" else 0.0
        s["team_spread"] = s.pop("spread_home") * sign
        sides.append(s)
    tg = pd.concat(sides, ignore_index=True)
    tg = tg.merge(tot, on=["game_id", "team_id"], how="left")
    opp = tot.rename(columns={c: f"opp_{c}" for c in tot.columns if c not in ("game_id",)})
    tg = tg.merge(opp.rename(columns={"opp_team_id": "opp_id"}), on=["game_id", "opp_id"], how="left")
    tg = tg.sort_values(["tip", "game_id"]).reset_index(drop=True)
    tg["team_game_no"] = tg.groupby("team_id").cumcount()
    g = tg.groupby("team_id", sort=False)
    for c in ("POSS", "PTS", "opp_PTS", "opp_REB", "opp_AST", "opp_FG3M", "opp_POSS"):
        tg[f"t_{c}"] = g[c].transform(lambda x: x.shift(1).ewm(halflife=TEAM_HL, min_periods=3).mean())
    tg["implied_total"] = tg["total"] / 2 - tg["team_spread"] / 2
    # what the opponent usually allows (the opponent's own pregame row)
    o = tg[["game_id", "team_id", "t_opp_PTS", "t_opp_REB", "t_opp_AST", "t_opp_FG3M", "t_POSS"]].copy()
    o.columns = ["game_id", "opp_id", "o_allow_PTS", "o_allow_REB", "o_allow_AST", "o_allow_FG3M", "o_POSS"]
    return tg.merge(o, on=["game_id", "opp_id"], how="left")


def _absences(rows: pd.DataFrame, tg: pd.DataFrame, outs_override: dict | None) -> tuple[pd.DataFrame, dict]:
    """Production vacated by teammates assumed out, known before tip.

    Historical games: a rotation player who missed the team's previous game is
    assumed out (never uses who actually sat tonight). Upcoming games: the
    injury report (`outs_override`) decides instead.
    """
    rows = rows.sort_values("tip")
    nxt_other = {}
    for pid, grp in rows[rows["played"] == True].groupby("player_id"):  # noqa: E712
        tips, teams = grp["tip"].to_numpy(), grp["team_id"].to_numpy()
        change = [np.datetime64("2262-01-01")] * len(grp)
        nxt = np.datetime64("2262-01-01")
        for i in range(len(grp) - 1, -1, -1):
            change[i] = nxt
            if i > 0 and teams[i - 1] != teams[i]:
                nxt = tips[i]
        nxt_other[pid] = dict(zip(grp["game_id"], change))
    by_game = {k: v for k, v in rows[rows["played"] == True].groupby(["team_id", "game_id"])}  # noqa: E712
    recs, own, rosters = [], {}, {}
    for team, seq in tg.groupby("team_id", sort=False):
        state: dict[str, dict] = {}
        for k, (gid, tip, future) in enumerate(zip(seq["game_id"], seq["tip"], seq["is_future"])):
            live = {p: s for p, s in state.items()
                    if k - 1 - s["k"] <= STALE_GAMES and tip < s["leaves"] and s["min"] >= ROTATION_MIN}
            if future and outs_override is not None:
                named = outs_override.get(team, set())
                out = {p: s for p, s in live.items() if p in named}
                rosters[(gid, team)] = [p for p, s in state.items()
                                        if p not in named and k - 1 - s["k"] < NEW_ABSENCE_GAMES and tip < s["leaves"]]
            else:
                out = {p: s for p, s in live.items() if k - 1 - s["k"] >= 1}
                if future:
                    rosters[(gid, team)] = [p for p, s in state.items()
                                            if k - 1 - s["k"] < 1 and tip < s["leaves"]]
            new = {p: s for p, s in out.items() if k - 1 - s["k"] < NEW_ABSENCE_GAMES}
            recs.append({"game_id": gid, "team_id": team,
                         "out_min": sum(s["min"] for s in new.values()),
                         "out_pts": sum(s["pts"] for s in new.values()),
                         "out_reb": sum(s["reb"] for s in new.values()),
                         "out_ast": sum(s["ast"] for s in new.values()),
                         "out_min_old": sum(s["min"] for p, s in out.items() if p not in new)})
            own[(gid, team)] = new
            g = by_game.get((team, gid))
            if g is not None:
                for p, m, pt, rb, a in zip(g["player_id"], g["post_MIN"], g["post_PTS"], g["post_REB"], g["post_AST"]):
                    state[p] = {"k": k, "min": m, "pts": pt, "reb": rb, "ast": a,
                                "leaves": nxt_other[p].get(gid, np.datetime64("2262-01-01"))}
    return pd.DataFrame(recs), {"own": own, "rosters": rosters}


def build(pg: pd.DataFrame, games: pd.DataFrame, upcoming: pd.DataFrame | None = None,
          outs_override: dict | None = None) -> pd.DataFrame:
    """Return one feature row per player-game played (plus upcoming rows)."""
    games = games.copy()
    games["is_future"] = False
    if upcoming is not None and len(upcoming):
        up = upcoming.copy()
        up["is_future"] = True
        games = pd.concat([games, up[[c for c in up.columns if c in games.columns]]], ignore_index=True)
    games["tip"] = pd.to_datetime(games["tip_utc"], utc=True, format="ISO8601").dt.tz_localize(None)
    games = games.drop_duplicates("game_id", keep="first")

    rows = pg[pg["played"] == True].copy()  # noqa: E712
    rows = rows.merge(games[["game_id", "tip", "season", "is_future"]], on="game_id")
    rows = rows.sort_values(["tip", "game_id"]).reset_index(drop=True)
    g = rows.groupby("player_id", sort=False)
    for c in ("MIN", "PTS", "REB", "AST"):  # form *after* each game, for the absence ledger
        rows[f"post_{c}"] = g[c].transform(lambda x: x.ewm(halflife=SLOW).mean())

    tg = _team_games(rows, games)
    tg = tg.merge(games[["game_id", "is_future"]], on="game_id")
    absn, extra = _absences(rows, tg, outs_override)

    # placeholder rows for upcoming games: expected active roster, stats unknown
    if extra["rosters"]:
        last = rows.groupby("player_id").tail(1).set_index("player_id")
        ph = [{"game_id": gid, "team_id": team, "player_id": p, "player": last.at[p, "player"],
               "pos": last.at[p, "pos"], "played": True}
              for (gid, team), plist in extra["rosters"].items() for p in plist]
        ph = pd.DataFrame(ph).merge(games[["game_id", "tip", "season", "is_future"]], on="game_id")
        rows = pd.concat([rows, ph], ignore_index=True).sort_values(["tip", "game_id"]).reset_index(drop=True)

    g = rows.groupby("player_id", sort=False)
    f = rows[["game_id", "team_id", "player_id", "player", "pos", "tip", "season", "is_future"] + BASE].copy()
    for c in BASE:
        f[f"{c}_fast"] = g[c].transform(lambda x: x.shift(1).ewm(halflife=FAST).mean())
        f[f"{c}_slow"] = g[c].transform(lambda x: x.shift(1).ewm(halflife=SLOW).mean())
    f["MIN_last"] = g["MIN"].shift(1)
    f["MIN_sd"] = g["MIN"].transform(lambda x: x.shift(1).ewm(halflife=SLOW, min_periods=3).std())
    f["n_prior"] = g.cumcount()
    f["start_fast"] = g["starter"].transform(lambda x: x.astype(float).shift(1).ewm(halflife=FAST).mean())
    f["rest_days"] = ((rows["tip"] - g["tip"].shift(1)).dt.total_seconds() / 86400).clip(upper=10)
    for c in ("PTS", "REB", "AST", "FG3M", "FGA"):
        f[f"{c}_rate"] = f[f"{c}_slow"] / f["MIN_slow"].clip(lower=1)
    f["is_guard"] = f["pos"].isin(["G", "PG", "SG"]).astype(float)
    f["is_big"] = f["pos"].isin(["C", "PF"]).astype(float)

    ctx = ["game_id", "team_id", "home", "team_spread", "total", "implied_total", "team_game_no",
           "t_POSS", "t_PTS", "o_allow_PTS", "o_allow_REB", "o_allow_AST", "o_allow_FG3M", "o_POSS"]
    f = f.merge(tg[ctx], on=["game_id", "team_id"], how="left").merge(absn, on=["game_id", "team_id"], how="left")
    prev_no = f.groupby(["player_id", "team_id"])["team_game_no"].shift(1)
    f["missed"] = (f["team_game_no"] - prev_no - 1).clip(lower=0, upper=20)
    # a player never counts himself as an absent teammate
    own = extra["own"]
    for i, (gid, team, pid) in enumerate(zip(f["game_id"], f["team_id"], f["player_id"])):
        s = own.get((gid, team), {}).get(pid)
        if s:
            f.iat[i, f.columns.get_loc("out_min")] -= s["min"]
            f.iat[i, f.columns.get_loc("out_pts")] -= s["pts"]
            f.iat[i, f.columns.get_loc("out_reb")] -= s["reb"]
            f.iat[i, f.columns.get_loc("out_ast")] -= s["ast"]
    f["abs_spread"] = f["team_spread"].abs()
    for m, parts in TARGETS.items():
        f[f"y_{m}"] = f[parts].sum(axis=1, min_count=len(parts))
    return f


FEATURES = ([f"{c}_fast" for c in BASE] + [f"{c}_slow" for c in BASE]
            + ["MIN_last", "MIN_sd", "n_prior", "start_fast", "rest_days", "missed",
               "PTS_rate", "REB_rate", "AST_rate", "FG3M_rate", "FGA_rate", "is_guard", "is_big",
               "home", "team_spread", "abs_spread", "total", "implied_total",
               "t_POSS", "t_PTS", "o_allow_PTS", "o_allow_REB", "o_allow_AST", "o_allow_FG3M", "o_POSS",
               "out_min", "out_pts", "out_reb", "out_ast", "out_min_old"])
