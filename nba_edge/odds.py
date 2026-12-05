"""Bookmaker prices: pairing sides, removing the margin, and The Odds API.

Two sources produce the same shape (one row per game/player/market with an
over and an under price): ESPN's sportsbook feed (no key; see espn.py) and
The Odds API (key required; carries Australian books including Sportsbet).
"""
from __future__ import annotations

import os
import re
import unicodedata

import numpy as np
import pandas as pd

from .espn import Http

# In ESPN's feed the first entry of each two-way pair is the Over. This is not
# labelled by ESPN; it was established empirically (see backtest report,
# "side labelling check") and is re-verified on every backtest run.
FIRST_IS_OVER = True

ODDS_API = "https://api.the-odds-api.com/v4/sports/basketball_nba"
ODDS_API_MARKETS = {
    "player_points": "PTS", "player_rebounds": "REB", "player_assists": "AST",
    "player_threes": "FG3M", "player_points_rebounds_assists": "PRA",
    "player_points_rebounds": "PR", "player_points_assists": "PA",
    "player_rebounds_assists": "RA",
}


def no_vig(over_dec, under_dec) -> np.ndarray:
    """Fair P(over) after removing the bookmaker margin proportionally."""
    o, u = 1.0 / np.asarray(over_dec, float), 1.0 / np.asarray(under_dec, float)
    return o / (o + u)


def pair_props(props: pd.DataFrame, first_is_over: bool = FIRST_IS_OVER) -> pd.DataFrame:
    """Collapse ESPN's entries into one over/under row per game/player/market.

    The feed mixes the main two-way line (two entries sharing one line) with
    one-sided alternate "N+" ladders. Only lines listed exactly twice are
    two-way markets; if several qualify, the most evenly priced one is kept.
    """
    keys = ["game_id", "player_id", "market"]
    p = props.dropna(subset=["line_open", "dec_open"]).sort_values(keys + ["pair_idx"])
    lk = keys + ["line_open"]
    p = p[p.groupby(lk)["pair_idx"].transform("count") == 2].copy()
    p["side"] = p.groupby(lk).cumcount()
    a = p[p["side"] == 0].set_index(lk)
    b = p[p["side"] == 1].set_index(lk)
    over, under = (a, b) if first_is_over else (b, a)
    out = pd.DataFrame({
        "book": over["book"], "line_close": over["line_cur"],
        "over_open": over["dec_open"], "under_open": under["dec_open"],
        "over_close": over["dec_cur"], "under_close": under["dec_cur"],
        "close_line_under": under["line_cur"], "updated_utc": over["updated_utc"],
    }).reset_index()
    out = out[(out["over_open"] > 1.0) & (out["under_open"] > 1.0)]
    out["_skew"] = np.abs(no_vig(out["over_open"], out["under_open"]) - 0.5)
    out = out.sort_values("_skew").drop_duplicates(keys, keep="first").drop(columns="_skew")
    bad_close = (out["close_line_under"] != out["line_close"]) | out["over_close"].isna() | out["under_close"].isna()
    out.loc[bad_close, ["line_close", "over_close", "under_close"]] = np.nan
    return out.drop(columns="close_line_under").sort_values(keys).reset_index(drop=True)


def norm_name(name: str) -> str:
    s = unicodedata.normalize("NFKD", name or "").encode("ascii", "ignore").decode().lower()
    s = re.sub(r"\b(jr|sr|ii|iii|iv)\b", "", s)
    return re.sub(r"[^a-z]", "", s)


def parse_odds_api_event(payload: dict, prefer: tuple[str, ...] = ("sportsbet",)) -> list[dict]:
    """One row per player/market/line from the preferred bookmaker that has it."""
    books = {b["key"]: b for b in payload.get("bookmakers", [])}
    order = [k for k in prefer if k in books] + [k for k in books if k not in prefer]
    rows: dict[tuple, dict] = {}
    for key in order:
        for mk in books[key].get("markets", []):
            market = ODDS_API_MARKETS.get(mk.get("key"))
            if not market:
                continue
            sides: dict[tuple, dict] = {}
            for o in mk.get("outcomes", []):
                if o.get("point") is None or o.get("name") not in ("Over", "Under"):
                    continue
                sides.setdefault((o.get("description"), float(o["point"])), {})[o["name"]] = float(o["price"])
            for (player, line), s in sides.items():
                k = (norm_name(player), market)
                if "Over" in s and "Under" in s and k not in rows:
                    rows[k] = {"player": player, "name_key": k[0], "market": market, "line": line,
                               "over": s["Over"], "under": s["Under"], "book": books[key].get("title", key),
                               "updated_utc": mk.get("last_update")}
    return list(rows.values())


class TheOddsApi:
    """Licensed odds feed (free signup at the-odds-api.com).

    The key is sent in the `x-api-key` header. Set ODDS_API_KEY, or leave it
    unset in a cloud environment that injects the saved key into requests.
    """

    def __init__(self, api_key: str | None = None, http: Http | None = None,
                 regions: str = "au", prefer: tuple[str, ...] = ("sportsbet",),
                 markets: tuple[str, ...] | None = None):
        self.key = api_key or os.environ.get("ODDS_API_KEY") or "proxy-injected"
        self.http, self.regions, self.prefer = http or Http(), regions, prefer
        # each market costs one API credit per game, so fewer markets stretch a free plan
        self.market_keys = [k for k, v in ODDS_API_MARKETS.items() if markets is None or v in markets]

    def events(self) -> list[dict]:
        r = self.http.get(f"{ODDS_API}/events", headers={"x-api-key": self.key})
        return r if isinstance(r, list) else []

    def event_props(self, event_id: str, markets: set[str] | None = None) -> list[dict]:
        """Props for one game. Costs one credit per market requested."""
        keys = [k for k in self.market_keys if markets is None or ODDS_API_MARKETS[k] in markets]
        payload = self.http.get(f"{ODDS_API}/events/{event_id}/odds", headers={"x-api-key": self.key},
                                regions=self.regions, markets=",".join(keys), oddsFormat="decimal")
        return parse_odds_api_event(payload, self.prefer)

    @property
    def credits_remaining(self) -> int | None:
        v = {k.lower(): x for k, x in self.http.last_headers.items()}.get("x-requests-remaining")
        return int(float(v)) if v is not None else None
