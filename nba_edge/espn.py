"""Read-only client for ESPN's public NBA JSON endpoints.

Three things come from here: schedules/box scores (site API), injuries (site
API) and sportsbook player-prop lines with opening and current odds (core
API). All parsing lives in pure functions so tests run on saved fixtures
without network access.
"""
from __future__ import annotations

import random
import time
from datetime import date
from typing import Any, Callable

SITE = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba"
CORE = "https://sports.core.api.espn.com/v2/sports/basketball/leagues/nba"

# ESPN prop "type" names -> our market codes. Only two-way over/under markets.
MARKETS = {
    "Total Points": "PTS",
    "Total Rebounds": "REB",
    "Total Assists": "AST",
    "Total 3-Point Field Goals": "FG3M",
    "Total Points, Rebounds, and Assists": "PRA",
    "Total Points and Rebounds": "PR",
    "Total Points and Assists": "PA",
    "Total Assists and Rebounds": "RA",
}


class FetchError(RuntimeError):
    pass


class Http:
    """GET JSON with timeout, bounded retries and jittered backoff."""

    def __init__(self, session: Any = None, retries: int = 4, timeout: float = 30.0,
                 sleep: Callable[[float], None] = time.sleep):
        if session is None:
            import requests
            session = requests.Session()
            session.headers["User-Agent"] = "nba-edge-research/5.0"
        self.session, self.retries, self.timeout, self.sleep = session, retries, timeout, sleep
        self.last_headers: dict = {}

    def get(self, url: str, headers: dict | None = None, **params: Any) -> dict:
        last = ""
        for attempt in range(self.retries):
            try:
                r = self.session.get(url, params=params, headers=headers, timeout=self.timeout)
                if r.status_code == 404:
                    return {"_not_found": True}
                if r.status_code in (401, 403, 422):  # bad key or request: retrying cannot help
                    raise FetchError(f"{url}: HTTP {r.status_code} {r.text[:200]}")
                if r.status_code == 200:
                    self.last_headers = dict(r.headers)
                    return r.json()
                last = f"HTTP {r.status_code}"
            except FetchError:
                raise
            except Exception as exc:  # network errors are retried, then surfaced
                last = repr(exc)
            self.sleep(min(20.0, 1.5 ** attempt + random.random()))
        raise FetchError(f"{url} failed after {self.retries} tries: {last}")


def _f(x: Any) -> float | None:
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def parse_scoreboard(payload: dict) -> list[dict]:
    out = []
    for e in payload.get("events", []):
        c = e["competitions"][0]
        teams = {t["homeAway"]: t for t in c["competitors"]}
        if "home" not in teams or "away" not in teams:
            continue
        odds = (c.get("odds") or [{}])[0] or {}
        st = e["status"]["type"]
        out.append({
            "game_id": str(e["id"]),
            "tip_utc": e["date"],
            "season": int(e["season"]["year"]),
            "season_type": int(e["season"]["type"]),
            "state": st.get("state"),            # pre / in / post
            "completed": bool(st.get("completed")),
            "status": st.get("name"),
            "home_id": str(teams["home"]["team"]["id"]),
            "away_id": str(teams["away"]["team"]["id"]),
            "home": teams["home"]["team"].get("abbreviation"),
            "away": teams["away"]["team"].get("abbreviation"),
            "home_name": teams["home"]["team"].get("displayName"),
            "away_name": teams["away"]["team"].get("displayName"),
            "spread_home": _f(odds.get("spread")),   # negative = home favoured
            "total": _f(odds.get("overUnder")),
        })
    return out


def _split(v: str) -> tuple[float, float]:
    a, _, b = str(v).partition("-")
    return float(a or 0), float(b or 0)


def parse_summary(payload: dict) -> tuple[dict, list[dict]]:
    """Return (game facts, one row per rostered player) from a game summary."""
    comp = payload["header"]["competitions"][0]
    teams = {t["homeAway"]: t for t in comp["competitors"]}
    pick = (payload.get("pickcenter") or [{}])[0] or {}
    st = comp["status"]
    game = {
        "game_id": str(payload["header"]["id"]),
        "tip_utc": comp["date"],
        "season": int(payload["header"]["season"]["year"]),
        "season_type": int(payload["header"]["season"]["type"]),
        "completed": bool(st["type"].get("completed")),
        "periods": int(st.get("period") or 0),
        "home_id": str(teams["home"]["team"]["id"]),
        "away_id": str(teams["away"]["team"]["id"]),
        "home": teams["home"]["team"].get("abbreviation"),
        "away": teams["away"]["team"].get("abbreviation"),
        "home_score": _f(teams["home"].get("score")),
        "away_score": _f(teams["away"].get("score")),
        "spread_home": _f(pick.get("spread")),
        "total": _f(pick.get("overUnder")),
    }
    rows = []
    for side in payload.get("boxscore", {}).get("players", []):
        team_id = str(side["team"]["id"])
        for block in side.get("statistics", []):
            keys = block.get("keys", [])
            for a in block.get("athletes", []):
                ath = a["athlete"]
                row = {
                    "game_id": game["game_id"], "team_id": team_id,
                    "player_id": str(ath["id"]), "player": ath.get("displayName"),
                    "pos": (ath.get("position") or {}).get("abbreviation"),
                    "starter": bool(a.get("starter")),
                    "played": bool(a.get("stats")) and not a.get("didNotPlay"),
                    "MIN": 0.0, "PTS": 0.0, "REB": 0.0, "AST": 0.0, "FGA": 0.0, "FGM": 0.0,
                    "FG3A": 0.0, "FG3M": 0.0, "FTA": 0.0, "FTM": 0.0, "OREB": 0.0,
                    "TOV": 0.0, "STL": 0.0, "BLK": 0.0,
                }
                if row["played"]:
                    s = dict(zip(keys, a["stats"]))
                    try:
                        row["MIN"] = float(s.get("minutes") or 0)
                        row["PTS"] = float(s.get("points") or 0)
                        row["REB"] = float(s.get("rebounds") or 0)
                        row["AST"] = float(s.get("assists") or 0)
                        row["OREB"] = float(s.get("offensiveRebounds") or 0)
                        row["TOV"] = float(s.get("turnovers") or 0)
                        row["STL"] = float(s.get("steals") or 0)
                        row["BLK"] = float(s.get("blocks") or 0)
                        row["FGM"], row["FGA"] = _split(s.get("fieldGoalsMade-fieldGoalsAttempted", "0-0"))
                        row["FG3M"], row["FG3A"] = _split(s.get("threePointFieldGoalsMade-threePointFieldGoalsAttempted", "0-0"))
                        row["FTM"], row["FTA"] = _split(s.get("freeThrowsMade-freeThrowsAttempted", "0-0"))
                    except ValueError:
                        row["played"] = False
                    if row["MIN"] <= 0:
                        row["played"] = False
                rows.append(row)
    return game, rows


def parse_props(items: list[dict], game_id: str, book: str) -> list[dict]:
    """Normalise prop items. ESPN lists the two sides of each over/under as
    consecutive entries with no side label; `pair_idx` keeps their order
    (0 then 1) and `odds.label_sides` assigns Over/Under afterwards."""
    out, seen = [], {}
    for it in items:
        market = MARKETS.get(it.get("type", {}).get("name"))
        if not market or "athlete" not in it:
            continue
        pid = it["athlete"]["$ref"].split("/athletes/")[1].split("?")[0]
        o = it.get("odds", {})
        k = (pid, market)
        idx = seen.get(k, 0)
        seen[k] = idx + 1
        out.append({
            "game_id": str(game_id), "book": book, "player_id": pid, "market": market,
            "pair_idx": idx,
            "line_open": _f(o.get("total", {}).get("open")),
            "line_cur": _f(o.get("total", {}).get("value")),
            "dec_open": _f(o.get("decimal", {}).get("open")),
            "dec_cur": _f(o.get("decimal", {}).get("value")),
            "updated_utc": it.get("lastUpdated"),
        })
    return out


class Espn:
    def __init__(self, http: Http | None = None):
        self.http = http or Http()

    def scoreboard(self, day: date) -> list[dict]:
        return parse_scoreboard(self.http.get(f"{SITE}/scoreboard", dates=day.strftime("%Y%m%d"), limit=100))

    def summary(self, game_id: str) -> tuple[dict, list[dict]]:
        return parse_summary(self.http.get(f"{SITE}/summary", event=game_id))

    def props(self, game_id: str) -> list[dict]:
        base = f"{CORE}/events/{game_id}/competitions/{game_id}/odds"
        listing = self.http.get(base, limit=50)
        rows: list[dict] = []
        for prov in listing.get("items", []):
            if "propBets" not in prov:
                continue
            pid, name = prov["provider"]["id"], prov["provider"]["name"]
            items, page = [], 1
            while True:
                p = self.http.get(f"{base}/{pid}/propBets", limit=1000, page=page)
                items += p.get("items", [])
                if page >= int(p.get("pageCount") or 1):
                    break
                page += 1
            rows += parse_props(items, game_id, name)
            if rows:
                break  # one bookmaker per game
        return rows

    def game_line(self, game_id: str) -> tuple[float | None, float | None]:
        """(home spread, total) from the core odds listing; fills games whose summary lacks them."""
        listing = self.http.get(f"{CORE}/events/{game_id}/competitions/{game_id}/odds", limit=50)
        for prov in listing.get("items", []):
            if prov.get("spread") is not None and prov.get("overUnder") is not None:
                return _f(prov["spread"]), _f(prov["overUnder"])
        return None, None

    def injuries(self) -> list[dict]:
        out = []
        for team in self.http.get(f"{SITE}/injuries").get("injuries", []):
            for inj in team.get("injuries", []):
                ath = inj.get("athlete", {})
                pid = None
                for link in ath.get("links", []):
                    if "/id/" in link.get("href", ""):
                        pid = link["href"].split("/id/")[1].split("/")[0]
                        break
                out.append({"team_id": str(team.get("id")), "player_id": pid,
                            "player": ath.get("displayName"), "status": inj.get("status"),
                            "date": inj.get("date"), "comment": inj.get("shortComment")})
        return out
