"""Daily paper slate: real prices in, ranked value picks out, then settlement.

`make_slate` freezes one picks file per Sydney date before tip and never
overwrites it. Every run also saves an odds snapshot, so the last snapshot
before tip becomes each pick's closing price for closing-line value (CLV).
All picks are paper only: stake is always zero.
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from .espn import Espn
from .features import TARGETS, build
from .ingest import load
from .model import MODEL_VERSION, PropModel, _logit, prob_over
from .odds import TheOddsApi, no_vig, norm_name, pair_props

SYDNEY = ZoneInfo("Australia/Sydney")
MIN_EDGE = 0.04
MAX_PICKS = 5
MIN_PRED_MINUTES = 15.0
CREDIT_BUDGET = 12     # Odds API credits per slate run (one per game-market); 500 a month on the free plan
WATCH_SIZE = 5         # near-misses listed below the picks, tracked separately, never counted as picks
WATCH_MIN_EDGE = 0.01
SCREEN_EDGE = 0.015    # a game-market must show at least this edge on free prices to be worth a credit


def _now() -> datetime:
    return datetime.now(timezone.utc)


def espn_prices(espn: Espn, games: list[dict]) -> pd.DataFrame:
    rows = []
    for g in games:
        raw = pd.DataFrame(espn.props(g["game_id"]))
        if not len(raw):
            continue
        p = pair_props(raw)
        p = p.dropna(subset=["line_close", "over_close", "under_close"])
        rows.append(pd.DataFrame({"game_id": p["game_id"], "player_id": p["player_id"], "market": p["market"],
                                  "line": p["line_close"], "over": p["over_close"], "under": p["under_close"],
                                  "book": p["book"], "price_updated_utc": p["updated_utc"]}))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def odds_api_prices(api: TheOddsApi, games: list[dict], players: pd.DataFrame,
                    plan: dict[str, set] | None = None) -> pd.DataFrame:
    """Match The Odds API events to ESPN games by team names, players by normalised name.

    `plan` maps game_id -> markets to request; games not in it are skipped (no credits spent).
    """
    by_teams = {(norm_name(g["home_name"]), norm_name(g["away_name"])): g["game_id"] for g in games}
    ids = {(gid, norm_name(n)): pid for gid, n, pid in zip(players["game_id"], players["player"], players["player_id"])}
    rows = []
    for ev in api.events():
        gid = by_teams.get((norm_name(ev.get("home_team", "")), norm_name(ev.get("away_team", ""))))
        if not gid or (plan is not None and not plan.get(gid)):
            continue
        for r in api.event_props(ev["id"], plan.get(gid) if plan is not None else None):
            pid = ids.get((gid, r["name_key"]))
            if pid:  # unmatched names are skipped, never guessed
                rows.append({"game_id": gid, "player_id": pid, "market": r["market"], "line": r["line"],
                             "over": r["over"], "under": r["under"], "book": r["book"],
                             "price_updated_utc": r["updated_utc"]})
    return pd.DataFrame(rows)


def credit_plan(screen: pd.DataFrame, budget: int, screen_edge: float) -> dict[str, set]:
    """Spend credits only where the free screen shows promise: best (game, market) pairs first."""
    best = screen.groupby(["game_id", "market"])["edge"].max().sort_values(ascending=False)
    plan: dict[str, set] = {}
    for (gid, market), edge in best.items():
        if edge <= screen_edge or sum(len(v) for v in plan.values()) >= budget:
            break
        plan.setdefault(gid, set()).add(market)
    return plan


def forecast_upcoming(tables: dict, upcoming: list[dict], outs: dict) -> tuple[pd.DataFrame, dict]:
    f = build(tables["player_games"], tables["games"], upcoming=pd.DataFrame(upcoming), outs_override=outs)
    model = PropModel().fit(f)
    fut = f[f["is_future"]]
    pred = pd.concat([fut[["game_id", "player_id", "player", "team_id"]], model.predict(fut)], axis=1)
    return pred, model.alpha


def candidates(pred: pd.DataFrame, alpha: dict, prices: pd.DataFrame, blend: dict) -> pd.DataFrame:
    """Model + market probability and expected value for every priced prop."""
    c = prices.merge(pred, on=["game_id", "player_id"])
    c["mu"] = [r[f"mu_{m}"] for m, (_, r) in zip(c["market"], c.iterrows())]
    c["p_model"] = [float(prob_over(mu, alpha[m], ln)) for mu, m, ln in zip(c["mu"], c["market"], c["line"])]
    c["p_market"] = no_vig(c["over"], c["under"])
    z = blend["intercept"] + blend["model"] * _logit(c["p_model"]) + blend["market"] * _logit(c["p_market"])
    c["p_over"] = 1 / (1 + np.exp(-z))
    ev_o, ev_u = c["p_over"] * c["over"] - 1, (1 - c["p_over"]) * c["under"] - 1
    c["side"] = np.where(ev_o >= ev_u, "Over", "Under")
    c["price"] = np.where(c["side"] == "Over", c["over"], c["under"])
    c["p_win"] = np.where(c["side"] == "Over", c["p_over"], 1 - c["p_over"])
    c["edge"] = np.maximum(ev_o, ev_u)
    keep = ["game_id", "player_id", "player", "team_id", "market", "line", "side", "price", "over", "under",
            "book", "price_updated_utc", "pred_min", "mu", "p_model", "p_market", "p_win", "edge"]
    return c[keep].sort_values("edge", ascending=False).reset_index(drop=True)


def choose(c: pd.DataFrame, min_edge: float = MIN_EDGE, max_picks: int = MAX_PICKS) -> pd.DataFrame:
    """Top value props: one per player, projected rotation minutes, edge above the bar."""
    ok = c[(c["edge"] > min_edge) & (c["pred_min"] >= MIN_PRED_MINUTES)]
    return ok.drop_duplicates("player_id").head(max_picks).reset_index(drop=True)


def watchlist(c: pd.DataFrame, picks: pd.DataFrame, min_edge: float = WATCH_MIN_EDGE,
              size: int = WATCH_SIZE) -> pd.DataFrame:
    """Best remaining props below the pick bar: one per player, none already picked."""
    taken = set(picks["player_id"]) if len(picks) else set()
    ok = c[(c["edge"] > min_edge) & (c["pred_min"] >= MIN_PRED_MINUTES) & ~c["player_id"].isin(taken)]
    return ok.drop_duplicates("player_id").head(size).reset_index(drop=True)


def make_slate(data_dir: Path, ledger: Path, model_dir: Path, espn: Espn | None = None,
               source: str = "sportsbet", now: datetime | None = None, min_edge: float = MIN_EDGE,
               sydney_date: str | None = None, markets: tuple[str, ...] | None = None,
               budget: int = CREDIT_BUDGET, screen_edge: float = SCREEN_EDGE) -> dict:
    espn, now = espn or Espn(), now or _now()
    syd = sydney_date or now.astimezone(SYDNEY).date().isoformat()
    day = datetime.strptime(syd, "%Y-%m-%d").date()
    tables = load(data_dir)
    blend = json.loads((Path(model_dir) / "blend.json").read_text())
    boards = [g for d in (day - timedelta(days=1), day) for g in espn.scoreboard(d)]  # US dates spanning the Sydney day
    games = [g for g in {g["game_id"]: g for g in boards}.values()
             if g["state"] == "pre" and pd.Timestamp(g["tip_utc"]) > pd.Timestamp(now)
             and pd.Timestamp(g["tip_utc"]).tz_convert(SYDNEY).date().isoformat() == syd]
    if not games:
        return {"status": "NO_GAMES", "sydney_date": syd}
    inj = espn.injuries()
    outs: dict[str, set] = {}
    for i in inj:
        if i["status"] == "Out" and i["player_id"]:
            outs.setdefault(i["team_id"], set()).add(i["player_id"])
    flagged = {i["player_id"]: i["status"] for i in inj if i["player_id"] and i["status"] != "Out"}

    ledger = Path(ledger)
    path = ledger / "slates" / f"{syd}.json"
    frozen = json.loads(path.read_text()) if path.exists() else None
    pred, alpha = forecast_upcoming(tables, games, outs)
    meta = {g["game_id"]: g for g in games}

    def enrich(c: pd.DataFrame) -> pd.DataFrame:
        c["matchup"] = [f'{meta[g]["away"]} @ {meta[g]["home"]}' for g in c["game_id"]]
        c["tip_utc"] = [meta[g]["tip_utc"] for g in c["game_id"]]
        c["injury_flag"] = [flagged.get(p) for p in c["player_id"]]
        c["captured_utc"] = now.isoformat()
        return c

    credits = None
    free = espn_prices(espn, games) if source in ("espn", "sportsbet") else pd.DataFrame()
    screen = enrich(candidates(pred, alpha, free, blend)) if len(free) else pd.DataFrame()
    if source == "espn":
        c = screen
    else:
        api = TheOddsApi(markets=markets)
        if source == "oddsapi":
            plan = None                      # every game, every market
        elif frozen is not None:             # closing run: re-price only the frozen picks
            plan = {}
            for p in frozen["picks"] + frozen.get("watchlist", []):
                if str(p["game_id"]) in meta:
                    plan.setdefault(str(p["game_id"]), set()).add(p["market"])
        else:                                # free DraftKings screen decides where credits go
            plan = credit_plan(screen[screen["injury_flag"].isna()], budget, screen_edge) if len(screen) else {}
        paid = odds_api_prices(api, games, pred, plan)
        credits = api.credits_remaining
        c = enrich(candidates(pred, alpha, paid, blend)) if len(paid) else pd.DataFrame()
    snap = pd.concat([x for x in (c, screen if source == "sportsbet" else None) if x is not None and len(x)],
                     ignore_index=True) if (len(c) or len(screen)) else pd.DataFrame()
    if not len(snap):
        return {"status": "NO_PRICES", "sydney_date": syd, "games": len(games), "source": source}

    (ledger / "snapshots").mkdir(parents=True, exist_ok=True)
    (ledger / "slates").mkdir(parents=True, exist_ok=True)
    snap.to_csv(ledger / "snapshots" / f"{syd}_{now.strftime('%H%M%S')}Z.csv.gz", index=False)
    if frozen is not None:
        return {"status": "ALREADY_RECORDED", "sydney_date": syd, "snapshot_rows": len(snap), "slate": str(path),
                "odds_api_credits_remaining": credits}
    if source == "sportsbet" and len(c):
        c = c[c["book"].str.lower() == "sportsbet"]
    clean = c[c["injury_flag"].isna()] if len(c) else pd.DataFrame()
    picks = choose(clean, min_edge) if len(clean) else pd.DataFrame()
    watch = watchlist(clean, picks) if len(clean) else pd.DataFrame()
    body = {"sydney_date": syd, "frozen_utc": now.isoformat(), "model_version": MODEL_VERSION,
            "price_source": source, "blend": blend, "min_edge": min_edge, "stake_cents": 0,
            "price_status": "VERIFIED_PRICE", "games": games, "candidates_priced": int(len(c)),
            "screened_free": int(len(screen)),
            "picks": json.loads(picks.to_json(orient="records")) if len(picks) else [],
            "watchlist": json.loads(watch.to_json(orient="records")) if len(watch) else []}
    body["sha256"] = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
    path.write_text(json.dumps(body, indent=2))
    assert json.loads(path.read_text())["sha256"] == body["sha256"]  # read back what was written
    return {"status": "RECORDED", "sydney_date": syd, "picks": body["picks"],
            "watchlist": body["watchlist"], "slate": str(path),
            "candidates_priced": int(len(c)), "screened_free": int(len(screen)),
            "odds_api_credits_remaining": credits}


def grade(side: str, line: float, actual: float | None) -> str:
    if actual is None or (isinstance(actual, float) and np.isnan(actual)):
        return "VOID"
    if actual == line:
        return "PUSH"
    return "WIN" if (actual > line) == (side == "Over") else "LOSS"


def settle(data_dir: Path, ledger: Path) -> dict:
    """Grade frozen picks from stored final box scores and attach closing prices."""
    tables = load(data_dir)
    pg, done = tables["player_games"], set(tables["games"]["game_id"])
    pg = pg[pg["played"] == True].set_index(["game_id", "player_id"])  # noqa: E712
    ledger = Path(ledger)
    out_path = ledger / "results.csv"
    old = pd.read_csv(out_path, dtype={"game_id": str, "player_id": str}) if out_path.exists() else pd.DataFrame()
    have = set(zip(old.get("sydney_date", []), old.get("player_id", []), old.get("market", [])))
    new, pending = [], []
    for path in sorted((ledger / "slates").glob("*.json")):
        slate = json.loads(path.read_text())
        snaps = [pd.read_csv(p, dtype={"game_id": str, "player_id": str})
                 for p in sorted((ledger / "snapshots").glob(f"{slate['sydney_date']}_*.csv.gz"))]
        tiers = [("pick", p) for p in slate["picks"]] + [("watch", p) for p in slate.get("watchlist", [])]
        for tier, p in tiers:
            key = (slate["sydney_date"], str(p["player_id"]), p["market"])
            if key in have:
                continue
            if str(p["game_id"]) not in done:
                pending.append({"sydney_date": key[0], "player": p["player"], "market": p["market"],
                                "reason": "final box score not ingested yet"})
                continue
            k = (str(p["game_id"]), str(p["player_id"]))
            actual = None
            if k in pg.index:
                r = pg.loc[k]
                actual = float(sum(r[s] for s in TARGETS[p["market"]]))
            result = grade(p["side"], p["line"], actual)
            close = _closing(snaps, p)
            profit = {"WIN": p["price"] - 1, "LOSS": -1.0}.get(result, 0.0)
            new.append({"tier": tier, "sydney_date": key[0], "game_id": str(p["game_id"]), "player_id": str(p["player_id"]),
                        "player": p["player"], "market": p["market"], "side": p["side"], "line": p["line"],
                        "price": p["price"], "p_win": p["p_win"], "edge": p["edge"], "actual": actual,
                        "result": result, "paper_units": profit, **close})
    allr = pd.concat([old, pd.DataFrame(new)], ignore_index=True) if new else old
    if new:
        allr.to_csv(out_path, index=False)
    summary = {"settled_now": len(new), "pending": pending, "total_settled": int(len(allr))}
    if len(allr):
        if "tier" not in allr:
            allr["tier"] = "pick"
        for tier in ("pick", "watch"):  # the watch list never counts toward the pick record
            t = allr[allr["tier"].fillna("pick") == tier]
            d = t[t["result"].isin(["WIN", "LOSS"])]
            summary[tier] = {"wins": int((d["result"] == "WIN").sum()), "losses": int((d["result"] == "LOSS").sum()),
                             "paper_units": float(t["paper_units"].sum()),
                             "roi": float(d["paper_units"].mean()) if len(d) else None,
                             "avg_clv": float(t["clv"].mean()) if t["clv"].notna().any() else None,
                             "clv_n": int(t["clv"].notna().sum())}
    return summary


def _closing(snaps: list[pd.DataFrame], pick: dict) -> dict:
    """Last pre-tip snapshot of the same prop. CLV = our price x closing fair win prob - 1."""
    tip = pd.Timestamp(pick["tip_utc"])
    for s in reversed(snaps):
        if pd.Timestamp(s["captured_utc"].iloc[0]) >= tip:
            continue
        m = s[(s["game_id"] == str(pick["game_id"])) & (s["player_id"] == str(pick["player_id"]))
              & (s["market"] == pick["market"]) & (s["book"] == pick["book"])]  # same bookmaker only
        if not len(m):
            continue
        r = m.iloc[0]
        fair_over = float(no_vig(r["over"], r["under"]))
        fair = fair_over if pick["side"] == "Over" else 1 - fair_over
        clv = pick["price"] * fair - 1 if r["line"] == pick["line"] else None
        return {"close_line": float(r["line"]), "close_fair_p": fair, "clv": clv,
                "close_captured_utc": r["captured_utc"]}
    return {"close_line": None, "close_fair_p": None, "clv": None, "close_captured_utc": None}
