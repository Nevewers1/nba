"""Daily paper slate: real prices in, ranked value picks out, then settlement.

`make_slate` freezes one picks file per Sydney date before tip and never
overwrites it. Every run also saves an odds snapshot, so the last snapshot
before tip becomes each pick's closing price for closing-line value (CLV).
All picks are paper only: stake is always zero.
"""
from __future__ import annotations

import calendar
import hashlib
import json
import random
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from .espn import Espn
from .features import TARGETS, build
from .ingest import load
from .model import MODEL_VERSION, PropModel, _logit, prob_over, prob_push
from .odds import TheOddsApi, no_vig, norm_name, pair_props

SYDNEY = ZoneInfo("Australia/Sydney")
MIN_EDGE = 0.04
MAX_PICKS = 5
MIN_PRED_MINUTES = 15.0
CREDIT_BUDGET = 12     # Odds API credits for the opening run (one per game-market); 500 a month on the free plan
SAMPLE_CREDITS = 3     # of those, spent on random game-markets the free screen did not shortlist
CLOSE_BUDGET = 3       # credits for a later closing-price run
MONTH_RESERVE = 35     # kept back for retries and unusual slates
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


def odds_api_prices(api: TheOddsApi, events: list[dict], games: list[dict], players: pd.DataFrame,
                    plan: dict[str, set] | None = None) -> pd.DataFrame:
    """Match The Odds API events to ESPN games by team names and start time, players by name.

    `plan` maps game_id -> markets to request; games not in it are skipped (no credits spent).
    """
    by_teams = {(norm_name(g["home_name"]), norm_name(g["away_name"])): g for g in games}
    ids: dict[tuple, str | None] = {}
    for gid, n, pid in zip(players["game_id"], players["player"], players["player_id"]):
        k = (gid, norm_name(n))
        ids[k] = None if k in ids and ids[k] != pid else pid   # two players, one name: match neither
    rows = []
    for ev in events:
        g = by_teams.get((norm_name(ev.get("home_team", "")), norm_name(ev.get("away_team", ""))))
        if not g or (plan is not None and not plan.get(g["game_id"])):
            continue
        gap = abs((pd.Timestamp(ev["commence_time"]) - pd.Timestamp(g["tip_utc"])).total_seconds())
        if gap > 3 * 3600:   # same teams but a different game
            continue
        gid = g["game_id"]
        for r in api.event_props(ev["id"], plan.get(gid) if plan is not None else None):
            pid = ids.get((gid, r["name_key"]))
            if pid:  # unmatched or ambiguous names are skipped, never guessed
                rows.append({"game_id": gid, "player_id": pid, "market": r["market"], "line": r["line"],
                             "over": r["over"], "under": r["under"], "book": r["book"],
                             "price_updated_utc": r["updated_utc"]})
    return pd.DataFrame(rows)


def pretip_only(prices: pd.DataFrame, games: list[dict]) -> pd.DataFrame:
    """Drop any price whose own timestamp is at or after its game's tip."""
    if not len(prices):
        return prices
    tip = prices["game_id"].map({g["game_id"]: pd.Timestamp(g["tip_utc"]) for g in games})
    upd = pd.to_datetime(prices["price_updated_utc"], utc=True, format="ISO8601", errors="coerce")
    return prices[upd.isna() | (upd < tip)].reset_index(drop=True)


def daily_allowance(remaining: int | None, today, cap: int, reserve: int = MONTH_RESERVE) -> int:
    """Credits this slate day may use so the balance lasts to the end of the calendar month."""
    if remaining is None:
        return cap
    days_left = calendar.monthrange(today.year, today.month)[1] - today.day + 1
    return max(0, min(cap, (remaining - reserve) // days_left))


def sample_plan(games: list[dict], taken: dict[str, set], n: int, seed: str,
                markets: tuple[str, ...] = tuple(TARGETS)) -> dict[str, set]:
    """Random game-markets outside the screened shortlist, drawn before any paid price is seen."""
    pool = sorted((g["game_id"], m) for g in games for m in markets if m not in taken.get(g["game_id"], set()))
    plan: dict[str, set] = {}
    for gid, m in random.Random(seed).sample(pool, min(n, len(pool))):
        plan.setdefault(gid, set()).add(m)
    return plan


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
    # whole-number lines can push: the blend splits the non-push mass, and a push returns the stake
    c["p_push"] = [float(prob_push(mu, alpha[m], ln)) for mu, m, ln in zip(c["mu"], c["market"], c["line"])]
    c["p_over"] = (1 - c["p_push"]) / (1 + np.exp(-z))
    p_under = 1 - c["p_push"] - c["p_over"]
    ev_o, ev_u = c["p_over"] * c["over"] + c["p_push"] - 1, p_under * c["under"] + c["p_push"] - 1
    c["side"] = np.where(ev_o >= ev_u, "Over", "Under")
    c["price"] = np.where(c["side"] == "Over", c["over"], c["under"])
    c["p_win"] = np.where(c["side"] == "Over", c["p_over"], p_under)
    c["edge"] = np.maximum(ev_o, ev_u)
    keep = ["game_id", "player_id", "player", "team_id", "market", "line", "side", "price", "over", "under",
            "book", "price_updated_utc", "pred_min", "mu", "p_model", "p_market", "p_win", "p_push", "edge"]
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
               budget: int = CREDIT_BUDGET, screen_edge: float = SCREEN_EDGE,
               close_budget: int = CLOSE_BUDGET, sample_credits: int = SAMPLE_CREDITS) -> dict:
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

    credits, plan_log = None, None
    free = pretip_only(espn_prices(espn, games), games) if source in ("espn", "sportsbet") else pd.DataFrame()
    screen = enrich(candidates(pred, alpha, free, blend)) if len(free) else pd.DataFrame()
    if source == "espn":
        c = screen
    else:
        api = TheOddsApi(markets=markets)
        events = api.events()                # free call; its headers carry the credit balance
        left = api.credits_remaining
        sampled: dict[str, set] = {}
        if source == "oddsapi":
            plan = None                      # every game, every market
        elif frozen is not None:             # closing run: frozen picks first, then watch list, within the cap
            cap = daily_allowance(left, now.astimezone(SYDNEY).date(), close_budget)
            plan = {}
            for p in frozen["picks"] + frozen.get("watchlist", []):
                gid = str(p["game_id"])
                if gid in meta and sum(len(v) for v in plan.values()) < cap and p["market"] not in plan.get(gid, set()):
                    plan.setdefault(gid, set()).add(p["market"])
        else:                                # free DraftKings screen decides where most credits go
            cap = daily_allowance(left, now.astimezone(SYDNEY).date(), budget + close_budget) - close_budget
            cap = max(0, min(budget, cap))
            n_sample = min(sample_credits, cap)
            plan = credit_plan(screen[screen["injury_flag"].isna()], cap - n_sample, screen_edge) if len(screen) else {}
            sampled = sample_plan(games, plan, n_sample, seed=syd)
            plan_log = {"screened": {g: sorted(m) for g, m in plan.items()},
                        "sampled": {g: sorted(m) for g, m in sampled.items()},
                        "sample_seed": syd, "credits_before": left, "credit_cap": cap}
            for g, m in sampled.items():
                plan.setdefault(g, set()).update(m)
        paid = pretip_only(odds_api_prices(api, events, games, pred, plan), games)
        credits = api.credits_remaining
        c = enrich(candidates(pred, alpha, paid, blend)) if len(paid) else pd.DataFrame()
        if len(c):
            c["plan_tier"] = ["sampled" if m in sampled.get(g, set()) else "screened"
                              for g, m in zip(c["game_id"], c["market"])]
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
            "price_status": "FEED_PRICE", "code_commit": _commit(), "credit_plan": plan_log, "games": games, "candidates_priced": int(len(c)),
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


def _commit() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=Path(__file__).parent, capture_output=True,
                              text=True, timeout=5).stdout.strip() or None
    except Exception:
        return None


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
    pg = pg.drop_duplicates(["game_id", "player_id"]).set_index(["game_id", "player_id"])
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
            if k not in pg.index:   # not listed at all: incomplete data, never a grade
                pending.append({"sydney_date": key[0], "player": p["player"], "market": p["market"],
                                "reason": "player missing from stored box score"})
                continue
            r = pg.loc[k]
            actual = float(sum(r[s] for s in TARGETS[p["market"]])) if bool(r["played"]) else None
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
