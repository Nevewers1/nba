"""Walk-forward backtest against real bookmaker lines and prices.

For each calendar month that has priced props, the model is fitted only on
games before that month, then scored on that month. The market blend for a
month is fitted only on earlier months' out-of-sample predictions. Nothing
in a month's forecasts has seen that month's results.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .features import FEATURES, TARGETS, build
from .ingest import load
from .model import MODEL_VERSION, Blend, PropModel, prob_over
from .odds import no_vig, pair_props

PRICED_BOOKS = ("DraftKings",)   # books whose over/under order has been verified
MIN_BLEND_ROWS = 4000
THRESHOLDS = (0.0, 0.02, 0.04, 0.06, 0.08)
# The stored game spread and total may be closing values, which an opening-price bettor
# could not have seen. The sensitivity run drops every feature derived from them.
GAME_LINE_FEATURES = ("team_spread", "abs_spread", "total", "implied_total")
POLICY_EDGE, POLICY_MAX, POLICY_MIN_MINUTES = 0.04, 5, 15.0


def priced_props(tables: dict) -> pd.DataFrame:
    props = tables["props"]
    pp = pair_props(props[props["book"].isin(PRICED_BOOKS)])
    pp["p_mkt"] = no_vig(pp["over_open"], pp["under_open"])
    return pp


def predictions(tables: dict, log=print, features: list[str] | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Out-of-sample model output for every priced prop, plus per-row stat forecasts."""
    f = build(tables["player_games"], tables["games"])
    pp = priced_props(tables)
    f["month"] = f["tip"].dt.strftime("%Y-%m")
    pm = pp.merge(f[["game_id", "player_id", "month"]], on=["game_id", "player_id"])
    months = sorted(pm["month"].unique())
    stat_rows, prop_rows = [], []
    for month in months:
        start = pd.Timestamp(month + "-01")
        test = f[(f["month"] == month) & (f["n_prior"] >= 3)]
        if not len(test):
            continue
        model = PropModel(features=features).fit(f[f["tip"] < start])
        pred = model.predict(test)
        log(f"{month}: trained on {model.n_train} rows, scored {len(test)}")
        s = pd.concat([test[["game_id", "player_id", "player", "team_id", "tip", "month", "MIN"]], pred], axis=1)
        for m, parts in TARGETS.items():
            s[f"y_{m}"] = test[f"y_{m}"]
            s[f"base_{m}"] = test[[f"{p}_slow" for p in parts]].sum(axis=1)
            s[f"alpha_{m}"] = model.alpha[m]
        stat_rows.append(s)
    stats_df = pd.concat(stat_rows, ignore_index=True)
    for m in TARGETS:
        part = pp[pp["market"] == m].merge(
            stats_df[["game_id", "player_id", "player", "tip", "month", "pred_min", "MIN",
                      f"mu_{m}", f"y_{m}", f"base_{m}", f"alpha_{m}"]]
            .rename(columns={f"mu_{m}": "mu", f"y_{m}": "actual", f"base_{m}": "base", f"alpha_{m}": "alpha"}),
            on=["game_id", "player_id"])
        prop_rows.append(part)
    P = pd.concat(prop_rows, ignore_index=True)
    P["p_model"] = [float(prob_over(mu, a, ln)) for mu, a, ln in zip(P["mu"], P["alpha"], P["line_open"])]
    P["p_model_close"] = [float(prob_over(mu, a, ln)) if ln == ln else np.nan
                          for mu, a, ln in zip(P["mu"], P["alpha"], P["line_close"])]
    P["push"] = P["actual"] == P["line_open"]
    P["over_won"] = (P["actual"] > P["line_open"]).astype(float)
    return P.sort_values("tip").reset_index(drop=True), stats_df


def add_blend(P: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Walk-forward blend. Each month is scored with weights fitted on earlier months only,
    at opening prices (`p_final`), at closing prices (`p_final_close`), and for a
    bookmaker-only recalibration with no model input (`p_book`)."""
    from sklearn.linear_model import LogisticRegression
    from .model import _logit
    P = P.copy()
    for c in ("p_final", "p_final_close", "p_book"):
        P[c] = np.nan
    weights = {}
    for month in sorted(P["month"].unique()):
        past = P[(P["month"] < month) & ~P["push"]]
        if len(past) < MIN_BLEND_ROWS:
            continue
        b = Blend().fit(past["p_model"], past["p_mkt"], past["over_won"])
        idx = P["month"] == month
        P.loc[idx, "p_final"] = b.predict(P.loc[idx, "p_model"], P.loc[idx, "p_mkt"])
        cl = idx & P["p_model_close"].notna() & P["over_close"].notna() & P["under_close"].notna()
        if cl.any():
            P.loc[cl, "p_final_close"] = b.predict(P.loc[cl, "p_model_close"],
                                                   no_vig(P.loc[cl, "over_close"], P.loc[cl, "under_close"]))
        book = LogisticRegression(C=10.0).fit(_logit(past["p_mkt"]).reshape(-1, 1), past["over_won"].astype(int))
        P.loc[idx, "p_book"] = book.predict_proba(_logit(P.loc[idx, "p_mkt"]).reshape(-1, 1))[:, 1]
        weights[month] = b.weights
    return P, weights


def daily_policy(bets: pd.DataFrame, edge: float = POLICY_EDGE, max_picks: int = POLICY_MAX) -> pd.DataFrame:
    """The live rule: per Sydney date, best edges first, one per player, at most five."""
    d = bets[(bets["ev"] > edge) & (bets["pred_min"] >= POLICY_MIN_MINUTES)].copy()
    d["syd"] = d["tip"].dt.tz_localize("UTC").dt.tz_convert("Australia/Sydney").dt.date
    d = d.sort_values(["syd", "ev"], ascending=[True, False]).drop_duplicates(["syd", "player_id"])
    return d.groupby("syd").head(max_picks)


def pick_bets(P: pd.DataFrame, prob_col: str, over_col: str, under_col: str, line_col: str) -> pd.DataFrame:
    """Choose the better side of each prop and its expected value at the given prices."""
    d = P.dropna(subset=[prob_col, over_col, under_col, line_col]).copy()
    ev_o = d[prob_col] * d[over_col] - 1
    ev_u = (1 - d[prob_col]) * d[under_col] - 1
    d["side"] = np.where(ev_o >= ev_u, "Over", "Under")
    d["ev"] = np.maximum(ev_o, ev_u)
    d["price"] = np.where(d["side"] == "Over", d[over_col], d[under_col])
    won = np.where(d["side"] == "Over", d["actual"] > d[line_col], d["actual"] < d[line_col])
    d["profit"] = np.where(d["actual"] == d[line_col], 0.0, np.where(won, d["price"] - 1, -1.0))
    d["won"] = won & (d["actual"] != d[line_col])
    return d


def _roi_ci(d: pd.DataFrame, rng: np.random.Generator, n_boot: int = 1000) -> tuple[float, float]:
    """95% interval for ROI, resampling whole days (results within a day are correlated)."""
    by_day = d.groupby(d["tip"].dt.date)["profit"].agg(["sum", "count"]).to_numpy()
    if len(by_day) < 5:
        return (float("nan"), float("nan"))
    idx = rng.integers(0, len(by_day), size=(n_boot, len(by_day)))
    roi = by_day[idx, 0].sum(axis=1) / by_day[idx, 1].sum(axis=1)
    return float(np.quantile(roi, 0.025)), float(np.quantile(roi, 0.975))


def _bet_table(bets: pd.DataFrame, thresholds=THRESHOLDS) -> list[dict]:
    rng = np.random.default_rng(7)
    out = []
    for t in thresholds:
        d = bets[bets["ev"] > t]
        if not len(d):
            out.append({"min_edge": t, "bets": 0})
            continue
        lo, hi = _roi_ci(d, rng)
        out.append({"min_edge": t, "bets": int(len(d)), "win_rate": float(d["won"].mean()),
                    "avg_price": float(d["price"].mean()), "roi": float(d["profit"].mean()),
                    "roi_lo": lo, "roi_hi": hi, "units": float(d["profit"].sum())})
    return out


def _brier(p, y) -> float:
    return float(np.mean((np.asarray(p) - np.asarray(y)) ** 2))


def _logloss(p, y) -> float:
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    y = np.asarray(y, float)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def summarise(P: pd.DataFrame, stats_df: pd.DataFrame, weights: dict) -> dict:
    out: dict = {"model_version": MODEL_VERSION, "books": list(PRICED_BOOKS),
                 "priced_props": int(len(P)), "first_tip": str(P["tip"].min()), "last_tip": str(P["tip"].max()),
                 "days": int(P["tip"].dt.date.nunique())}
    # 1. side labelling check: do "Over" prices track over results?
    d = P[~P["push"]]
    slope = np.polyfit(d["p_mkt"] - 0.5, d["over_won"], 1)
    out["side_check"] = {"slope": float(slope[0]), "n": int(len(d)),
                         "note": "about 1.0 means the assumed Over side is right; about 0 means unlabeled"}
    # 2. stat accuracy on props rows: model mean vs naive form vs the line itself
    acc = {}
    for m in TARGETS:
        q = P[P["market"] == m]
        if len(q):
            acc[m] = {"n": int(len(q)), "mae_model": float((q["mu"] - q["actual"]).abs().mean()),
                      "mae_recent_form": float((q["base"] - q["actual"]).abs().mean()),
                      "mae_book_line": float((q["line_open"] - q["actual"]).abs().mean())}
    out["stat_accuracy"] = acc
    out["minutes_mae"] = float((stats_df["pred_min"] - stats_df["MIN"]).abs().mean())
    # 3. probability quality where the blend exists (fully out of sample)
    b = P[P["p_final"].notna() & ~P["push"]]
    out["probability_quality"] = {
        "n": int(len(b)),
        "brier": {"coin_flip": 0.25, "model_only": _brier(b["p_model"], b["over_won"]),
                  "market_no_vig": _brier(b["p_mkt"], b["over_won"]), "bookmaker_recalibrated": _brier(b["p_book"], b["over_won"]),
                  "blend": _brier(b["p_final"], b["over_won"])},
        "log_loss": {"coin_flip": float(np.log(2)), "model_only": _logloss(b["p_model"], b["over_won"]),
                     "market_no_vig": _logloss(b["p_mkt"], b["over_won"]), "blend": _logloss(b["p_final"], b["over_won"])}}
    out["blend_weights_latest"] = weights[max(weights)] if weights else None
    # 4. betting at opening prices
    pb = P[P["p_final"].notna()]
    bets = pick_bets(pb, "p_final", "over_open", "under_open", "line_open")
    out["bets_open_blend"] = _bet_table(bets)
    out["bets_open_daily_policy"] = _bet_table(daily_policy(bets), (POLICY_EDGE,))[0]
    out["bets_open_bookmaker_only"] = _bet_table(pick_bets(pb, "p_book", "over_open", "under_open", "line_open"))
    und = pb[~pb["push"]]
    out["blanket_under_roi"] = float(np.where(und["over_won"] == 0, und["under_open"] - 1, -1.0).mean())
    out["bets_open_model_only"] = _bet_table(pick_bets(pb, "p_model", "over_open", "under_open", "line_open"))
    out["bets_open_by_market"] = {m: _bet_table(bets[bets["market"] == m], (0.04,))[0] for m in TARGETS}
    out["bets_open_by_side"] = {s: _bet_table(bets[bets["side"] == s], (0.04,))[0] for s in ("Over", "Under")}
    rng = np.random.default_rng(11)
    every = pd.concat([pick_bets(pb.assign(p=1.0), "p", "over_open", "under_open", "line_open"),
                       pick_bets(pb.assign(p=0.0), "p", "over_open", "under_open", "line_open")])
    out["bet_everything_roi"] = float(every["profit"].mean())
    # 5. closing prices, only where the last price update was before tip
    tip = pb["tip"].dt.tz_localize("UTC")
    pre = pb[(pd.to_datetime(pb["updated_utc"], utc=True) < tip) & pb["line_close"].notna()].copy()
    out["close_subset_props"] = int(len(pre))
    if len(pre) > 200:
        # closing probabilities use each month's own walk-forward weights (no later results)
        cb = pick_bets(pre, "p_final_close", "over_close", "under_close", "line_close")
        out["bets_close_blend"] = _bet_table(cb)
        out["bets_close_daily_policy"] = _bet_table(daily_policy(cb), (POLICY_EDGE,))[0]
        ob = bets[bets["ev"] > 0.04].merge(pre[["game_id", "player_id", "market"]], on=["game_id", "player_id", "market"])
        same = ob[ob["line_close"] == ob["line_open"]]
        fair_close = no_vig(same["over_close"], same["under_close"])
        fair_side = np.where(same["side"] == "Over", fair_close, 1 - fair_close)
        moved = ob[ob["line_close"] != ob["line_open"]]
        fav = np.where(moved["side"] == "Over", moved["line_close"] > moved["line_open"], moved["line_close"] < moved["line_open"])
        out["clv"] = {"bets_with_pretip_close": int(len(ob)),
                      "same_line_n": int(len(same)),
                      "same_line_ev_at_close_fair": float(np.mean(same["price"] * fair_side - 1)) if len(same) else None,
                      "line_moved_n": int(len(moved)),
                      "line_moved_in_our_favour": float(np.mean(fav)) if len(moved) else None}
    out["monthly_open_edge4"] = [
        {"month": m, **_bet_table(g, (0.04,))[0]} for m, g in bets.groupby("month")]
    return out


def run(data_dir: Path, out_dir: Path, log=print) -> dict:
    tables = load(data_dir)
    P, stats_df = predictions(tables, log)
    P, weights = add_blend(P)
    summary = summarise(P, stats_df, weights)
    log("sensitivity run without game spread/total features")
    lean = [c for c in FEATURES if c not in GAME_LINE_FEATURES]
    P2, stats2 = predictions(tables, log, features=lean)
    P2, w2 = add_blend(P2)
    s2 = summarise(P2, stats2, w2)
    keep = ("probability_quality", "blend_weights_latest", "bets_open_blend", "bets_open_daily_policy",
            "bets_open_by_side", "bets_close_blend", "bets_close_daily_policy", "clv", "minutes_mae")
    summary["without_game_lines"] = {k: s2[k] for k in keep if k in s2}
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "backtest_summary.json").write_text(json.dumps(summary, indent=2))
    write_report(summary, out_dir.parent.parent / "docs" / "BACKTEST_REPORT.md")
    P.to_csv(out_dir / "backtest_props.csv.gz", index=False)
    P2.to_csv(out_dir / "backtest_props_no_lines.csv.gz", index=False)
    fit = P[~P["push"]]
    if len(fit) >= MIN_BLEND_ROWS:  # frozen blend for live slates, from all out-of-sample rows
        live = Blend().fit(fit["p_model"], fit["p_mkt"], fit["over_won"]).weights
        live.update({"model_version": MODEL_VERSION, "fitted_through": str(P["tip"].max()), "books": list(PRICED_BOOKS)})
        (out_dir / "blend.json").write_text(json.dumps(live, indent=2))
    return summary


def _md_table(rows: list[dict], label: str = "Min edge") -> str:
    out = f"| {label} | Bets | Win rate | Avg price | ROI | 95% range |\n|---:|---:|---:|---:|---:|---|\n"
    for r in rows:
        if r.get("bets"):
            first = f'{r["min_edge"]:.0%}' if "name" not in r else r["name"]
            out += (f'| {first} | {r["bets"]:,} | {r["win_rate"]:.1%} | {r["avg_price"]:.2f} | '
                    f'{r["roi"]:+.1%} | {r["roi_lo"]:+.1%} to {r["roi_hi"]:+.1%} |\n')
    return out


def write_report(s: dict, path: Path) -> None:
    """Plain-language report; every number is read from the summary."""
    pq, w, lean = s["probability_quality"], s["blend_weights_latest"], s["without_game_lines"]
    acc = "".join(f'| {m} | {a["n"]:,} | {a["mae_model"]:.2f} | {a["mae_recent_form"]:.2f} | {a["mae_book_line"]:.2f} |\n'
                  for m, a in s["stat_accuracy"].items())
    pol = [dict(s["bets_open_daily_policy"], name="With game spread and total"),
           dict(lean["bets_open_daily_policy"], name="Without them")]
    polc = [dict(s.get("bets_close_daily_policy", {}), name="With game spread and total"),
            dict(lean.get("bets_close_daily_policy", {}), name="Without them")]
    under = s["bets_open_by_side"]["Under"]
    over = s["bets_open_by_side"]["Over"]
    clv = s["clv"]
    Path(path).write_text(f"""# Backtest report: {s["model_version"]}

Generated by `python -m nba_edge backtest`. Every figure is read from `data/model/backtest_summary.json`.

## What was tested

- **{s["priced_props"]:,} real DraftKings player props** over {s["days"]} game days, {s["first_tip"][:10]} to {s["last_tip"][:10]}, from ESPN's odds feed.
- Markets: points, rebounds, assists, threes, and the four combinations.
- Walk-forward: each month is forecast by a model fitted only on earlier games, and blended with weights fitted only on earlier months. Bets need the blend, so betting results cover {pq["n"]:,} props from May 2026 on.
- Side-labelling check: slope {s["side_check"]["slope"]:.2f} (1.0 means the feed's first entry is the Over, as assumed). ESPN BET-era odds failed this check and are excluded.

## Stat accuracy (mean absolute error, lower is better)

| Market | Props | Model | Recent form | Bookmaker line |
|---|---:|---:|---:|---:|
{acc}
Minutes projection error: {s["minutes_mae"]:.2f} minutes on average. The bookmaker's line is the better single-number forecast for points and the combination markets.

## Probability quality (out of sample)

| Forecast | Brier |
|---|---:|
| Coin flip | 0.2500 |
| Model alone | {pq["brier"]["model_only"]:.4f} |
| Bookmaker, margin removed | {pq["brier"]["market_no_vig"]:.4f} |
| Bookmaker, recalibrated on earlier months | {pq["brier"]["bookmaker_recalibrated"]:.4f} |
| Blend of model and bookmaker | {pq["brier"]["blend"]:.4f} |

The model alone is overconfident and worse than a coin flip. The blend is slightly better than the bookmaker, including a recalibrated bookmaker. Latest weights: market {w["market"]:.2f}, model {w["model"]:.2f}.

## Paper betting at opening prices (blend)

{_md_table(s["bets_open_blend"])}
Reference points on the same props: betting every side returns {s["bet_everything_roi"]:+.1%}; betting every Under returns {s["blanket_under_roi"]:+.1%}. At the 4% bar the blend chose {under["bets"]:,} Unders ({under["roi"]:+.1%}) and {over["bets"]:,} Overs ({over["roi"]:+.1%}).

The same rule driven by the bookmaker's recalibrated probability alone, with no model:

{_md_table(s["bets_open_bookmaker_only"])}
So the result is not explained by an Under tilt or by recalibrating the bookmaker; the model changes which bets are chosen.

## The live rule: five a day, one per player, 4% bar

{_md_table(pol, "Opening prices")}
{_md_table(polc, "Closing prices")}
## Check: do the game spread and total leak later information?

The stored spread and total may be closing values. Dropping every feature built from them gives, at opening prices:

{_md_table(lean["bets_open_blend"])}
The opening-price result does not depend on those features.

## Closing prices

Only {s["close_subset_props"]:,} props had a last price update before tip. Each month uses its own walk-forward weights.

{_md_table(s.get("bets_close_blend", []))}
Of opening-price bets at the 4% bar with a pre-tip close ({clv["bets_with_pretip_close"]:,}): where the line moved ({clv["line_moved_n"]:,}), it moved our way {clv["line_moved_in_our_favour"]:.0%} of the time; where it did not ({clv["same_line_n"]:,}), our price was worth {clv["same_line_ev_at_close_fair"]:+.1%} against the closing fair probability.

## Reading the result

- At **opening** prices the blend shows an edge that survives removing the game-line features and is not reproduced by the bookmaker-only or blanket-Under baselines. Most ranges still include or touch zero.
- At **closing** prices there is no reliable edge: results are near zero at low bars and negative at high ones.
- Opening prices carry low limits and move quickly, and their capture time is not recorded in the feed. A later bettor, or one using Sportsbet, would not get these prices.
- The edge bars were looked at together on one dataset; treat them as exploratory.
- Absences in the backtest use a strict pregame rule (a teammate who missed the previous game is assumed out).
- Prospective paper slates with closing-line value remain the real test.
""")
