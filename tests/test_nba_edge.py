"""Network-free tests on small synthetic fixtures."""
import numpy as np
import pandas as pd
import pytest
from scipy import stats

from nba_edge.backtest import pick_bets
from nba_edge.espn import parse_props, parse_summary
from nba_edge.features import FEATURES, build
from nba_edge.model import Blend, fit_alpha, prob_over
from nba_edge.odds import no_vig, norm_name, pair_props, parse_odds_api_event
from nba_edge.slate import choose, grade


def _prop(pid, name, line, dec, open_dec=None):
    return {"athlete": {"$ref": f"http://x/athletes/{pid}?lang=en"}, "type": {"name": name},
            "odds": {"total": {"value": str(line), "open": str(line)},
                     "decimal": {"value": str(dec), "open": str(open_dec or dec)}},
            "lastUpdated": "2026-12-05T01:00Z"}


def test_props_pair_only_two_way_lines_and_ignore_ladders():
    items = [_prop(7, "Total Points", 9.5, 1.05), _prop(7, "Total Points", 17.5, 1.92),
             _prop(7, "Total Points", 17.5, 1.84), _prop(7, "Total Points", 24.5, 4.0),
             _prop(7, "First Basket", 0.5, 9.0)]
    rows = pd.DataFrame(parse_props(items, "g1", "DraftKings"))
    assert len(rows) == 4 and set(rows["market"]) == {"PTS"}
    p = pair_props(rows)
    assert len(p) == 1
    r = p.iloc[0]
    assert (r["line_open"], r["over_open"], r["under_open"]) == (17.5, 1.92, 1.84)


def test_no_vig_removes_margin():
    assert no_vig(1.91, 1.91) == pytest.approx(0.5)
    p = float(no_vig(1.80, 2.05))
    assert 0.5 < p < 1 / 1.80


def test_summary_parses_played_and_dnp():
    payload = {"header": {"id": "g1", "season": {"year": 2027, "type": 2}, "competitions": [{
        "date": "2026-12-04T00:30Z", "status": {"period": 4, "type": {"completed": True}},
        "competitors": [{"homeAway": "home", "team": {"id": "1", "abbreviation": "AAA"}, "score": "100"},
                        {"homeAway": "away", "team": {"id": "2", "abbreviation": "BBB"}, "score": "90"}]}]},
        "pickcenter": [{"spread": -4.5, "overUnder": 220.5}],
        "boxscore": {"players": [{"team": {"id": "1"}, "statistics": [{
            "keys": ["minutes", "points", "fieldGoalsMade-fieldGoalsAttempted",
                     "threePointFieldGoalsMade-threePointFieldGoalsAttempted",
                     "freeThrowsMade-freeThrowsAttempted", "rebounds", "assists"],
            "athletes": [
                {"athlete": {"id": "10", "displayName": "A One"}, "starter": True, "didNotPlay": False,
                 "stats": ["30", "21", "8-15", "2-5", "3-4", "7", "4"]},
                {"athlete": {"id": "11", "displayName": "A Two"}, "starter": False, "didNotPlay": True, "stats": []}]}]}]}}
    game, rows = parse_summary(payload)
    assert game["spread_home"] == -4.5 and game["home_id"] == "1"
    a, b = rows
    assert a["played"] and (a["PTS"], a["FGA"], a["FG3M"], a["FTA"], a["REB"]) == (21, 15, 2, 4, 7)
    assert not b["played"] and b["MIN"] == 0


def test_prob_over_matches_poisson_and_dispersion_widens_tails():
    assert float(prob_over(10.0, 0.0, 9.5)) == pytest.approx(stats.poisson.sf(9, 10.0))
    assert float(prob_over(10.0, 0.3, 19.5)) > float(prob_over(10.0, 0.0, 19.5))


def test_fit_alpha_recovers_dispersion():
    rng = np.random.default_rng(0)
    mu = rng.uniform(5, 25, 20000)
    n = 1 / 0.15
    y = rng.negative_binomial(n, n / (n + mu))
    assert fit_alpha(y, mu) == pytest.approx(0.15, abs=0.02)


def _league(seed=1, n_games=40):
    rng = np.random.default_rng(seed)
    teams = ["1", "2", "3", "4"]
    games, rows = [], []
    for g in range(n_games):
        h, a = rng.choice(teams, 2, replace=False)
        gid = f"g{g:03d}"
        games.append({"game_id": gid, "tip_utc": (pd.Timestamp("2026-10-20T00:00Z") + pd.Timedelta(days=g)).isoformat(),
                      "season": 2027, "season_type": 2, "home_id": h, "away_id": a,
                      "spread_home": float(rng.integers(-8, 8)), "total": 220.0})
        for t in (h, a):
            for k in range(8):
                played = rng.random() > 0.1
                m = float(rng.integers(12, 36)) if played else 0.0
                rows.append({"game_id": gid, "team_id": t, "player_id": f"{t}-{k}", "player": f"P{t}{k}", "pos": "G",
                             "starter": k < 5, "played": played, "MIN": m,
                             **{c: float(rng.poisson(m / 3)) if played else 0.0
                                for c in ("PTS", "REB", "AST", "FGA", "FGM", "FG3A", "FG3M", "FTA", "FTM", "OREB", "TOV", "STL", "BLK")}})
    return pd.DataFrame(rows), pd.DataFrame(games)


def test_features_never_use_the_game_being_predicted():
    pg, games = _league()
    base = build(pg, games)
    last = games["game_id"].iloc[-1]
    changed = pg.copy()
    for c in ("PTS", "REB", "AST", "MIN", "FGA", "FTA", "FG3M"):
        changed.loc[changed["game_id"] == last, c] += 50
    again = build(changed, games)
    a = base[base["game_id"] == last].sort_values("player_id")[FEATURES].to_numpy(float)
    b = again[again["game_id"] == last].sort_values("player_id")[FEATURES].to_numpy(float)
    assert len(a) and np.allclose(a, b, equal_nan=True)


def test_upcoming_game_rows_drop_players_listed_out():
    pg, games = _league()
    up = pd.DataFrame([{"game_id": "next", "tip_utc": "2027-01-15T00:00Z", "season": 2027, "season_type": 2,
                        "home_id": "1", "away_id": "2", "spread_home": -3.0, "total": 221.0}])
    f = build(pg, games, upcoming=up, outs_override={"1": {"1-0"}})
    fut = f[f["is_future"]]
    assert len(fut) and "1-0" not in set(fut["player_id"])
    assert fut["PTS_slow"].notna().all() and fut["PTS"].isna().all()


def test_pick_bets_side_profit_and_push():
    P = pd.DataFrame({"p": [0.60, 0.40, 0.60], "o": [2.0, 2.0, 2.0], "u": [1.8, 1.8, 1.8],
                      "line": [9.5, 9.5, 10.0], "actual": [12.0, 12.0, 10.0]})
    b = pick_bets(P, "p", "o", "u", "line")
    assert list(b["side"]) == ["Over", "Under", "Over"]
    assert list(b["profit"]) == [1.0, -1.0, 0.0]
    assert b["ev"].iloc[0] == pytest.approx(0.2)


def test_grade_and_void():
    assert grade("Over", 9.5, 10) == "WIN" and grade("Under", 9.5, 10) == "LOSS"
    assert grade("Under", 10.0, 10) == "PUSH" and grade("Over", 9.5, None) == "VOID"


def test_blend_leans_on_whichever_input_predicts():
    rng = np.random.default_rng(3)
    p_mkt = rng.uniform(0.35, 0.65, 8000)
    y = rng.random(8000) < p_mkt
    w = Blend().fit(rng.uniform(0.2, 0.8, 8000), p_mkt, y).weights
    assert w["market"] > 0.7 and abs(w["model"]) < 0.15


def test_odds_api_prefers_sportsbet_and_matches_names():
    def book(key, price):
        return {"key": key, "title": key, "markets": [{"key": "player_points", "last_update": "t", "outcomes": [
            {"name": "Over", "description": "Luka Dončić", "price": price, "point": 30.5},
            {"name": "Under", "description": "Luka Dončić", "price": 1.9, "point": 30.5}]}]}
    rows = parse_odds_api_event({"bookmakers": [book("tab", 1.8), book("sportsbet", 1.95)]})
    assert len(rows) == 1 and rows[0]["over"] == 1.95 and rows[0]["market"] == "PTS"
    assert rows[0]["name_key"] == norm_name("Luka Doncic") == "lukadoncic"
    assert norm_name("Jaren Jackson Jr.") == "jarenjackson"


def test_choose_one_pick_per_player_above_edge_bar():
    c = pd.DataFrame({"player_id": ["a", "a", "b", "c"], "edge": [0.09, 0.08, 0.05, 0.01],
                      "pred_min": [30, 30, 30, 30]})
    assert list(choose(c, 0.04, 5)["player_id"]) == ["a", "b"]


def test_credit_plan_spends_on_best_game_markets_within_budget():
    from nba_edge.slate import credit_plan
    screen = pd.DataFrame({"game_id": ["g1", "g1", "g2", "g2", "g3"], "market": ["PTS", "REB", "PTS", "AST", "PTS"],
                           "edge": [0.06, 0.02, 0.05, 0.03, 0.001]})
    assert credit_plan(screen, budget=3, screen_edge=0.015) == {"g1": {"PTS"}, "g2": {"PTS", "AST"}}
    assert credit_plan(screen, budget=12, screen_edge=0.015) == {"g1": {"PTS", "REB"}, "g2": {"PTS", "AST"}}


def test_watchlist_excludes_picked_players_and_weak_edges():
    from nba_edge.slate import watchlist
    c = pd.DataFrame({"player_id": ["a", "a", "b", "b", "c", "d"], "edge": [0.06, 0.035, 0.03, 0.02, 0.012, 0.005],
                      "pred_min": [30] * 6})
    picks = choose(c, 0.04, 5)
    assert list(picks["player_id"]) == ["a"]
    assert list(watchlist(c, picks)["player_id"]) == ["b", "c"]


def test_whole_line_push_mass_and_half_line_none():
    from nba_edge.model import prob_push
    assert float(prob_push(10.0, 0.0, 9.5)) == 0.0
    assert float(prob_push(10.0, 0.0, 10.0)) == pytest.approx(stats.poisson.pmf(10, 10.0))
    over, push = float(prob_over(10.0, 0.0, 10.0)), float(prob_push(10.0, 0.0, 10.0))
    assert over + push + stats.poisson.cdf(9, 10.0) == pytest.approx(1.0)


def test_prices_stamped_after_tip_are_rejected():
    from nba_edge.slate import pretip_only
    games = [{"game_id": "g1", "tip_utc": "2026-12-06T00:30Z"}]
    prices = pd.DataFrame({"game_id": ["g1", "g1"], "price_updated_utc": ["2026-12-05T22:00Z", "2026-12-06T01:00Z"]})
    assert list(pretip_only(prices, games)["price_updated_utc"]) == ["2026-12-05T22:00Z"]


def test_daily_allowance_stretches_credits_over_the_month():
    from datetime import date
    from nba_edge.slate import daily_allowance
    assert daily_allowance(451, date(2026, 12, 1), 15) == 13      # (451 - 35) // 31
    assert daily_allowance(500, date(2026, 12, 25), 15) == 15     # plenty left: capped
    assert daily_allowance(30, date(2026, 12, 25), 15) == 0       # below the reserve: spend nothing
    assert daily_allowance(None, date(2026, 12, 1), 15) == 15


def test_sample_plan_is_seeded_and_avoids_shortlisted_markets():
    from nba_edge.slate import sample_plan
    games = [{"game_id": "g1"}, {"game_id": "g2"}]
    taken = {"g1": {"PTS", "REB"}}
    a, b = sample_plan(games, taken, 3, "2026-12-07"), sample_plan(games, taken, 3, "2026-12-07")
    assert a == b and sum(len(v) for v in a.values()) == 3
    assert not (a.get("g1", set()) & {"PTS", "REB"})


def test_duplicate_names_and_wrong_start_time_are_not_matched():
    from nba_edge.slate import odds_api_prices

    class Api:
        def event_props(self, event_id, markets=None):
            return [{"name_key": "samsmith", "market": "PTS", "line": 9.5, "over": 1.9, "under": 1.9,
                     "book": "SportsBet", "updated_utc": "t"},
                    {"name_key": "joebloggs", "market": "PTS", "line": 9.5, "over": 1.9, "under": 1.9,
                     "book": "SportsBet", "updated_utc": "t"}]
    games = [{"game_id": "g1", "home_name": "Home Team", "away_name": "Away Team", "tip_utc": "2026-12-06T00:30Z"}]
    players = pd.DataFrame({"game_id": ["g1"] * 3, "player": ["Sam Smith", "Sam Smith", "Joe Bloggs"],
                            "player_id": ["1", "2", "3"]})
    ev = {"id": "e", "home_team": "Home Team", "away_team": "Away Team", "commence_time": "2026-12-06T00:40:00Z"}
    rows = odds_api_prices(Api(), [ev], games, players)
    assert list(rows["player_id"]) == ["3"]
    late = dict(ev, commence_time="2026-12-08T00:40:00Z")
    assert len(odds_api_prices(Api(), [late], games, players)) == 0


def test_settle_keeps_missing_player_pending_and_voids_listed_dnp(tmp_path):
    import json
    from nba_edge.ingest import save
    from nba_edge.slate import settle
    cols = {c: 0.0 for c in ("MIN", "PTS", "REB", "AST", "FG3M")}
    pg = pd.DataFrame([{"game_id": "g1", "team_id": "1", "player_id": "10", "played": True, **cols, "PTS": 20.0},
                       {"game_id": "g1", "team_id": "1", "player_id": "11", "played": False, **cols}])
    games = pd.DataFrame([{"game_id": "g1", "home_id": "1", "away_id": "2"}])
    save(tmp_path / "d", {"games": games, "player_games": pg, "props": pd.DataFrame()})
    pick = lambda pid: {"game_id": "g1", "player_id": pid, "player": pid, "market": "PTS", "side": "Over",
                        "line": 15.5, "price": 1.9, "p_win": 0.55, "edge": 0.05, "tip_utc": "2026-12-06T00:30Z",
                        "book": "SportsBet"}
    (tmp_path / "l" / "slates").mkdir(parents=True)
    (tmp_path / "l" / "slates" / "2026-12-06.json").write_text(json.dumps(
        {"sydney_date": "2026-12-06", "picks": [pick("10"), pick("11"), pick("12")]}))
    out = settle(tmp_path / "d", tmp_path / "l")
    res = pd.read_csv(tmp_path / "l" / "results.csv", dtype={"player_id": str}).set_index("player_id")["result"]
    assert res.to_dict() == {"10": "WIN", "11": "VOID"}
    assert [p["reason"] for p in out["pending"]] == ["player missing from stored box score"]
