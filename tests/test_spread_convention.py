"""
Guards the spread convention end to end (the NFL engine once shipped an inverted sign that
faked an 86% backtest). Run: python tests/test_spread_convention.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
from nba.espn import spread_from_details
from nba.odds import parse
from nba.config import RAW


def test_details_sign():
    assert spread_from_details("BOS -6.5", "BOS", "NY") == -6.5      # home favored -> negative
    assert spread_from_details("NY -6.5", "BOS", "NY") == 6.5        # away favored -> positive
    assert spread_from_details("EVEN", "BOS", "NY") == 0.0


def test_odds_api_sign():
    ev = [{"home_team": "Boston Celtics", "away_team": "New York Knicks", "commence_time": "x",
           "bookmakers": [{"key": "dk", "title": "DK", "markets": [
               {"key": "spreads", "outcomes": [{"name": "Boston Celtics", "point": -6.5, "price": -110},
                                               {"name": "New York Knicks", "point": 6.5, "price": -110}]},
               {"key": "totals", "outcomes": [{"name": "Over", "point": 224.5, "price": -110},
                                              {"name": "Under", "point": 224.5, "price": -110}]}]}]}]
    g = parse(ev)["BOS|NY"]
    assert g["spread_home"] == -6.5 and g["total_line"] == 224.5


def test_history_favorites_win():
    """Empirical: home teams with spread_home < 0 must win far more often than not."""
    g = pd.read_parquet(RAW / "games.parquet").merge(pd.read_parquet(RAW / "lines.parquet"), on="game_id")
    fav = g[g.spread_home < -3]
    dog = g[g.spread_home > 3]
    assert (fav.home_pts > fav.away_pts).mean() > 0.65
    assert (dog.home_pts > dog.away_pts).mean() < 0.40


def test_cover_rule():
    """Home covers iff margin + spread_home > 0."""
    from nba.backtest import grade
    B = pd.DataFrame({"season": [2025] * 4, "margin": [10, 2, -3, 8], "total": [220] * 4,
                      "spread_home": [-6.5, -6.5, 3.5, 3.5], "total_line": [219.5] * 4,
                      "pred_margin": [9, 9, -9, -9], "pred_total": [225] * 4})
    r = grade(B)
    # edges: +2.5 (home, covered), +2.5 (home, failed), -12.5 (away, covered: -3+3.5>0 -> home covered -> loss), -12.5 (away, home covered by 11.5 -> loss)
    assert r["ats"][0]["n"] == 4 and abs(r["ats"][0]["hit"] - 0.25) < 1e-9


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f(); print("ok", k)
