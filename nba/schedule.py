"""
nba/schedule.py  —  schedule spots, travel and altitude (what a line might underweight)
=====================================================================================
Everything here comes from the SCHEDULE (dates, venues), which is published months in advance,
so a feature for a game may look at games after it (a back-to-back's second leg tomorrow) without
leaking a result. Results are never read.

Per team per game:
  g4 / g6         games in the last 4 / 6 nights including this one (3-in-4, 4-in-6)
  miles           great-circle miles from the previous game's venue to this one
  tz_shift        hours of time-zone change since the previous game (+ = moved east)
  trip_len        consecutive road games including this one (0 at home)
  stand_len       consecutive home games including this one (0 on the road)
  next_b2b        plays again the next day (look-ahead / resting the legs)
  altitude        game at Denver or Utah; alt_visitor = a road team at altitude
  days_season     days since the team's first game of the season

`features(sched)` takes a frame with game_id, date, home, away, neutral (finals and upcoming
games together) and returns one row per game with _h / _a columns.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

# arena (lat, lon, hours vs Eastern). LAC moved to Inglewood in 2024-25 (~12 miles; ignored).
ARENA = {
    "ATL": (33.757, -84.396, 0), "BOS": (42.366, -71.062, 0), "BKN": (40.683, -73.975, 0),
    "CHA": (35.225, -80.839, 0), "CHI": (41.881, -87.674, -1), "CLE": (41.496, -81.688, 0),
    "DAL": (32.790, -96.810, -1), "DEN": (39.749, -105.008, -2), "DET": (42.341, -83.055, 0),
    "GS": (37.768, -122.388, -3), "HOU": (29.751, -95.362, -1), "IND": (39.764, -86.155, 0),
    "LAC": (34.043, -118.267, -3), "LAL": (34.043, -118.267, -3), "MEM": (35.138, -90.051, -1),
    "MIA": (25.781, -80.188, 0), "MIL": (43.045, -87.917, -1), "MIN": (44.979, -93.276, -1),
    "NO": (29.949, -90.082, -1), "NY": (40.751, -73.993, 0), "OKC": (35.463, -97.515, -1),
    "ORL": (28.539, -81.384, 0), "PHI": (39.901, -75.172, 0), "PHX": (33.446, -112.071, -2),
    "POR": (45.532, -122.667, -3), "SAC": (38.580, -121.500, -3), "SA": (29.427, -98.438, -1),
    "TOR": (43.643, -79.379, 0), "UTAH": (40.768, -111.901, -2), "WSH": (38.898, -77.021, 0),
}
BUBBLE = (28.37, -81.55, 0)          # 2020 Orlando bubble: every game at Disney
HIGH = {"DEN", "UTAH"}               # 5,280 ft and 4,226 ft; nothing else is above ~1,200 ft


def _miles(a, b) -> float:
    (la1, lo1, _), (la2, lo2, _) = a, b
    p1, p2 = math.radians(la1), math.radians(la2)
    dp, dl = p2 - p1, math.radians(lo2 - lo1)
    h = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 3958.8 * 2 * math.asin(min(1.0, math.sqrt(h)))


def _venue(row) -> tuple:
    if "2020-07-30" <= row["date"] <= "2020-10-12":
        return BUBBLE
    return ARENA.get(row["home"], ARENA["CHI"])


def features(sched: pd.DataFrame) -> pd.DataFrame:
    s = sched[["game_id", "date", "home", "away"]].drop_duplicates("game_id").copy()
    s["date"] = s["date"].astype(str).str[:10]
    s = s[s.home.isin(ARENA) & s.away.isin(ARENA)].sort_values(["date", "game_id"])
    s["venue"] = [_venue(r) for r in s.to_dict("records")]
    long = pd.concat([s.assign(team=s.home, is_home=1), s.assign(team=s.away, is_home=0)])
    long["d"] = pd.to_datetime(long["date"])
    long = long.sort_values(["team", "d", "game_id"]).reset_index(drop=True)
    out = []
    for team, t in long.groupby("team", sort=False):
        t = t.reset_index(drop=True)
        d = t["d"].values
        prev_v = [None] + t["venue"].tolist()[:-1]
        season_start = t.groupby(t["d"].dt.year.where(t["d"].dt.month >= 8, t["d"].dt.year - 1))["d"].transform("min")
        trip = stand = 0
        for i, r in t.iterrows():
            day = d[i]
            g4 = int(((d <= day) & (d > day - np.timedelta64(4, "D"))).sum())
            g6 = int(((d <= day) & (d > day - np.timedelta64(6, "D"))).sum())
            gap = (day - d[i - 1]) / np.timedelta64(1, "D") if i else 99
            if gap > 20:                                   # new season / long break: no travel carry
                trip = stand = 0
                pv = None
            else:
                pv = prev_v[i]
            if r.is_home:
                stand, trip = stand + 1, 0
            else:
                trip, stand = trip + 1, 0
            nxt = (d[i + 1] - day) / np.timedelta64(1, "D") if i + 1 < len(t) else 99
            out.append({"game_id": r.game_id, "team": team, "g4": g4, "g6": g6,
                        "miles": _miles(pv, r.venue) if pv else 0.0,
                        "tz_shift": (r.venue[2] - pv[2]) if pv else 0,
                        "trip_len": trip, "stand_len": stand, "next_b2b": int(nxt == 1),
                        "days_season": int((day - season_start.iloc[i].to_datetime64()) / np.timedelta64(1, "D"))})
    f = pd.DataFrame(out)
    res = s[["game_id", "home", "away"]]
    res = res.merge(f.rename(columns={c: f"{c}_h" for c in f.columns if c not in ("game_id", "team")}),
                    left_on=["game_id", "home"], right_on=["game_id", "team"], how="left").drop(columns="team")
    res = res.merge(f.rename(columns={c: f"{c}_a" for c in f.columns if c not in ("game_id", "team")}),
                    left_on=["game_id", "away"], right_on=["game_id", "team"], how="left").drop(columns="team")
    res["alt_visitor"] = (res.home.isin(HIGH) & ~res.away.isin(HIGH)).astype(int)
    return res.drop(columns=["home", "away"])
