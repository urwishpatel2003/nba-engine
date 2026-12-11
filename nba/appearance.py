"""
nba/appearance.py  —  will a healthy, dressed bench player actually get in?
==========================================================================
The box gave every healthy rotation player P(plays) = 1, but about 1 in 6 of the deep bench sits
the whole game on the coach's decision. Live 2026-12-01..10: players at P = 1 played 84% of the
time; on 2026-12-10 the deep bench (< 10 projected min) was projected +2.7 min too high.

P(gets in) is a small gradient-boosted classifier on three point-in-time features, built from the
team's own previous games (the same way in history and live):
  share10  share of the team's last 10 games he played in (min > 0)
  gap      team games since he last played (capped at 30)
  avgm10   his average minutes in the games he played among those 10
Rows: every box-score row (played or DNP) with gap <= 10 and avgm10 > 0, i.e. a recent rotation
player who was on the box that night. Fit on 2016-17..2022-23, tested on 2024-25..2026-27 (Nov):
  Brier 0.168 (P = 1) -> 0.102; minutes MAE with avgm10 as the projection, DNP = 0:
  < 10 min 5.22 -> 4.31 (bias +1.2 -> -1.5), 10-20 7.40 -> 6.83 (+2.2 -> -0.6), 20+ 5.84 -> 5.85.
Starters are taken as P = 1 (a listed starter plays). Used for the projected box minutes only:
props are priced conditional on playing (DNP = void) and the spread/total features are unchanged.
"""
from __future__ import annotations

import pickle

import numpy as np
import pandas as pd

from nba.config import PROC, RAW

PATH = PROC / "appearance.pkl"
N = 10
FEATS = ["share10", "gap", "avgm10"]


def _frame() -> pd.DataFrame:
    P = pd.read_parquet(RAW / "players.parquet", columns=["game_id", "team", "player_id", "min"])
    G = pd.read_parquet(RAW / "games.parquet", columns=["game_id", "date", "season"])
    P = P.merge(G, on="game_id")
    P["player_id"] = P["player_id"].astype(str)
    P["played"] = (P["min"].fillna(0) > 0).astype(int)
    tg = P[["team", "game_id", "date"]].drop_duplicates().sort_values(["team", "date"])
    tg["tgi"] = tg.groupby("team").cumcount()
    return P.merge(tg[["team", "game_id", "tgi"]], on=["team", "game_id"])


def _feats_at(played_tgi: np.ndarray, mins: np.ndarray, t: int) -> tuple[float, float, float]:
    """Features for team-game index t from the team-game indices (sorted) he played in before."""
    k0, k1 = np.searchsorted(played_tgi, t - N), np.searchsorted(played_tgi, t)
    gap = (t - played_tgi[k1 - 1]) if k1 > 0 else 99
    return (k1 - k0) / N, float(min(gap, 30)), float(mins[k0:k1].mean()) if k1 > k0 else 0.0


def history(P: pd.DataFrame | None = None) -> pd.DataFrame:
    P = _frame() if P is None else P
    out = []
    for _, g in P.groupby(["team", "player_id"]):
        g = g.sort_values("tgi")
        pl = g["played"].to_numpy() == 1
        ptgi, pmin = g["tgi"].to_numpy()[pl], g["min"].fillna(0).to_numpy()[pl]
        for ix, t in zip(g.index, g["tgi"].to_numpy()):
            out.append((ix, *_feats_at(ptgi, pmin, t)))
    f = pd.DataFrame(out, columns=["ix", *FEATS]).set_index("ix")
    return P.join(f)


def fit(log=print):
    from sklearn.ensemble import HistGradientBoostingClassifier
    H = history()
    D = H[(H.gap <= 10) & (H.avgm10 > 0)]
    tr = D                                   # live: every season (the test above held out 2024-25 on)
    m = HistGradientBoostingClassifier(max_depth=3, max_iter=200, learning_rate=0.05,
                                       min_samples_leaf=500).fit(tr[FEATS], tr["played"])
    with open(PATH, "wb") as f:
        pickle.dump(m, f)
    log(f"appearance model fit on {len(tr)} rows")
    return m


def load():
    try:
        with open(PATH, "rb") as f:
            return pickle.load(f)
    except Exception:
        return None


def live_probs(team: str, day: str, player_ids, model=None, P: pd.DataFrame | None = None) -> dict:
    """P(gets in | dressed) for each player id, from the team's games before `day`."""
    model = model or load()
    if model is None:
        return {}
    P = _frame() if P is None else P
    T = P[(P.team == team) & (P.date.astype(str) < str(day))]
    if not len(T):
        return {}
    t = int(T["tgi"].max()) + 1
    out = {}
    for pid in map(str, player_ids):
        g = T[(T.player_id == pid) & (T.played == 1)].sort_values("tgi")
        x = _feats_at(g["tgi"].to_numpy(), g["min"].fillna(0).to_numpy(), t)
        if x[1] > 10 or x[2] <= 0:            # outside the fitted population: leave him alone
            continue
        out[pid] = float(model.predict_proba(pd.DataFrame([x], columns=FEATS))[:, 1][0])
    return out
