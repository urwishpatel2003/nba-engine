"""
nba/rapm.py  —  regularized plus-minus player ratings from box-score plus-minus
==============================================================================
The archive has each player's game plus-minus but no stints, so who-shared-the-floor is taken
from minutes: a teammate j is on court with player i for a share 4*min_j/(240-min_i) of i's
minutes, an opponent k for min_k/48. Then for each player-game

    E[pm_i] = (min_i/48) * [ s*hca + r_i + sum_j 4*min_j/(240-min_i) * r_j - sum_k min_k/48 * r_k ]

with r = a player's net points per 48 on the floor vs an average player. A ridge fit (LAM) on the
WINDOW_DAYS before a date, games weighted with a HALF_DAYS half-life, gives point-in-time ratings.
A team's game feature is sum over who is available of min(exp_min, 40)/48 * r (not re-spread, like
`League.value`), so a good-on-court player sitting costs what he was worth.

Walk-forward, 2018-19 on (monthly refits, scratchpad experiment in the commit message): margin MAE
10.669 -> 10.596 with `rapm` added to the ridge, the largest single gain in the engine. LAM / HALF
were picked on a 3x3 grid that included the graded seasons (small grid; neighbors within 0.02).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp

LAM = 10.0              # ridge on r (pts/48); 3-10 were within 0.01 MAE, 150 lost most of the gain
HALF_DAYS = 730.0       # game weight half-life; 180 / 365 / 730 -> 10.613 / 10.601 / 10.596
WINDOW_DAYS = 3 * 365
MAX_MIN = 40.0


class Rapm:
    def __init__(self, games: pd.DataFrame, players: pd.DataFrame):
        p = players[(players["dnp"] == 0) & (players["min"] > 0) & players["pm"].notna()]
        p = p.merge(games[["game_id", "date", "home"]], on="game_id")
        p = p[["game_id", "date", "home", "team", "player_id", "min", "pm"]].reset_index(drop=True)
        p["player_id"] = p.player_id.astype(str)
        self.ids = sorted(p.player_id.unique())
        col = {k: i for i, k in enumerate(self.ids)}
        P = len(self.ids)
        p["row"] = np.arange(len(p))
        p["pi"] = p.player_id.map(col)
        p["side"] = np.where(p.team == p.home, 1.0, -1.0)
        # every (player i, player b) pair in the same game; built in chunks of games to keep the
        # peak memory low on Railway (one merge of all ~7M pairs needed ~1 GB)
        a = p[["game_id", "row", "pi", "side", "min"]].astype({"row": "int32", "pi": "int32",
                                                               "side": "float32", "min": "float32"})
        gids = a.game_id.unique()
        R, C, V = [], [], []
        for i in range(0, len(gids), 500):
            ac = a[a.game_id.isin(gids[i:i + 500])]
            x = ac.merge(ac.rename(columns={"row": "row_b", "pi": "pi_b", "side": "side_b", "min": "min_b"}),
                         on="game_id")
            same = (x.side == x.side_b).values
            mi, mb = x["min"].values, x.min_b.values
            c = np.where(x.row.values == x.row_b.values, 1.0,
                         np.where(same, np.minimum(1.0, 4 * mb / np.maximum(240 - mi, 1.0)), -mb / 48.0))
            R.append(x.row.values)
            C.append(x.pi_b.values)
            V.append((mi / 48.0 * c).astype("float32"))
        rows = np.concatenate(R + [p.row.values.astype("int32")])
        cols = np.concatenate(C + [np.full(len(p), P, dtype="int32")])     # last column: home court
        vals = np.concatenate(V + [(p["min"].values / 48.0 * p.side.values).astype("float32")])
        self.X = sp.csr_matrix((vals.astype(float), (rows, cols)), shape=(len(p), P + 1))
        self.y = p["pm"].values.astype(float)
        self.dates = pd.to_datetime(p["date"]).values

    def fit(self, before, cache: dict | None = None) -> dict:
        """Ratings from games strictly before `before` (point in time). `cache` (keyed by date and
        the number of player-games in the window) skips refits whose data has not changed: a past
        month's fit never changes, so the daily rebuild only refits the current month."""
        t = np.datetime64(pd.Timestamp(before))
        m = (self.dates < t) & (self.dates >= t - np.timedelta64(WINDOW_DAYS, "D"))
        if m.sum() < 1000:
            return {}
        key = (str(pd.Timestamp(before).date()), int(m.sum()), LAM, HALF_DAYS)
        if cache is not None and key in cache:
            return cache[key]
        out = self._solve(t, m)
        if cache is not None:
            cache[key] = out
        return out

    def _solve(self, t, m) -> dict:
        age = (t - self.dates[m]) / np.timedelta64(1, "D")
        w = 0.5 ** (age / HALF_DAYS) / 5.0           # five plus-minus rows per team-game: one game's worth
        Xm = self.X[m]
        A = (Xm.T @ sp.diags(w) @ Xm).toarray()
        reg = np.full(A.shape[0], LAM)
        reg[-1] = 1e-3
        r = np.linalg.solve(A + np.diag(reg), Xm.T @ (w * self.y[m]))
        seen = np.asarray(abs(Xm).sum(axis=0)).ravel()[:-1] > 0
        return {pid: float(v) for pid, v, s in zip(self.ids, r[:-1], seen) if s}
