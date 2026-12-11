"""
nba/totals.py  —  the total, anchored on the market
==================================================
The engine's own total (nba/model.py) loses to the closing total by ~0.5 pt of MAE, and its edges
went 48-49% O/U. What works is the other way round: start from the market total and model only
what it misses. A heavily shrunk ridge (ALPHA) on (final total - closing total) using the
point-in-time team features (four factors, pace, unit scoring, ratings, rest, lineup value, style
clashes), the line itself, and the referee crew (nba/refs.py).

Walk-forward (refit each month on every earlier game; picked on 2018-19..2023-24, then run ONCE on
the held-out 2024-25..2026-27):
  tune     MAE 14.200 vs market 14.211; O/U edge >= 2: 53.9% (n=1,263), >= 3: 55.5% (n=438)
  held-out MAE 14.292 vs market 14.306; O/U edge >= 2: 54.0% (n=687),   >= 3: 58.0% (n=224)
(ALPHA: 50 / 200 / 1000 / 3000 tried on the tune seasons; 3000 had the best MAE and was the one
run on the held-out seasons.) Edges are small by design: a 3-pt edge is a strong opinion here.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from nba.refs import REF_FEATURES

ALPHA = 3000.0
# Recency (2026-12-11, Uvi: "the league is getting more 3-point heavy, past seasons aren't the future"):
# the board's adjustment is the average of the all-history fit and a fit whose game weights halve every
# HALF_LIFE_DAYS. Monthly walk-forward: 2018-19..2023-24 MAE 14.477 -> 14.478 (flat); 2024-25 + 2025-26
# O/U at edge >= 2 53.6 -> 54.2%, >= 3 58.3 -> 59.4%; 2026-27 to Nov MAE 14.220 -> 14.183 (market
# 14.186). A recency-only fit was better this season but worse on 2025-26 (edge >= 3 47%, n=34), so the
# blend. The line itself already prices the scoring era; this only lets the miss model follow it faster.
HALF_LIFE_DAYS = 730.0
BASE = ["pace", "lg_ortg", "neutral"]
DROP = ("home_pts", "away_pts")


def feature_cols(F: pd.DataFrame) -> list[str]:
    cols = [c for c in F.columns if (c.endswith("_h") or c.endswith("_a")) and c not in DROP
            and c not in REF_FEATURES and F[c].dtype.kind in "fib"]
    return sorted(cols) + BASE + ["mk_t"] + REF_FEATURES


class TotalsModel:
    def __init__(self, alpha: float = ALPHA):
        self.alpha = alpha
        self.cols = None

    def _raw(self, F: pd.DataFrame) -> pd.DataFrame:
        X = F.reindex(columns=self.cols).astype(float)
        X["mk_t"] = F["total_line"].astype(float)
        for c in REF_FEATURES:
            X[c] = F[c].astype(float).fillna(0.0) if c in F else 0.0   # no crew yet = average crew
        return X

    def fit(self, F: pd.DataFrame):
        F = F[F.total_line.notna() & F.total.notna()]
        self.cols = feature_cols(F)
        X = self._raw(F)
        self.mu, self.sd = X.mean(), X.std().replace(0, 1).fillna(1)
        Z, y = (X.fillna(self.mu) - self.mu) / self.sd, F.total - F.total_line
        self.m = Ridge(alpha=self.alpha).fit(Z, y)
        age = (pd.to_datetime(F["date"]).max() - pd.to_datetime(F["date"])).dt.days.to_numpy()
        self.m_recent = Ridge(alpha=self.alpha).fit(Z, y, sample_weight=0.5 ** (age / HALF_LIFE_DAYS))
        return self

    def predict(self, F: pd.DataFrame) -> np.ndarray:
        """Adjusted total (market + modeled miss); NaN where there is no line."""
        X = self._raw(F).fillna(self.mu)
        Z = (X - self.mu) / self.sd
        adj = self.m.predict(Z)
        if getattr(self, "m_recent", None) is not None:          # older pickles have one fit
            adj = (adj + self.m_recent.predict(Z)) / 2
        return np.where(F["total_line"].notna(), F["total_line"].astype(float) + adj, np.nan)
