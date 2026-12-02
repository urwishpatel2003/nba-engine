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
        self.m = Ridge(alpha=self.alpha).fit((X.fillna(self.mu) - self.mu) / self.sd, F.total - F.total_line)
        return self

    def predict(self, F: pd.DataFrame) -> np.ndarray:
        """Adjusted total (market + modeled miss); NaN where there is no line."""
        X = self._raw(F).fillna(self.mu)
        adj = self.m.predict((X - self.mu) / self.sd)
        return np.where(F["total_line"].notna(), F["total_line"].astype(float) + adj, np.nan)
