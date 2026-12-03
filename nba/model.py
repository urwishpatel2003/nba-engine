"""
nba/model.py  —  combine the matchup layers into a margin and a total
=====================================================================
Inputs: the point-in-time feature frame from nba/state.py (one row per game).

Each layer is first turned into POINTS so the fitted weights read like the NFL engine's
components ("where the margin comes from"):

  talent    squad talent differential (available players, minutes-weighted impact/36)
  val/lost  lineup: value of who is available (minutes x impact over replacement, not
            re-spread), and how far that sits below the team's recent norm
  pos_G/W/B position-vs-position talent edge per role (guards, wings, bigs)
  units     role-production matchup: off_role vs opponent def_role, per 100 x pace
  style     four-factor matchup -> points per possession (STYLE_PPP fit) x pace
  ratings   opponent-adjusted off/def rating matchup x pace
  rest      rest-day differential and back-to-back flags
  hfa       the intercept (home court)

A ridge regression learns how much each layer is worth (walk-forward in the backtest —
never fit on the games it predicts). Totals use the same layers summed instead of
differenced, plus pace and the league scoring environment.

SPREAD CONVENTION: `pred_margin` is HOME minus AWAY (positive = home wins by that much).
The market's home margin is -spread_home. Edge = pred_margin - (-spread_home).
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from nba.config import PROC

# Four-factor -> points per possession. Fitted on the 2016-17 season's team-games (the
# warm-up season the backtest never grades), then frozen so later seasons never inform it.
# eFG dominates (Dean Oliver's ordering); the fit reproduces actual PPP with r=0.971.
STYLE_PPP = {"intercept": 0.291, "efg": 1.497, "tov": -1.218, "orb": 0.519, "ftr": 0.188}

# "val"/"lost" replaced "injury" on 2026-12-01 (walk-forward 2018-19 on, 9,957 games: margin MAE
# 10.707 -> 10.663, corr .435 -> .441; scratchpad experiment in the commit message). `squad` talent
# re-spreads minutes to 240, so a star sitting barely moved it (Harden + Mobley out = -1.5 pts);
# `val` keeps the hole (~0.6 pt per unit, a 35-min star ~2-3 pts). `lost` (value missing vs the
# team's recent norm) comes in with a small POSITIVE weight: recent team ratings already carry
# part of an absence that has lasted a while. The page shows the two as one "lineup" bar.
# "rapm" (plus-minus ratings of who is available, nba/rapm.py) added 2026-12-02: margin MAE
# 10.669 -> 10.596 walk-forward.
# "miss" (value of tonight's absences from the recent rotation, state.League.missing) added 2026-12-02:
# walk-forward residuals fell 0.10 pt per unit of missing value (t=-4) while the line's did not, i.e.
# absences were under-priced. Tune MAE 10.4881 -> 10.4853; held-out 2024-25+: games with a 5+ unit
# star gap MAE 11.406 -> 11.379, ATS edge >= 4 51.6% -> 52.8%.
MARGIN_FEATURES = ["talent", "val", "lost", "miss", "rapm", "pos_G", "pos_W", "pos_B", "units", "style", "ratings",
                   "rest", "b2b_h", "b2b_a", "neutral"]
TOTAL_FEATURES = ["t_units", "t_style", "t_ratings", "t_pace", "t_env", "t_talent", "t_b2b", "t_3pt"]
RIDGE_ALPHA = 25.0     # strong-ish: layers are collinear (all measure team quality); shrink, don't pick


def style_ppp(efg, tov, orb, ftr):
    c = STYLE_PPP
    return c["intercept"] + c["efg"] * efg + c["tov"] * tov + c["orb"] * orb + c["ftr"] * ftr


def design(F: pd.DataFrame) -> pd.DataFrame:
    """Feature frame -> model inputs, all in points (home-minus-away for the margin)."""
    X = pd.DataFrame(index=F.index)
    pace = F["pace"] / 100.0
    sh = style_ppp(F.efg_h, F.tov_h, F.orb_h, F.ftr_h) * 100
    sa = style_ppp(F.efg_a, F.tov_a, F.orb_a, F.ftr_a) * 100
    X["talent"] = F.talent_h - F.talent_a
    X["injury"] = F.inj_h - F.inj_a                     # kept for reference; not in MARGIN_FEATURES
    X["val"] = F.val_h - F.val_a                        # available value, not re-spread (state.League.value)
    X["lost"] = F.lost_h - F.lost_a                     # value missing vs each team's recent norm
    X["rapm"] = F.rapm_h - F.rapm_a if "rapm_h" in F else 0.0     # plus-minus value available (nba/rapm.py)
    X["miss"] = F.miss_h - F.miss_a if "miss_h" in F else 0.0     # absences from the rotation (state.League.missing)
    for r in ("G", "W", "B"):
        X[f"pos_{r}"] = F[f"t{r}_h"] - F[f"t{r}_a"]
    X["units"] = (F.pos_h - F.pos_a) * pace
    X["style"] = (sh - sa) * pace
    X["ratings"] = (F.rtg_h - F.rtg_a) * pace
    X["rest"] = F.rest_h.clip(0, 3) - F.rest_a.clip(0, 3)
    X["b2b_h"] = F.b2b_h
    X["b2b_a"] = F.b2b_a
    X["neutral"] = F.neutral if "neutral" in F else 0       # bubble / international / Cup final sites
    # totals
    X["t_units"] = (F.pos_h + F.pos_a) * pace
    X["t_style"] = (sh + sa) * pace
    X["t_ratings"] = (F.rtg_h + F.rtg_a) * pace
    X["t_pace"] = F.pace
    X["t_env"] = F.lg_ortg * pace * 2
    X["t_talent"] = F.talent_h + F.talent_a
    X["t_b2b"] = F.b2b_h + F.b2b_a
    X["t_3pt"] = F.par3_h + F.par3_a
    return X


class Engine:
    """Two ridge fits (margin, total). Kept tiny so Railway can refit on every refresh."""

    def __init__(self, alpha: float = RIDGE_ALPHA):
        self.alpha = alpha
        self.m = Ridge(alpha=alpha)
        self.t = Ridge(alpha=alpha)
        self.mu_m = self.sd_m = self.mu_t = self.sd_t = None

    def fit(self, F: pd.DataFrame):
        X = design(F)
        self.feats_m = list(MARGIN_FEATURES)           # a pickled engine keeps the features it was fit on
        Xm, Xt = X[self.feats_m], X[TOTAL_FEATURES]
        self.mu_m, self.sd_m = Xm.mean(), Xm.std().replace(0, 1)
        self.mu_t, self.sd_t = Xt.mean(), Xt.std().replace(0, 1)
        self.m.fit((Xm - self.mu_m) / self.sd_m, F["margin"])
        self.t.fit((Xt - self.mu_t) / self.sd_t, F["total"])
        return self

    def predict(self, F: pd.DataFrame) -> pd.DataFrame:
        X = design(F)
        zm = (X[self._fm()] - self.mu_m) / self.sd_m
        zt = (X[TOTAL_FEATURES] - self.mu_t) / self.sd_t
        out = pd.DataFrame(index=F.index)
        out["pred_margin"] = self.m.predict(zm)
        out["pred_total"] = self.t.predict(zt)
        return out

    def components(self, F: pd.DataFrame) -> pd.DataFrame:
        """Per-game margin decomposition in points: coef x standardized feature, plus HFA.
        The pieces sum to pred_margin (the league-average game sits at the intercept)."""
        X = design(F)
        zm = (X[self._fm()] - self.mu_m) / self.sd_m
        C = zm * self.m.coef_
        C["hfa"] = self.m.intercept_
        if "val" in C and "lost" in C:                  # one bar: who is available tonight
            C["lineup"] = C.pop("val") + C.pop("lost") + (C.pop("miss") if "miss" in C else 0.0)
        return C

    def _fm(self) -> list:
        return getattr(self, "feats_m", None) or list(self.mu_m.index)

    def to_json(self) -> dict:
        return {"alpha": self.alpha,
                "margin": {"coef": dict(zip(self._fm(), self.m.coef_.tolist())), "intercept": float(self.m.intercept_),
                           "mu": self.mu_m.to_dict(), "sd": self.sd_m.to_dict()},
                "total": {"coef": dict(zip(TOTAL_FEATURES, self.t.coef_.tolist())), "intercept": float(self.t.intercept_),
                          "mu": self.mu_t.to_dict(), "sd": self.sd_t.to_dict()}}

    def save(self, path=None):
        path = path or PROC / "model.json"
        path.write_text(json.dumps(self.to_json(), indent=1))


# ──── market layer ───────────────────────────────────────────────────
def cover_prob(edge, k: float):
    """P(the side the edge points to covers) — logistic in |edge| with slope k fitted
    walk-forward on out-of-sample edges (nba/backtest.py). Symmetric by construction:
    zero edge = 50%, the pick always follows the edge sign (the NFL engine's lesson)."""
    return 1.0 / (1.0 + np.exp(-k * np.abs(edge)))
