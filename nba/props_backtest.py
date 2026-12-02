"""
nba/props_backtest.py  —  how good is the projected box score, out of sample?
===========================================================================
Replays the box-score projection (nba/boxscore.py's method) on every stored game using only
what was known before it:
  minutes   EWMA of the player's previous minutes (alpha MIN_ALPHA, like League.p_min), for the
            players who actually played (availability as in the main backtest), re-spread to 240
  rates     decayed per-minute rates (RATE_DECAY per game) shrunk to the league with PRIOR_MIN
  scale     points scaled to the MARKET-implied team total ((total -/+ spread) / 2), as live props
            are priced off the same board

Reports MAE and bias per stat against a naive baseline (season-to-date per-game average), and fits
the error spread as sd = a * mean^k per stat (used to turn a projection into P(over a line)).
Writes data/processed/props_model.json. Run: python -m nba.props_backtest
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy.signal import lfilter

from nba.boxscore import MAX_MIN, PRIOR_MIN, RATE_DECAY, TOP_DOWN, _spread_minutes
from nba.config import PROC, RAW

STATS = ["pts", "reb", "ast", "fg3m", "stl", "blk", "tov"]
MIN_ALPHA = 0.30
GRADE_FROM = "2018-10-01"
OUT = PROC / "props_model.json"


def _decayed_prior(x: np.ndarray, d: float) -> np.ndarray:
    """S_t = x_t + d*S_{t-1}; returns S_{t-1} (what was known before game t)."""
    s = lfilter([1.0], [1.0, -d], x)
    return np.concatenate([[0.0], s[:-1]])


def _ewma_prior(x: np.ndarray, a: float) -> np.ndarray:
    out = np.empty_like(x, dtype=float)
    cur = np.nan
    for i, v in enumerate(x):
        out[i] = cur
        cur = v if np.isnan(cur) else cur + a * (v - cur)
    return out


def build() -> pd.DataFrame:
    g = pd.read_parquet(RAW / "games.parquet")
    l = pd.read_parquet(RAW / "lines.parquet")
    p = pd.read_parquet(RAW / "players.parquet")
    p = p[(p.dnp == 0) & (p["min"] > 0)].merge(g[["game_id", "date", "season", "home", "away"]], on="game_id")
    p["player_id"] = p.player_id.astype(str)
    p = p.sort_values(["player_id", "date", "game_id"]).reset_index(drop=True)
    # point-in-time per-minute rates (decayed sums) and expected minutes
    lg = {}
    for s in STATS + ["min"]:
        p[f"S_{s}"] = 0.0
    for pid, idx in p.groupby("player_id").indices.items():
        for s in STATS + ["min"]:
            p.loc[p.index[idx], f"S_{s}"] = _decayed_prior(p[s].values[idx].astype(float), RATE_DECAY)
        p.loc[p.index[idx], "exp_min"] = _ewma_prior(p["min"].values[idx].astype(float), MIN_ALPHA)
        p.loc[p.index[idx], "n_prev"] = np.arange(len(idx))
        # naive baseline: season-to-date per-game average
        seas = p["season"].values[idx]
        for s in STATS:
            v = p[s].values[idx].astype(float)
            base = np.full(len(idx), np.nan)
            for se in np.unique(seas):
                m = np.where(seas == se)[0]
                c = np.cumsum(v[m])
                base[m[1:]] = c[:-1] / np.arange(1, len(m))
            p.loc[p.index[idx], f"naive_{s}"] = base
    # league per-minute rate (trailing, by season, so it is point-in-time enough)
    lgr = p.groupby("season")[STATS + ["min"]].sum()
    lgr = lgr[STATS].div(lgr["min"], axis=0).shift(1).bfill()
    for s in STATS:
        r = (p[f"S_{s}"] + PRIOR_MIN * p.season.map(lgr[s])) / (p["S_min"] + PRIOR_MIN)
        p[f"rate_{s}"] = r
    p["exp_min"] = p["exp_min"].fillna(12.0)              # debut: a fringe guy's minutes
    # minutes re-spread per team-game, then scale points to the market-implied team total
    g2 = g.merge(l[["game_id", "spread_home", "total_line"]], on="game_id", how="left")
    tt = pd.concat([
        pd.DataFrame({"game_id": g2.game_id, "team": g2.home, "mkt_pts": (g2.total_line - g2.spread_home) / 2}),
        pd.DataFrame({"game_id": g2.game_id, "team": g2.away, "mkt_pts": (g2.total_line + g2.spread_home) / 2})])
    p = p.merge(tt, on=["game_id", "team"], how="left")
    proj_min = np.empty(len(p))
    for (gid, team), idx in p.groupby(["game_id", "team"]).indices.items():
        exp = dict(zip(idx, np.minimum(p["exp_min"].values[idx], MAX_MIN)))
        m = _spread_minutes(exp)
        proj_min[idx] = [m.get(i, 0.0) for i in idx]
    p["proj_min"] = proj_min
    for s in STATS:
        p[f"proj_{s}"] = p[f"rate_{s}"] * p["proj_min"]
    raw = p.groupby(["game_id", "team"])["proj_pts"].transform("sum")
    k = (p["mkt_pts"] / raw).where(p["mkt_pts"].notna() & (raw > 0), 1.0)
    p["proj_pts"] = p["proj_pts"] * k
    return p


def report(p: pd.DataFrame) -> dict:
    d = p[(p.date >= GRADE_FROM) & (p.n_prev >= 5)]
    out = {"n": int(len(d)), "stats": {}}
    for s in STATS:
        e = d[f"proj_{s}"] - d[s]
        nb = d[f"naive_{s}"] - d[s]
        # error spread vs projected mean: sd = a * mean^k, fit on 20 quantile buckets
        q = pd.qcut(d[f"proj_{s}"].rank(method="first"), 20, labels=False)
        b = pd.DataFrame({"m": d[f"proj_{s}"], "e": e}).groupby(q).agg(m=("m", "mean"), sd=("e", "std"))
        b = b[(b.m > 0.05) & (b.sd > 0)]
        kk, la = np.polyfit(np.log(b.m), np.log(b.sd), 1)
        out["stats"][s] = {"mae": round(float(e.abs().mean()), 3), "bias": round(float(e.mean()), 3),
                           "naive_mae": round(float(nb.abs().mean()), 3),
                           "corr": round(float(np.corrcoef(d[f"proj_{s}"], d[s])[0, 1]), 3),
                           "sd_a": round(float(np.exp(la)), 4), "sd_k": round(float(kk), 4)}
    return out


if __name__ == "__main__":
    import time
    t = time.time()
    P = build()
    P.to_parquet(PROC / "props_backtest.parquet", index=False)
    rep = report(P)
    OUT.write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1), f"\n{time.time() - t:.0f}s")
