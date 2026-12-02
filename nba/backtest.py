"""
nba/backtest.py  —  honest walk-forward evaluation against the market
=====================================================================
Every prediction is out-of-sample: the engine state is point-in-time (nba/state.py) and
the ridge weights are refit at the start of each month on ONLY the games before it.
Training starts 2016-11-20 (first month of data is cold-start noise, ratings unsettled);
predictions are graded from the 2018-19 season (label 2019) onward: two seasons of warm-up.

Graded against ESPN's archived pregame line for each game (median across books when
available; DraftKings pickcenter for 2025-26 on). These are near-closing numbers.

Reports:
  - MAE / correlation of the model vs the market, margins and totals
  - ATS and O/U hit rates by edge size, with ROI at -110 (break-even 52.38%)
  - best model<->market blend weight (does the model add information to the line?)
  - cover-probability slope k for nba.model.cover_prob

Usage:
  python -m nba.backtest                 # writes data/processed/backtest.parquet + backtest.json
  python -m nba.backtest --fit-style     # re-derive STYLE_PPP from 2023-24
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

from nba.config import PROC
from nba.model import Engine
from nba.totals import TotalsModel

TRAIN_START = "2016-11-20"
GRADE_FROM_SEASON = 2019
EDGE_BUCKETS = [0, 1, 2, 3, 4, 5, 7]
VIG_WIN = 100 / 110


def walk_forward(F: pd.DataFrame) -> pd.DataFrame:
    F = F[F.date >= TRAIN_START].copy()
    F["month"] = F.date.str[:7]
    out = []
    for m in sorted(F.loc[F.season >= GRADE_FROM_SEASON, "month"].unique()):
        tr = F[F.month < m]
        te = F[F.month == m]
        if len(tr) < 500 or not len(te):
            continue
        eng = Engine().fit(tr)
        p = eng.predict(te)
        p["engine_total"] = p["pred_total"]
        # the total we bet: market total + modeled miss (nba/totals.py), refit monthly as well
        tm = TotalsModel().fit(tr)
        adj = tm.predict(te)
        p["pred_total"] = np.where(np.isnan(adj), p["engine_total"], adj)
        out.append(te.join(p))
    return pd.concat(out)


def _ats(df, edge_col, win_col, push_col):
    res = []
    for lo in EDGE_BUCKETS:
        x = df[(df[edge_col].abs() >= lo) & ~df[push_col]]
        if not len(x):
            continue
        w = x[win_col].mean()
        res.append({"min_edge": lo, "n": int(len(x)), "hit": round(float(w), 4),
                    "roi": round(float(w * VIG_WIN - (1 - w)), 4)})
    return res


def grade(B: pd.DataFrame) -> dict:
    B = B[B.spread_home.notna() & B.total_line.notna()].copy()
    B["mkt_margin"] = -B.spread_home
    B["edge"] = B.pred_margin - B.mkt_margin                  # + = model likes HOME more than market
    B["ats_res"] = B.margin + B.spread_home                   # + = home covered
    B["ats_push"] = B.ats_res == 0
    B["ats_win"] = np.sign(B.edge) == np.sign(B.ats_res)
    B["t_edge"] = B.pred_total - B.total_line
    B["ou_res"] = B.total - B.total_line
    B["ou_push"] = B.ou_res == 0
    B["ou_win"] = np.sign(B.t_edge) == np.sign(B.ou_res)

    def blend(col_m, col_k, y):
        f = lambda w: np.mean(np.abs(w * B[col_m] + (1 - w) * B[col_k] - B[y]))
        r = minimize_scalar(f, bounds=(0, 1), method="bounded")
        return round(float(r.x), 3), round(float(r.fun), 3)

    # cover-probability slope: logistic on |edge| for the picked side
    x = B[~B.ats_push]
    def nll(k):
        p = 1 / (1 + np.exp(-k * x.edge.abs()))
        p = p.clip(1e-6, 1 - 1e-6)
        return -np.mean(np.where(x.ats_win, np.log(p), np.log(1 - p)))
    k = float(minimize_scalar(nll, bounds=(-0.5, 0.5), method="bounded").x)

    out = {"n_games": int(len(B)), "seasons": sorted(int(s) for s in B.season.unique()),
           "margin": {"model_mae": round(float((B.pred_margin - B.margin).abs().mean()), 3),
                      "market_mae": round(float((B.mkt_margin - B.margin).abs().mean()), 3),
                      "model_corr": round(float(np.corrcoef(B.pred_margin, B.margin)[0, 1]), 3),
                      "market_corr": round(float(np.corrcoef(B.mkt_margin, B.margin)[0, 1]), 3),
                      "model_vs_market_corr": round(float(np.corrcoef(B.pred_margin, B.mkt_margin)[0, 1]), 3),
                      "best_blend_w_model": blend("pred_margin", "mkt_margin", "margin")},
           "total": {"model_mae": round(float((B.pred_total - B.total).abs().mean()), 3),
                     "engine_mae": (round(float((B.engine_total - B.total).abs().mean()), 3) if "engine_total" in B else None),
                     "market_mae": round(float((B.total_line - B.total).abs().mean()), 3),
                     "model_corr": round(float(np.corrcoef(B.pred_total, B.total)[0, 1]), 3),
                     "market_corr": round(float(np.corrcoef(B.total_line, B.total)[0, 1]), 3),
                     "best_blend_w_model": blend("pred_total", "total_line", "total")},
           "ats": _ats(B, "edge", "ats_win", "ats_push"),
           "ou": _ats(B, "t_edge", "ou_win", "ou_push"),
           "cover_k": round(k, 4),
           "by_season": []}
    for s, x in B.groupby("season"):
        nx = x[~x.ats_push]; ox = x[~x.ou_push]
        out["by_season"].append({"season": int(s), "n": int(len(x)),
                                 "model_mae": round(float((x.pred_margin - x.margin).abs().mean()), 2),
                                 "market_mae": round(float((x.mkt_margin - x.margin).abs().mean()), 2),
                                 "ats_hit": round(float(nx.ats_win.mean()), 4),
                                 "ats_hit_edge3": round(float(nx[nx.edge.abs() >= 3].ats_win.mean()), 4),
                                 "n_edge3": int((nx.edge.abs() >= 3).sum()),
                                 "ou_hit": round(float(ox.ou_win.mean()), 4),
                                 "total_model_mae": round(float((x.pred_total - x.total).abs().mean()), 2),
                                 "total_market_mae": round(float((x.total_line - x.total).abs().mean()), 2)})
    return out


def run(F: pd.DataFrame | None = None):
    if F is None:
        F = pd.read_parquet(PROC / "features.parquet")
    B = walk_forward(F)
    B.to_parquet(PROC / "backtest.parquet", index=False)
    rep = grade(B)
    (PROC / "backtest.json").write_text(json.dumps(rep, indent=1))
    return B, rep


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fit-style", action="store_true")
    a = ap.parse_args()
    B, rep = run()
    print(json.dumps(rep, indent=1))
