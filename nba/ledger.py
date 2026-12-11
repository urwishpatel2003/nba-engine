"""
nba/ledger.py  —  the live record: every board row frozen at tip, graded on the final
===================================================================================
`record(board)` upserts each game of a board while it has NOT started (status
STATUS_SCHEDULED); once a game tips, its row is frozen and later boards never touch it.
`grade()` joins finals from data/raw/games.parquet and scores ATS / O-U against the line
that was on the board at the freeze. This is the honest forward test; the backtest is
the historical one.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from nba.config import PROC, RAW

PATH = PROC / "ledger.parquet"
COLS = ["game_id", "date", "home", "away", "tip_utc", "pred_margin", "pred_total", "spread_home",
        "total_line", "edge", "t_edge", "pick_side", "pick_line", "pick_flag", "pick_total", "total_flag",
        "ats_rank", "ou_rank", "updated_at"]
# set once, the first time a row has a line, and never overwritten: the "bet at first sight" view
OPEN_COLS = ["open_at", "open_spread", "open_total", "open_side", "open_total_side", "open_edge", "open_t_edge"]
# refreshed until tip: the best price on the model's lean across books (line shopping)
BEST_COLS = ["best_point", "best_price", "best_book", "best_t_point", "best_t_price", "best_t_book"]


def load() -> pd.DataFrame:
    return pd.read_parquet(PATH) if PATH.exists() else pd.DataFrame(columns=COLS)


def record(board: dict) -> int:
    led = load()
    frozen = set(led.loc[led.get("frozen", pd.Series(False, index=led.index)).astype(bool), "game_id"]) if len(led) else set()
    now = pd.Timestamp.now(tz="UTC").isoformat()
    prior = {r["game_id"]: r for r in led.to_dict("records")} if len(led) else {}
    rows = []
    for g in board["games"]:
        if g["game_id"] in frozen:
            continue
        r = {c: g.get(c) for c in COLS}
        r["date"] = board["date"]
        r["updated_at"] = now
        b = g.get("best") or {}
        sp = b.get("home") if g.get("pick_side") == g.get("home") else b.get("away")
        tp = b.get("over") if g.get("pick_total") == "OVER" else b.get("under")
        for pre, x in (("best_", sp), ("best_t_", tp)):
            x = x or {}
            r[pre + "point"], r[pre + "price"], r[pre + "book"] = x.get("point"), x.get("price"), x.get("book")
        prev = prior.get(g["game_id"], {})
        if prev.get("open_at"):
            r.update({c: prev.get(c) for c in OPEN_COLS})
        elif g.get("spread_home") is not None or g.get("total_line") is not None:
            r.update({"open_at": now, "open_spread": g.get("spread_home"), "open_total": g.get("total_line"),
                      "open_side": g.get("pick_side"), "open_total_side": g.get("pick_total"),
                      "open_edge": g.get("edge"), "open_t_edge": g.get("t_edge")})
        r["frozen"] = g.get("status") not in (None, "STATUS_SCHEDULED", "STATUS_POSTPONED")
        rows.append(r)
    if not rows:
        return 0
    new = pd.DataFrame(rows)
    led = pd.concat([led[~led.game_id.isin(new.game_id)], new], ignore_index=True)
    led.to_parquet(PATH, index=False)
    return len(rows)


def freeze_started(statuses: dict):
    """Mark rows whose game has tipped (status from the scoreboard) as frozen."""
    led = load()
    if not len(led):
        return
    started = {gid for gid, s in statuses.items() if s not in ("STATUS_SCHEDULED", "STATUS_POSTPONED")}
    led["frozen"] = led.get("frozen", False)
    led.loc[led.game_id.isin(started), "frozen"] = True
    led.to_parquet(PATH, index=False)


def grade() -> dict:
    led = load()
    if not len(led):
        return {"n": 0, "rows": []}
    g = pd.read_parquet(RAW / "games.parquet")[["game_id", "home_pts", "away_pts"]]
    x = led.merge(g, on="game_id", how="inner")
    if not len(x):
        return {"n": 0, "rows": []}
    x["margin"] = x.home_pts - x.away_pts
    x["total"] = x.home_pts + x.away_pts
    x["ats_res"] = x.margin + x.spread_home
    # object dtype: a push is None, and pandas 3 refuses None in a bool column
    x["ats_win"] = ((x.edge.astype(float) > 0) == (x.ats_res > 0)).astype(object)
    x.loc[(x.ats_res == 0) | x.spread_home.isna(), "ats_win"] = None
    x["ou_res"] = x.total - x.total_line
    x["ou_win"] = ((x.t_edge.astype(float) > 0) == (x.ou_res > 0)).astype(object)
    x.loc[(x.ou_res == 0) | x.total_line.isna(), "ou_win"] = None

    def rec(df, col):
        line = "spread_home" if col == "ats_win" else "total_line"
        d = df[df[col].notna() & df[line].notna()]
        w = int(d[col].astype(bool).sum())
        units = w * (100 / 110) - (len(d) - w)                # -110 on every pick
        return {"w": w, "l": int(len(d) - w), "pct": round(w / len(d), 4) if len(d) else None,
                "units": round(units, 2)}
    for c in ("ats_rank", "ou_rank", *OPEN_COLS, *BEST_COLS):
        if c not in x:
            x[c] = None
    num = lambda c: pd.to_numeric(x[c], errors="coerce")
    # closing line value, points, from the OPEN lean's side: + = the market moved to us after first sight
    home_open = x["open_side"] == x["home"]
    x["clv"] = np.where(home_open, num("open_spread") - x.spread_home, x.spread_home - num("open_spread"))
    x.loc[x["open_side"].isna() | num("open_spread").isna(), "clv"] = np.nan
    x["t_clv"] = np.where(x["open_total_side"] == "OVER", x.total_line - num("open_total"), num("open_total") - x.total_line)
    x.loc[x["open_total_side"].isna() | num("open_total").isna(), "t_clv"] = np.nan
    # line shopping: grade the lean at the best book's number and price
    pick_home = x["pick_side"] == x["home"]
    res_best = np.where(pick_home, x.margin + num("best_point"), -x.margin + num("best_point"))
    x["best_win"] = pd.Series(np.where(np.isnan(res_best), None, np.where(res_best > 0, True, np.where(res_best < 0, False, None))), index=x.index, dtype=object)
    over = x["pick_total"] == "OVER"
    t_best = np.where(over, x.total - num("best_t_point"), num("best_t_point") - x.total)
    x["best_t_win"] = pd.Series(np.where(np.isnan(t_best), None, np.where(t_best > 0, True, np.where(t_best < 0, False, None))), index=x.index, dtype=object)
    from nba.slate import MIN_EDGE_SPREAD, MIN_EDGE_TOTAL, MIN_EDGE_TOTAL_PLAY, TOTALS_MODEL_FROM   # Top Picks need the flag-level edge
    top_a = x[pd.to_numeric(x.ats_rank, errors="coerce").notna() & (x.edge.astype(float).abs() >= MIN_EDGE_SPREAD)]
    top_o = x[pd.to_numeric(x.ou_rank, errors="coerce").notna() & (x.t_edge.astype(float).abs() >= MIN_EDGE_TOTAL)
               & (x.date.astype(str) >= TOTALS_MODEL_FROM)]
    top_all = pd.concat([top_a.assign(_w=top_a.ats_win), top_o.assign(_w=top_o.ou_win)])
    x["ats_rank"] = x.ats_rank.where(x.index.isin(top_a.index), None)   # rows show only picks that count
    x["ou_rank"] = x.ou_rank.where(x.index.isin(top_o.index), None)
    tw = top_all["_w"].dropna()
    def units_at(df, wcol, pcol):
        d = df[df[wcol].notna() & pd.to_numeric(df[pcol], errors="coerce").notna()]
        if not len(d):
            return {"n": 0, "w": 0, "l": 0, "units": None}
        pr = pd.to_numeric(d[pcol])
        win_u = np.where(pr > 0, pr / 100, 100 / pr.abs())
        w = d[wcol].astype(bool)
        return {"n": int(len(d)), "w": int(w.sum()), "l": int((~w).sum()),
                "units": round(float(np.where(w, win_u, -1.0).sum()), 2)}

    def clv(df, col):
        v = pd.to_numeric(df[col], errors="coerce").dropna()
        return {"n": int(len(v)), "avg": round(float(v.mean()), 2) if len(v) else None,
                "beat": round(float((v > 0).mean()), 3) if len(v) else None,
                "lost": round(float((v < 0).mean()), 3) if len(v) else None}
    return {"n": int(len(x)),
            "clv_ats": clv(x, "clv"), "clv_ou": clv(x, "t_clv"),
            "clv_top_ats": clv(top_a, "clv"), "clv_top_ou": clv(top_o, "t_clv"),
            "best_ats": units_at(x, "best_win", "best_price"), "best_ou": units_at(x, "best_t_win", "best_t_price"),
            "best_top_ats": units_at(top_a, "best_win", "best_price"), "best_top_ou": units_at(top_o, "best_t_win", "best_t_price"),
            "top_ats": rec(top_a, "ats_win"), "top_ou": rec(top_o, "ou_win"),
            "top_all": {"w": int(tw.astype(bool).sum()), "l": int((~tw.astype(bool)).sum()),
                        "pct": round(float(tw.astype(bool).mean()), 4) if len(tw) else None,
                        "units": round(float(tw.astype(bool).sum() * (100 / 110) - (~tw.astype(bool)).sum()), 2)},
            "ats_all": rec(x, "ats_win"), "ats_flagged": rec(x[x.pick_flag.astype(bool)], "ats_win"),
            "ou_all": rec(x, "ou_win"),
            # the totals record that counts: leans under MIN_EDGE_TOTAL_PLAY are "no play" (no edge in the walk-forward)
            "ou_plays": rec(x[(x.t_edge.astype(float).abs() >= MIN_EDGE_TOTAL_PLAY) & (x.date.astype(str) >= TOTALS_MODEL_FROM)], "ou_win"), "ou_flagged": rec(x[x.total_flag.astype(bool)], "ou_win"),
            "margin_mae": round(float((x.pred_margin - x.margin).abs().mean()), 2),
            "market_mae": round(float((-x.spread_home - x.margin).abs().mean()), 2) if x.spread_home.notna().any() else None,
            "rows": x.sort_values("date", ascending=False).head(300)[
                ["date", "away", "home", "pred_margin", "spread_home", "edge", "pick_side", "pick_line", "pick_flag",
                 "pick_total", "ats_rank", "ou_rank", "open_spread", "clv", "open_total", "t_clv",
                 "best_point", "best_price", "best_book",
                 "pred_total", "total_line", "t_edge", "away_pts", "home_pts", "ats_win", "ou_win"]
            ].astype(object).where(lambda d: d.notna(), None).to_dict("records")}
