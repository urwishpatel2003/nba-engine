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

import pandas as pd

from nba.config import PROC, RAW

PATH = PROC / "ledger.parquet"
COLS = ["game_id", "date", "home", "away", "tip_utc", "pred_margin", "pred_total", "spread_home",
        "total_line", "edge", "t_edge", "pick_side", "pick_line", "pick_flag", "pick_total", "total_flag",
        "ats_rank", "ou_rank", "updated_at"]


def load() -> pd.DataFrame:
    return pd.read_parquet(PATH) if PATH.exists() else pd.DataFrame(columns=COLS)


def record(board: dict) -> int:
    led = load()
    frozen = set(led.loc[led.get("frozen", pd.Series(False, index=led.index)).astype(bool), "game_id"]) if len(led) else set()
    now = pd.Timestamp.now(tz="UTC").isoformat()
    rows = []
    for g in board["games"]:
        if g["game_id"] in frozen:
            continue
        r = {c: g.get(c) for c in COLS}
        r["date"] = board["date"]
        r["updated_at"] = now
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
    for c in ("ats_rank", "ou_rank"):
        if c not in x:
            x[c] = None
    top_a = x[pd.to_numeric(x.ats_rank, errors="coerce").notna()]
    top_o = x[pd.to_numeric(x.ou_rank, errors="coerce").notna()]
    top_all = pd.concat([top_a.assign(_w=top_a.ats_win), top_o.assign(_w=top_o.ou_win)])
    tw = top_all["_w"].dropna()
    return {"n": int(len(x)),
            "top_ats": rec(top_a, "ats_win"), "top_ou": rec(top_o, "ou_win"),
            "top_all": {"w": int(tw.astype(bool).sum()), "l": int((~tw.astype(bool)).sum()),
                        "pct": round(float(tw.astype(bool).mean()), 4) if len(tw) else None,
                        "units": round(float(tw.astype(bool).sum() * (100 / 110) - (~tw.astype(bool)).sum()), 2)},
            "ats_all": rec(x, "ats_win"), "ats_flagged": rec(x[x.pick_flag.astype(bool)], "ats_win"),
            "ou_all": rec(x, "ou_win"), "ou_flagged": rec(x[x.total_flag.astype(bool)], "ou_win"),
            "margin_mae": round(float((x.pred_margin - x.margin).abs().mean()), 2),
            "market_mae": round(float((-x.spread_home - x.margin).abs().mean()), 2) if x.spread_home.notna().any() else None,
            "rows": x.sort_values("date", ascending=False).head(300)[
                ["date", "away", "home", "pred_margin", "spread_home", "edge", "pick_side", "pick_line", "pick_flag",
                 "pick_total", "ats_rank", "ou_rank",
                 "pred_total", "total_line", "t_edge", "away_pts", "home_pts", "ats_win", "ou_win"]
            ].astype(object).where(lambda d: d.notna(), None).to_dict("records")}
