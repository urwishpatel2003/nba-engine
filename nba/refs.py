"""
nba/refs.py  —  referee crews (for totals)
=========================================
ESPN lists each game's three officials in the summary (`gameInfo.officials`), posted the morning
of the game. History: data/raw/officials.parquet (backfilled 2016-17 on) plus the `refs` column
that nba/espn.parse_summary now writes on every new final.

Per referee we keep, point in time: the sum of (total - closing total line) and of (free-throw
attempts - league average) over his games. A crew's features are the mean over its three refs of
those sums / (games + REF_K) — shrunk hard, a new ref reads as average. Walk-forward, a crew whose
games ran high on FTA leans over: top fifth of crews 52.8% overs, bottom fifth 48.8% (2018-19 on).
"""
from __future__ import annotations

import pandas as pd

from nba.config import RAW

REF_K = 60.0            # shrinkage in games (30 / 60 / 120 gave the same ordering; middle kept)
REF_FEATURES = ["ref_res", "ref_fta"]


def crews() -> pd.DataFrame:
    """game_id -> refs ("A|B|C") from the backfill and the games table."""
    parts = []
    p = RAW / "officials.parquet"
    if p.exists():
        parts.append(pd.read_parquet(p)[["game_id", "refs"]])
    g = pd.read_parquet(RAW / "games.parquet")
    if "refs" in g:
        parts.append(g[["game_id", "refs"]].dropna())
    if not parts:
        return pd.DataFrame(columns=["game_id", "refs"])
    c = pd.concat(parts)
    c = c[c.refs.fillna("") != ""]
    return c.drop_duplicates("game_id", keep="last")


def _names(s) -> list[str]:
    return [x for x in (s or "").split("|") if x][:3]


def crew_features(table: dict, crew) -> dict:
    """Features for one crew from a ref table {ref: (sum_res, n, sum_fta_dev)}."""
    names = _names(crew) if isinstance(crew, str) else list(crew or [])[:3]
    if not names:
        return {"ref_res": 0.0, "ref_fta": 0.0}
    s = [table.get(n, (0.0, 0, 0.0)) for n in names]
    return {"ref_res": sum(a / (n + REF_K) for a, n, _ in s) / len(s),
            "ref_fta": sum(f / (n + REF_K) for _, n, f in s) / len(s)}


def history() -> tuple[pd.DataFrame, dict]:
    """(point-in-time crew features per stored game, the ref table after every stored final)."""
    g = pd.read_parquet(RAW / "games.parquet")
    l = pd.read_parquet(RAW / "lines.parquet")[["game_id", "total_line"]]
    d = g.drop(columns=[c for c in ("refs",) if c in g]).merge(crews(), on="game_id").merge(l, on="game_id", how="left")
    d = d.sort_values(["date", "game_id"])
    d["res"] = d.home_pts + d.away_pts - d.total_line
    d["fta"] = d.home_fta + d.away_fta
    lg = float(d.fta[d.fta > 0].mean())
    table, rows = {}, []
    for _, x in d.groupby("date", sort=True):
        for r in x.itertuples():                 # the whole day's crews before any of its results
            rows.append({"game_id": r.game_id, **crew_features(table, r.refs)})
        for r in x.itertuples():
            if r.res != r.res or not r.fta:
                continue
            for n in _names(r.refs):
                a, k, f = table.get(n, (0.0, 0, 0.0))
                table[n] = (a + r.res, k + 1, f + (r.fta - lg))
    return pd.DataFrame(rows), table
