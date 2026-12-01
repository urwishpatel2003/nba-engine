"""
nba/slate.py  —  one day's board: projections, matchup breakdown, market edges
=============================================================================
ONE GAME, ONE NUMBER (the NFL engine's rule): every page that shows a scheduled game reads
the board built here — never a second projection path.

For each game on the date:
  availability  rotation (played for the team in the last 21 days) x P(plays) from the
                ESPN injury report: Out 0, Doubtful .25, Questionable/Day-To-Day .6,
                Probable .95. Minutes are re-spread to 240 across who is left.
  projection    nba.state.League.snapshot -> nba.model.Engine (margin, total, components)
  market        Odds API consensus (median across books), else none
  edges         edge = pred_margin - (-spread_home);  t_edge = pred_total - total_line
  history       the backtest's hit rate for edges of that size, so every edge is shown
                next to what edges like it actually did out of sample

Flags: a side is flagged only when |edge| >= MIN_EDGE_SPREAD (totals: MIN_EDGE_TOTAL).
Backtest says those flags have NOT beaten -110 historically; the page says so too.
"""
from __future__ import annotations

import json
import re

import numpy as np
import pandas as pd

from nba.config import PROC
from nba.espn import season_of
from nba.state import ROLES
from nba.teams import TEAMS

MIN_EDGE_SPREAD = 4.0
MIN_EDGE_TOTAL = 7.0
STATUS_P = {"out": 0.0, "suspended": 0.0, "doubtful": 0.25, "questionable": 0.6,
            "day-to-day": 0.6, "probable": 0.95}


def play_prob(status: str, detail: str = "") -> float:
    s, d = (status or "").lower(), (detail or "").lower()
    if "out" == s or "ruled out" in d or " out for" in d or "will not play" in d or "won't play" in d:
        return 0.0
    for k in ("doubtful", "questionable", "probable"):
        if k in d:
            return STATUS_P[k]
    return STATUS_P.get(s, 1.0)


def availability(L, team: str, day, inj: pd.DataFrame) -> tuple[dict, list]:
    rot = L.rotation(team, day)
    probs = {p: 1.0 for p in rot}
    notes = []
    ti = inj[inj.team == team] if len(inj) else inj
    for r in ti.itertuples(index=False):
        p = play_prob(r.status, r.detail)
        pid = str(r.player_id)
        if pid in probs:
            probs[pid] = p
        notes.append({"player_id": pid, "name": r.name, "status": r.status, "p_play": p,
                      "detail": r.detail, "exp_min": round(L.p_min.get(pid, 0.0), 1),
                      "rating": round(L.rating(pid), 1) if pid in L.p_w else None})
    return probs, notes


def team_card(L, team: str, probs: dict) -> dict:
    """Players (rotation) and unit/style profile for the matchup page."""
    lg = L.lg
    players = sorted(({"name": L.p_name.get(p, p), "role": L.role(p), "pos": L.p_pos.get(p, ""),
                       "exp_min": round(L.p_min.get(p, 0.0), 1), "rating": round(L.rating(p), 1),
                       "p_play": probs.get(p, 1.0)} for p in probs), key=lambda x: -x["exp_min"])
    t = L.team[team]
    prof = {k: round(float(L.tget(team, k)), 4) for k in
            ("efg", "tov", "orb", "ftr", "par3", "defg", "dtov", "dorb", "dftr", "dpar3", "pace", "ortg", "drtg")}
    for r in ROLES:
        prof[f"off_{r}"] = round(float(L.tget(team, f"off_{r}")), 1)
        prof[f"def_{r}"] = round(float(L.tget(team, f"def_{r}")), 1)
    return {"team": team, "name": TEAMS.get(team, team), "players": players[:12], "profile": prof}


def _hit_rate(table: list, edge: float):
    best = None
    for row in table or []:
        if abs(edge) >= row["min_edge"]:
            best = row
    return best


def build_board(day, L, eng, sched: list[dict], inj: pd.DataFrame, odds: dict, backtest: dict | None) -> dict:
    from nba.odds import lookup
    day = pd.Timestamp(day).strftime("%Y-%m-%d")
    games = []
    for g in sched:
        H, A = g["home"], g["away"]
        if H not in TEAMS or A not in TEAMS:
            continue
        ph, nh = availability(L, H, day, inj)
        pa, na = availability(L, A, day, inj)
        meta = {"game_id": g["game_id"], "date": day, "season": season_of(day), "home": H, "away": A,
                "neutral": int(bool(g.get("neutral")))}
        f = L.snapshot(meta, ph, pa)
        F = pd.DataFrame([f])
        p = eng.predict(F).iloc[0]
        comp = eng.components(F).iloc[0]
        pm, pt = float(p.pred_margin), float(p.pred_total)
        comp["hfa"] = float(comp["hfa"]) + float(comp.pop("neutral"))   # venue = one number (0-ish when neutral)
        mk = lookup(odds, H, A) or {}
        sp, tl = mk.get("spread_home"), mk.get("total_line")
        row = {**{k: g.get(k) for k in ("game_id", "tip_utc", "status", "home_pts", "away_pts", "period")},
               "home": H, "away": A, "home_name": TEAMS[H], "away_name": TEAMS[A], "neutral": meta["neutral"],
               "pred_margin": round(pm, 1), "pred_total": round(pt, 1),
               "pred_home": round((pt + pm) / 2, 1), "pred_away": round((pt - pm) / 2, 1),
               "fair_spread_home": round(-pm, 1),
               "components": {k: round(float(v), 2) for k, v in comp.items()},
               "spread_home": sp, "total_line": tl, "n_books": mk.get("n_books"), "best": mk.get("best"),
               "ml_home": mk.get("ml_home"), "ml_away": mk.get("ml_away"),
               "units": {r: {"home": round(f[f"pos{r}_h"], 1), "away": round(f[f"pos{r}_a"], 1),
                             "talent_home": round(f[f"t{r}_h"], 2), "talent_away": round(f[f"t{r}_a"], 2)} for r in ROLES},
               "talent": {"home": round(f["talent_h"], 2), "away": round(f["talent_a"], 2),
                          "inj_home": round(f["inj_h"], 2), "inj_away": round(f["inj_a"], 2)},
               "context": {"rest_home": f["rest_h"], "rest_away": f["rest_a"], "b2b_home": f["b2b_h"],
                           "b2b_away": f["b2b_a"], "pace": round(f["pace"], 1)},
               "injuries": {"home": nh, "away": na},
               "cards": {"home": team_card(L, H, ph), "away": team_card(L, A, pa)}}
        if sp is not None:
            edge = pm - (-sp)
            side = H if edge > 0 else A
            line = sp if edge > 0 else -sp
            row.update({"edge": round(edge, 1), "pick_side": side, "pick_line": line,
                        "pick_flag": abs(edge) >= MIN_EDGE_SPREAD,
                        "edge_hist": _hit_rate((backtest or {}).get("ats"), edge)})
        if tl is not None:
            te = pt - tl
            row.update({"t_edge": round(te, 1), "pick_total": "OVER" if te > 0 else "UNDER",
                        "total_flag": abs(te) >= MIN_EDGE_TOTAL,
                        "t_edge_hist": _hit_rate((backtest or {}).get("ou"), te)})
        games.append(row)
    games.sort(key=lambda r: (r.get("tip_utc") or "", r["home"]))
    return {"date": day, "games": games, "built_at": pd.Timestamp.now(tz="UTC").isoformat(),
            "odds_fetched_at": odds.get("fetched_at"), "odds_remaining": odds.get("remaining"),
            "min_edge_spread": MIN_EDGE_SPREAD, "min_edge_total": MIN_EDGE_TOTAL}


def save_board(board: dict):
    d = PROC / "boards"
    d.mkdir(exist_ok=True)
    (d / f"{board['date']}.json").write_text(json.dumps(board, default=_js))


def load_board(day) -> dict | None:
    p = PROC / "boards" / f"{pd.Timestamp(day).strftime('%Y-%m-%d')}.json"
    return json.loads(p.read_text()) if p.exists() else None


def _js(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return str(o)
