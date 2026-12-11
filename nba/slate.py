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
from nba.state import ROLES, STYLE_KEYS
from nba.teams import TEAMS

TOP_ATS = 3            # daily Top Picks: at most N spread edges >= MIN_EDGE_SPREAD ...
TOP_OU = 3             # ... and N total edges >= MIN_EDGE_TOTAL (biggest |edge| first; needs a line)
MIN_EDGE_SPREAD = 4.0
TOTALS_MODEL_FROM = "2026-12-02"   # market-anchored totals start here; older total edges were engine-scale
MIN_EDGE_TOTAL_PLAY = 2.0   # below this a total lean is "no play": walk-forward |edge| < 2 hit 50.8% (n=7,880),
                            # under the 52.4% break-even; >= 2 hit 53.9% (n=2,007). Live 12-01..12-10: leans < 2
                            # went 14-24, edges >= 2 7-7. Top Picks still need MIN_EDGE_TOTAL.
MIN_EDGE_TOTAL = 3.0    # Uvi's choice 2026-12-02 on the market-anchored total: 3+ edges 58% O/U held out
RETURN_MIN = 8.0       # a returning player must have been a real rotation piece (exp. minutes)
LIVE_OK = (None, "STATUS_SCHEDULED", "STATUS_POSTPONED")   # statuses that are still priced live
RETURN_P = 0.75        # depth-chart starter back from injury, no status listed: likely, not sure
MARGIN_SD = 13.4       # sd of actual - predicted margin out of sample (MAE 10.7 x 1.25)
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


def availability(L, team: str, day, inj: pd.DataFrame, lu: dict | None = None) -> tuple[dict, list]:
    """P(plays) for the team's rotation. Order of evidence: the game's ACTIVE list once ESPN
    posts it (~30-60 min before tip; not on it = inactive, on it = dressed), else the injury
    report. A projected starter (active list or depth chart) who is not in the recent rotation
    (back from injury) is added: P=1 when dressed, else his injury-report P, else RETURN_P."""
    rot = L.rotation(team, day)
    probs = {p: 1.0 for p in rot}
    notes = []
    ti = inj[inj.team == team] if len(inj) else inj
    inj_p = {}
    for r in ti.itertuples(index=False):
        p = play_prob(r.status, r.detail)
        pid = str(r.player_id)
        inj_p[pid] = p
        if pid in probs:
            probs[pid] = p
        notes.append({"player_id": pid, "name": r.name, "status": r.status, "p_play": p,
                      "detail": r.detail, "exp_min": round(L.p_min.get(pid, 0.0), 1),
                      "rating": round(L.rating(pid), 1) if pid in L.p_w else None})
    lu = lu or {}
    known = lambda pid: pid in L.p_last and L.p_min.get(pid, 0) >= RETURN_MIN
    if lu.get("posted"):
        active = set(lu.get("active", []))
        for pid in list(probs):
            if pid not in active:
                if probs[pid] > 0:
                    notes.append({"player_id": pid, "name": L.p_name.get(pid, pid), "status": "Inactive",
                                  "p_play": 0.0, "detail": "not on tonight's active list",
                                  "exp_min": round(L.p_min.get(pid, 0.0), 1), "rating": round(L.rating(pid), 1)})
                probs[pid] = 0.0
            elif probs[pid] > 0:
                probs[pid] = 1.0                       # dressed: questionable/probable resolved
        for pid in active - set(probs):
            if known(pid) and inj_p.get(pid, 1.0) > 0:
                probs[pid] = 1.0
    for pid in lu.get("starters", []):
        if pid not in probs and known(pid):
            probs[pid] = 1.0 if lu.get("posted") else inj_p.get(pid, RETURN_P)
    return probs, notes


def _absence_cost(L, eng, meta, ph, pa, pm, nh, na) -> dict:
    """What each team's absences cost tonight, in points of margin: tonight's projection vs the
    same game with that team's rotation fully available. The board's "lineup" bar is home minus
    away, so two short-handed teams can net to ~0; this shows each side on its own. A player out
    longer than the rotation window (21 days) is not in the rotation at all: his absence is
    already in the team's recent ratings (and the line), so it is listed as "priced in"."""
    def margin(h, a):
        return float(eng.predict(pd.DataFrame([L.snapshot(meta, h, a)])).pred_margin.iloc[0])
    out = {}
    for side, probs, notes, sign in (("home", ph, nh, 1), ("away", pa, na, -1)):
        full = {k: 1.0 for k in probs}
        alt = margin(full, pa) if side == "home" else margin(ph, full)
        cost = sign * (alt - pm)                    # points this team loses to its absences
        missing = [{"name": n["name"], "status": n["status"], "p_play": n["p_play"], "exp_min": n.get("exp_min"),
                    "priced_in": n["player_id"] not in probs}
                   for n in notes if n.get("p_play", 1) < 1]
        out[side] = {"pts": round(cost, 1), "players": missing}
    return out


def _lineup_view(L, lu: dict) -> dict:
    return {"posted": bool(lu.get("posted")), "source": lu.get("starters_src"),
            "starters": [{"player_id": p, "name": L.p_name.get(p, p), "role": L.role(p) if p in L.p_w else ""}
                         for p in lu.get("starters", [])]}


def team_card(L, team: str, probs: dict, starters=None) -> dict:
    """Players (rotation) and unit/style profile for the matchup page."""
    lg = L.lg
    st = set(starters or [])
    players = sorted(({"name": L.p_name.get(p, p), "role": L.role(p), "pos": L.p_pos.get(p, ""),
                       "exp_min": round(L.exp_min(p), 1), "rating": round(L.rating(p), 1),
                       "pm": (round(getattr(L, "rapm", {})[str(p)], 1) if str(p) in getattr(L, "rapm", {}) else None),
                       "p_play": probs.get(p, 1.0), "starter": p in st} for p in probs),
                     key=lambda x: (not x["starter"], -x["exp_min"]))
    t = L.team[team]
    prof = {k: round(float(L.tget(team, k)), 4) for k in
            (*STYLE_KEYS, *("d" + k for k in STYLE_KEYS), "pace", "ortg", "drtg")}
    for r in ROLES:
        prof[f"off_{r}"] = round(float(L.tget(team, f"off_{r}")), 1)
        prof[f"def_{r}"] = round(float(L.tget(team, f"def_{r}")), 1)
    return {"team": team, "name": TEAMS.get(team, team), "players": players[:15], "profile": prof}


def _team_sd(L) -> dict:
    """Spread of each style stat across the 30 teams right now (offense and defense pooled),
    so the page can say how unusual a clash is."""
    out = {}
    for k in STYLE_KEYS:
        v = [float(L.tget(t, k)) for t in TEAMS if t in L.team] + [float(L.tget(t, "d" + k)) for t in TEAMS if t in L.team]
        out[k] = round(float(np.std(v)) or 1e-6, 5)
    return out


def _hit_rate(table: list, edge: float):
    best = None
    for row in table or []:
        if abs(edge) >= row["min_edge"]:
            best = row
    return best


def _schedule_spots(sched: list, upcoming: list | None) -> dict:
    """Schedule / travel context per game (nba.schedule) from stored finals + the scoreboards
    in hand. Shown on the page; the backtest found the line already prices these (see CLAUDE.md)."""
    from nba.schedule import features
    from nba.boxscore import _load
    g, _ = _load()
    rows = [{"game_id": str(x["game_id"]), "date": str(x.get("date") or (x.get("tip_utc") or "")[:10]),
             "home": x["home"], "away": x["away"]} for x in (upcoming or []) + sched]
    allg = pd.concat([g[["game_id", "date", "home", "away"]].tail(4000), pd.DataFrame(rows)], ignore_index=True)
    f = features(allg.drop_duplicates("game_id", keep="last"))
    return {str(r["game_id"]): r for r in f.to_dict("records")}


def build_board(day, L, eng, sched: list[dict], inj: pd.DataFrame, odds: dict, backtest: dict | None,
                lineups: dict | None = None, upcoming: list | None = None) -> dict:
    from nba.odds import lookup
    from nba.boxscore import project_team
    from math import erf, sqrt
    day = pd.Timestamp(day).strftime("%Y-%m-%d")
    net = {t: float(L.tget(t, "ortg") - L.tget(t, "drtg")) for t in TEAMS if t in L.team}
    rank = {t: i + 1 for i, t in enumerate(sorted(net, key=lambda t: -net[t]))}

    def tinfo(t, g, side):
        return {"logo": g.get(f"{side}_logo") or f"https://a.espncdn.com/i/teamlogos/nba/500/{t.lower()}.png",
                "color": ("#" + g[f"{side}_color"]) if g.get(f"{side}_color") else None,
                "record": g.get(f"{side}_rec"),
                "net": round(net.get(t, 0.0), 1), "net_rank": rank.get(t),
                "ortg": round(float(L.tget(t, "ortg")), 1), "drtg": round(float(L.tget(t, "drtg")), 1)}

    try:
        spots = _schedule_spots(sched, upcoming)
    except Exception as e:
        print(f"schedule spots failed: {e}", flush=True)
        spots = {}
    # A game's number locks at tip: once it has started, keep the row from the last board built
    # before (the closing line and the pre-tip projection) and only update the live score. Without
    # this every refresh / redeploy re-priced started games off in-play odds and the refit model.
    prev = {str(r["game_id"]): r for r in ((load_board(day) or {}).get("games") or [])}
    games = []
    for g in sched:
        H, A = g["home"], g["away"]
        if H not in TEAMS or A not in TEAMS:
            continue
        old = prev.get(str(g["game_id"]))
        if old is not None and g.get("status") not in LIVE_OK:
            games.append({**old, **{k: g.get(k) for k in ("status", "home_pts", "away_pts", "period")},
                          "locked": True})
            continue
        lu = (lineups or {}).get(str(g["game_id"]), {})
        ph, nh = availability(L, H, day, inj, lu.get(H))
        pa, na = availability(L, A, day, inj, lu.get(A))
        meta = {"game_id": g["game_id"], "date": day, "season": season_of(day), "home": H, "away": A,
                "neutral": int(bool(g.get("neutral")))}
        f = L.snapshot(meta, ph, pa)
        F = pd.DataFrame([f])
        p = eng.predict(F).iloc[0]
        absence = _absence_cost(L, eng, meta, ph, pa, float(p.pred_margin), nh, na)
        comp = eng.components(F).iloc[0]
        pm, pt = float(p.pred_margin), float(p.pred_total)
        comp["hfa"] = float(comp["hfa"]) + float(comp.pop("neutral"))   # venue = one number (0-ish when neutral)
        mk = lookup(odds, H, A) or {}
        sp, tl = mk.get("spread_home"), mk.get("total_line")
        engine_total = pt
        crew = g.get("refs") or ""
        if tl is not None and getattr(eng, "totals", None) is not None:
            from nba.refs import crew_features
            F2 = F.assign(total_line=float(tl), **crew_features(getattr(L, "ref_table", {}) or {}, crew))
            pt = float(eng.totals.predict(F2)[0])      # market total + modeled miss (nba/totals.py)
        row = {**{k: g.get(k) for k in ("game_id", "tip_utc", "status", "home_pts", "away_pts", "period")},
               "home": H, "away": A, "home_name": TEAMS[H], "away_name": TEAMS[A], "neutral": meta["neutral"],
               "teams": {"home": tinfo(H, g, "home"), "away": tinfo(A, g, "away")},
               "pred_margin": round(pm, 1), "pred_total": round(pt, 1), "engine_total": round(engine_total, 1),
               "refs": crew,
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
               "injuries": {"home": nh, "away": na}, "absence": absence,
               "league": {k: round(float(L.base(k)), 4) for k in (*STYLE_KEYS, "pace")},
               "spots": {k: (round(float(v), 1) if isinstance(v, float) else v)
                         for k, v in (spots.get(str(g["game_id"])) or {}).items() if k != "game_id"},
               "league_sd": _team_sd(L),
               "home_win_prob": round(0.5 * (1 + erf(pm / (MARGIN_SD * sqrt(2)))), 3),
               "lineups": {s_: _lineup_view(L, (lu.get(t) or {})) for s_, t in (("home", H), ("away", A))},
               "cards": {"home": team_card(L, H, ph, (lu.get(H) or {}).get("starters")),
                         "away": team_card(L, A, pa, (lu.get(A) or {}).get("starters"))}}
        try:
            st_h, st_a = (lu.get(H) or {}).get("starters", []), (lu.get(A) or {}).get("starters", [])
            row["box"] = {"home": project_team(L, H, ph, (pt + pm) / 2, f["pace"], day, st_h),
                          "away": project_team(L, A, pa, (pt - pm) / 2, f["pace"], day, st_a)}
        except Exception as e:
            row["box"] = {"error": str(e)}
        if sp is not None:
            edge = pm - (-sp)
            side = H if edge > 0 else A
            line = sp if edge > 0 else -sp
            row.update({"edge": round(edge, 1), "pick_side": side, "pick_line": line,
                        "pick_flag": abs(edge) >= MIN_EDGE_SPREAD,
                        "edge_hist": _hit_rate((backtest or {}).get("ats"), edge),
                        "band_hit": round(band_hit((backtest or {}).get("ats"), edge), 3)})
        if tl is not None:
            te = pt - tl
            row.update({"t_edge": round(te, 1), "pick_total": "OVER" if te > 0 else "UNDER",
                        "total_flag": abs(te) >= MIN_EDGE_TOTAL,
                        "total_play": abs(te) >= MIN_EDGE_TOTAL_PLAY,
                        "t_edge_hist": _hit_rate((backtest or {}).get("ou"), te),
                        "t_band_hit": round(band_hit((backtest or {}).get("ou"), te), 3)})
        games.append(row)
    rank_picks(games, day, backtest)
    games.sort(key=lambda r: (r.get("tip_utc") or "", r["home"]))
    return {"date": day, "games": games, "built_at": pd.Timestamp.now(tz="UTC").isoformat(),
            "odds_fetched_at": odds.get("fetched_at"), "odds_remaining": odds.get("remaining"),
            "min_edge_spread": MIN_EDGE_SPREAD, "min_edge_total": MIN_EDGE_TOTAL,
            "min_edge_total_play": MIN_EDGE_TOTAL_PLAY}


PICK_PRIOR_N = 200     # band hit rates shrink to 50% with this many pseudo-games (a 30-game band barely moves)


def band_hit(table: list | None, edge: float) -> float:
    """Backtest hit rate of the |edge| BAND this edge falls in (the backtest table is cumulative,
    edge >= lo; differencing gives each band), shrunk to 50%. Used to rank Top Picks: in the
    walk-forward the 3-5 pt band covered more often than 5+ (big edges are often a model miss)."""
    rows = sorted(table or [], key=lambda r: r["min_edge"])
    for i, r in enumerate(rows):
        hi = rows[i + 1] if i + 1 < len(rows) else None
        if hi is None or abs(edge) < hi["min_edge"]:
            if abs(edge) < r["min_edge"]:
                return 0.5
            n = r["n"] - (hi["n"] if hi else 0)
            w = r["n"] * r["hit"] - (hi["n"] * hi["hit"] if hi else 0)
            return (w + 0.5 * PICK_PRIOR_N) / (n + PICK_PRIOR_N)
    return 0.5


def rank_picks(games: list, day: str, backtest: dict | None = None):
    """Daily Top Picks. A pick locks with its game at tip: games already frozen in the ledger
    keep the rank they had (or none), and only the slots they don't hold are filled from games that
    haven't started and clear the lean floor (spread edge >= MIN_EDGE_SPREAD, total edge >=
    MIN_EDGE_TOTAL; Uvi's rule, 2026-12-01), biggest |edge| first. So an early tip can't be re-ranked away afterwards, and a
    day never has more than TOP_ATS / TOP_OU picks."""
    from nba import ledger
    led = ledger.load()
    fz = led[(led["date"] == day) & led["frozen"].fillna(False).astype(bool)] if len(led) and "frozen" in led else led.iloc[0:0]
    frozen = {str(r.game_id): r for r in fz.itertuples()} if len(fz) else {}
    for kind, ecol, rcol, n in (("ats", "edge", "ats_rank", TOP_ATS), ("ou", "t_edge", "ou_rank", TOP_OU)):
        held = set()
        for g in games:
            r = frozen.get(str(g["game_id"]))
            if r is not None:
                rk = getattr(r, rcol, None)
                e = getattr(r, ecol, None)
                ok = (e is not None and e == e and abs(float(e)) >= (MIN_EDGE_SPREAD if kind == "ats" else MIN_EDGE_TOTAL)
                      and (kind == "ats" or day >= TOTALS_MODEL_FROM))
                g[rcol] = int(rk) if rk is not None and rk == rk and ok else None   # locked picks below the floor drop out
                if g[rcol]:
                    held.add(g[rcol])
        free = [k for k in range(1, n + 1) if k not in held]
        cand = sorted((g for g in games if str(g["game_id"]) not in frozen and g.get(ecol) is not None
                       and abs(g[ecol]) >= (MIN_EDGE_SPREAD if kind == "ats" else MIN_EDGE_TOTAL)
                       and g.get("status") in (None, "STATUS_SCHEDULED")),
                      key=lambda g: -abs(g[ecol]))
        for g in games:
            if str(g["game_id"]) not in frozen:
                g[rcol] = None
        # fill the free slots in rank order (a later tip can outrank an earlier one)
        for slot, g in zip(free, cand):
            g[rcol] = slot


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
