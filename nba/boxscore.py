"""
nba/boxscore.py  —  projected box scores + the matchup page's history blocks
============================================================================
The NFL engine's matchup page ends in a projected box score: expected stat lines for every
available player, built from the same game projection as the board. This is the NBA one.

PROJECTED BOX (`project_team`)
  minutes     expected minutes (League.p_min, the state's EWMA) x P(plays) from the injury
              report, re-spread to 240 with a 40-minute cap per player (`_spread_minutes`).
  rates       per-minute rates from the player's last RATE_GAMES games, recency-weighted
              (RATE_DECAY per game back), shrunk to the league per-minute rate of his unit
              (G/W/B) with PRIOR_MIN minutes of prior, so a 3-game call-up isn't a star.
  game shape  one game, one number: points are scaled so the team sums to the board's
              projected team score; volume stats (shots, rebounds, assists, steals, blocks,
              turnovers) are scaled by the projected game pace over the team's own pace.
  Expected values: a Questionable player at P(plays)=.6 carries 60% of his minutes.

HISTORY (`recent_form`, `head_to_head`, `final_box`)
  Read the stored finals (games/players/lines parquet): last 10 games with ATS and O/U against
  the archived consensus line, the last meetings between the two teams, and the actual box
  score of any game that is already in the store (today's game appears after the next morning's
  full refresh).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from nba.config import RAW

RATE_GAMES = 25        # enough games to see a role; recent enough to catch a role change
RATE_DECAY = 0.93      # per game back: half weight ~10 games ago
PRIOR_MIN = 60         # minutes of unit-average prior (≈ 2 games for a starter)
MAX_MIN = 40.0
TOP_DOWN = 0.75       # share of minutes allocated starters-first when the rotation is over-full
STARTER_MIN = 26.0     # floor for a listed starter (NBA starters average ~30)         # nobody is projected past 40 minutes on an expected-value basis
STATS = ["pts", "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb", "reb",
         "ast", "stl", "blk", "tov", "pf"]
SCORING = {"pts", "fgm", "fg3m", "ftm"}          # scaled to the projected team score
VOLUME = set(STATS) - SCORING                     # scaled by projected pace / team pace

_CACHE: dict = {}


def _load():
    """games / players / lines parquet, cached on file mtimes (the full refresh rewrites them)."""
    files = [RAW / "games.parquet", RAW / "players.parquet", RAW / "lines.parquet"]
    sig = tuple(f.stat().st_mtime if f.exists() else 0 for f in files)
    if _CACHE.get("sig") != sig:
        g = pd.read_parquet(files[0])
        p = pd.read_parquet(files[1])
        l = pd.read_parquet(files[2]) if files[2].exists() else pd.DataFrame(columns=["game_id"])
        g = g.merge(l[["game_id", "spread_home", "total_line"]], on="game_id", how="left")
        g = g.sort_values(["date", "game_id"]).reset_index(drop=True)
        p = p[(p["dnp"] == 0) & (p["min"] > 0)].merge(g[["game_id", "date"]], on="game_id", how="inner")
        p = p.sort_values(["date", "game_id"])
        p["player_id"] = p["player_id"].astype(str)
        _CACHE.update(sig=sig, games=g, players=p, rates={})
    return _CACHE["games"], _CACHE["players"]


def _rates(asof: str) -> tuple[dict, dict]:
    """Per-player recency-weighted per-minute rates using games before `asof`, plus the
    league per-minute rate (the prior). Cached per date."""
    _, p = _load()
    if asof in _CACHE["rates"]:
        return _CACHE["rates"][asof]
    hist = p[p["date"] < asof]
    hist = hist[hist["date"] >= str(pd.Timestamp(asof) - pd.Timedelta(days=400))[:10]]
    lg = (hist[STATS].sum() / hist["min"].sum()).to_dict()
    last = hist.groupby("player_id", sort=False).tail(RATE_GAMES).copy()
    last["k"] = last.groupby("player_id").cumcount(ascending=False)
    last["w"] = RATE_DECAY ** last["k"]
    wm = last["w"] * last["min"]
    agg = last[STATS].mul(last["w"], axis=0).groupby(last["player_id"]).sum()
    agg["min"] = wm.groupby(last["player_id"]).sum()
    out = {}
    for pid, r in agg.iterrows():
        m = float(r["min"])
        out[pid] = {s: (float(r[s]) + PRIOR_MIN * lg[s]) / (m + PRIOR_MIN) for s in STATS}
    _CACHE["rates"][asof] = (out, lg)
    if len(_CACHE["rates"]) > 6:
        _CACHE["rates"].pop(next(iter(_CACHE["rates"])))
    return out, lg


def _proportional(m: dict) -> dict:
    """Scale to 240 with the per-player cap (water-filling)."""
    m = dict(m)
    for _ in range(10):
        free = {k: v for k, v in m.items() if v < MAX_MIN - 1e-9}
        fixed = sum(v for k, v in m.items() if k not in free)
        tot = sum(free.values())
        if tot <= 0:
            break
        f = (240.0 - fixed) / tot
        m.update({k: min(MAX_MIN, v * f) for k, v in free.items()})
        if abs(sum(m.values()) - 240.0) < 0.05:
            break
    return m


def _spread_minutes(exp: dict) -> dict:
    """Expected minutes -> 240. The recent rotation usually holds more than 240 expected
    minutes (deep-bench EWMAs count only the nights they played), and coaches cut from the
    bottom, so when it is over 240 the minutes go top-down (TOP_DOWN share) blended with a
    proportional share (the 10th man does play some nights). Under 240 (injuries), the healthy
    players absorb the gap proportionally, capped at MAX_MIN."""
    m = {k: v for k, v in exp.items() if v > 0}
    if sum(m.values()) <= 240.0:
        return _proportional(m)
    left, top = 240.0, {}
    for k, v in sorted(m.items(), key=lambda kv: -kv[1]):
        top[k] = min(v, MAX_MIN, left)
        left -= top[k]
    prop = _proportional(m)
    return {k: TOP_DOWN * top[k] + (1 - TOP_DOWN) * prop[k] for k in m}


def project_team(L, team: str, probs: dict, team_pts: float, game_pace: float, asof: str,
                 starters=None) -> dict:
    """Projected box for one team. `probs` = {player_id: P(plays)} for the rotation.
    A listed starter gets at least STARTER_MIN expected minutes before the re-spread (a bench
    player promoted into the five for an injured starter plays starter minutes)."""
    rates, lg = _rates(asof)
    st = set(starters or [])
    em = getattr(L, "exp_min", lambda p: L.p_min.get(p, 0.0))     # minutes limit on a return
    exp = {p: (max(em(p), STARTER_MIN) if p in st else em(p)) * pr
           for p, pr in probs.items()}
    mins = _spread_minutes(exp)
    rows = []
    for p, m in mins.items():
        r = rates.get(p, lg)
        rows.append({"player_id": p, "name": L.p_name.get(p, p), "role": L.role(p), "starter": p in st,
                     "pos": L.p_pos.get(p, ""), "p_play": probs.get(p, 1.0), "min": m,
                     **{s: r[s] * m for s in STATS}})
    if not rows:
        return {"players": [], "totals": {}}
    df = pd.DataFrame(rows)
    raw_pts = df["pts"].sum()
    k_pts = team_pts / raw_pts if raw_pts > 0 else 1.0
    team_pace = float(L.tget(team, "pace")) or game_pace
    k_vol = game_pace / team_pace if team_pace > 0 else 1.0
    for s in STATS:
        df[s] *= k_pts if s in SCORING else k_vol
    df = df.sort_values(["min", "pts"], ascending=False)
    tot = df[STATS + ["min"]].sum().to_dict()
    for d in [tot]:
        d["fg_pct"] = d["fgm"] / d["fga"] if d["fga"] else None
        d["fg3_pct"] = d["fg3m"] / d["fg3a"] if d["fg3a"] else None
        d["ft_pct"] = d["ftm"] / d["fta"] if d["fta"] else None
    df = df.sort_values(["starter", "min"], ascending=False)
    keep = ["player_id", "name", "role", "pos", "starter", "p_play", "min"] + STATS
    players = [{k: (round(float(v), 2) if isinstance(v, (float, np.floating)) else v) for k, v in r.items()}
               for r in df[keep].to_dict("records")]
    out_ = [{"name": L.p_name.get(p, p), "p_play": 0.0} for p, pr in probs.items() if pr <= 0]
    return {"players": players, "totals": {k: (round(float(v), 3) if v is not None else None) for k, v in tot.items()},
            "scale": {"pts": round(float(k_pts), 3), "pace": round(float(k_vol), 3)}, "out": out_}


def apply_model_minutes(board: dict, preds: dict) -> int:
    """Swap the box's re-spread minutes for the learned minutes model (props_model `med_min`:
    minutes if he plays, from his starter / bench minutes, who is missing, the spread and rest),
    times P(plays). Replayed on the 37 games of 2026-12-01..07 (773 players who played): MAE
    4.68 -> 4.35 min; the re-spread had deep bench 4.1 min low and rotation bench 2.2 high, the
    model +0.3 / -0.4 (starters unchanged, 3.9). No rescale to 240: minutes-if-he-plays x P(plays)
    sums to ~248 because deep bench who rarely play keep P = 1, and forcing 240 cost the starters
    a minute (MAE 4.35 -> 4.49). Non-starters are also scaled by P(gets in | dressed) from
    nba/appearance.py (2026-12-11: deep bench sat ~1 game in 6 and was projected +2.7 min high). Each player's stats move with his minutes; scoring is then
    rescaled so the team still scores the board's number. Started (locked) games are left alone."""
    n = 0
    try:                                       # P(gets in | dressed) for non-starters (nba/appearance.py)
        from nba import appearance
        app_m, app_P = appearance.load(), None
        if app_m is not None:
            app_P = appearance._frame()
    except Exception:
        app_m = None
    for g in board.get("games", []):
        box = g.get("box") or {}
        if g.get("locked") or "home" not in box:
            continue
        for side in ("home", "away"):
            t = box[side]
            ps = t.get("players", [])
            p_in = {}
            if app_m is not None:
                try:
                    p_in = appearance.live_probs(g[side], board["date"], [p.get("player_id") for p in ps
                                                  if not p.get("starter")], app_m, app_P)
                except Exception:
                    p_in = {}
            pts0 = sum(float(p.get("pts", 0) or 0) for p in ps)
            props_means = False
            for p in ps:
                pv = preds.get((str(g["game_id"]), str(p.get("player_id"))))
                if not pv or "med_min" not in pv:
                    continue
                pin = 1.0 if p.get("starter") else p_in.get(str(p.get("player_id")), 1.0)
                p["p_in"] = round(pin, 3)
                new = min(float(pv["med_min"]), 42.0) * float(p.get("p_play", 1.0) or 0.0) * pin
                old = float(p.get("min", 0) or 0)
                k = new / old if old > 0 else 0.0
                for s in STATS:
                    p[s] = round(float(p.get(s, 0) or 0) * k, 2)
                p["min"] = round(new, 2)
                # the four prop stats come straight from the props model's mean (the same number the
                # props page prices), times P(plays) x P(gets in), so the box never contradicts a prop.
                # 2026-12-23: Maxey's box said 1.9 threes, the prop model 2.3; on 655 lined props the box
                # sat on the other side of the line 41% of the time. The props model is the closer one:
                # 17,575 real lines MAE pts 4.90 vs box 4.99, reb 1.97 vs 2.03, ast 1.48 vs 1.51, threes
                # 1.07 vs 1.12; live 12-11..22 (3,831 graded props) better on all four too.
                e = float(p.get("p_play", 1.0) or 0.0) * pin
                for s, rel in (("pts", ("fgm", "fga", "ftm", "fta")), ("reb", ("oreb", "dreb")),
                               ("ast", ()), ("fg3m", ("fg3a",))):
                    mu = pv.get(f"mu_{s}")
                    if mu is None:
                        continue
                    cur, tgt = float(p.get(s, 0) or 0), float(mu) * e
                    for r_ in rel:
                        if cur > 0:
                            p[r_] = round(float(p.get(r_, 0) or 0) * tgt / cur, 2)
                    p[s] = round(tgt, 2)
                    props_means = True
                n += 1
            pts1 = sum(float(p.get("pts", 0) or 0) for p in ps)
            # points still add up to the board's team score: the props means alone summed 8-15 pts under it
            # (2026-12-23: box minutes sum ~230 and the props model runs ~0.4 pt low per player), which made
            # the box contradict the game score instead. Threes / rebounds / assists stay exactly the props
            # numbers; points (and FGM / FTM) are scaled like the old box.
            if pts1 > 0 and pts0 > 0:
                for p in ps:
                    for s in (SCORING - {"fg3m"} if props_means else SCORING):
                        p[s] = round(float(p.get(s, 0) or 0) * pts0 / pts1, 2)
            tot = {s: round(sum(float(p.get(s, 0) or 0) for p in ps), 3) for s in STATS + ["min"]}
            tot["fg_pct"] = tot["fgm"] / tot["fga"] if tot["fga"] else None
            tot["fg3_pct"] = tot["fg3m"] / tot["fg3a"] if tot["fg3a"] else None
            tot["ft_pct"] = tot["ftm"] / tot["fta"] if tot["fta"] else None
            t["totals"] = tot
            ps.sort(key=lambda p: (not p.get("starter"), -float(p.get("min", 0) or 0)))
            t["minutes_model"] = True
    return n


# ──── history blocks ─────────────────────────────────────────────────
def _team_view(g: pd.DataFrame, team: str) -> pd.DataFrame:
    """Each game from `team`'s side: score, opponent, margin, ATS and O/U results."""
    home = g["home"] == team
    v = pd.DataFrame({
        "game_id": g["game_id"], "date": g["date"], "season": g["season"],
        "home": home, "opp": np.where(home, g["away"], g["home"]),
        "pts": np.where(home, g["home_pts"], g["away_pts"]),
        "opp_pts": np.where(home, g["away_pts"], g["home_pts"]),
        "line": np.where(home, g["spread_home"], -g["spread_home"]),   # the team's own spread
        "total_line": g["total_line"],
    })
    v["margin"] = v["pts"] - v["opp_pts"]
    cov = v["margin"] + v["line"]
    v["ats"] = np.where(v["line"].isna(), None, np.where(cov > 0, "W", np.where(cov < 0, "L", "P")))
    t = v["pts"] + v["opp_pts"] - v["total_line"]
    v["ou"] = np.where(v["total_line"].isna(), None, np.where(t > 0, "O", np.where(t < 0, "U", "P")))
    return v


def _rec(col: pd.Series, w: str, l: str) -> dict:
    c = col.dropna()
    return {"w": int((c == w).sum()), "l": int((c == l).sum()), "p": int((c == "P").sum())}


def recent_form(team: str, before: str, n: int = 10) -> dict:
    g, _ = _load()
    g = g[((g["home"] == team) | (g["away"] == team)) & (g["date"] < before)]
    v = _team_view(g, team)
    season = int(v["season"].iloc[-1]) if len(v) else None
    cur = v[v["season"] == season] if season else v
    last = v.tail(n)
    rows = last.iloc[::-1].assign(
        res=lambda d: np.where(d["margin"] > 0, "W", "L")).to_dict("records")
    rows = [{k: (None if (isinstance(x, float) and np.isnan(x)) else (bool(x) if isinstance(x, np.bool_) else x))
             for k, x in r.items()} for r in rows]
    s = {"season": season, "games": len(cur),
         "w": int((cur["margin"] > 0).sum()), "l": int((cur["margin"] < 0).sum()),
         "ppg": round(float(cur["pts"].mean()), 1) if len(cur) else None,
         "opp_ppg": round(float(cur["opp_pts"].mean()), 1) if len(cur) else None,
         "ats": _rec(cur["ats"], "W", "L"), "ou": _rec(cur["ou"], "O", "U"),
         "home": {"w": int(((cur["margin"] > 0) & cur["home"]).sum()), "l": int(((cur["margin"] < 0) & cur["home"]).sum())},
         "away": {"w": int(((cur["margin"] > 0) & ~cur["home"]).sum()), "l": int(((cur["margin"] < 0) & ~cur["home"]).sum())},
         "last10": {"w": int((last["margin"] > 0).sum()), "l": int((last["margin"] < 0).sum()),
                    "net": round(float(last["margin"].mean()), 1) if len(last) else None,
                    "ats": _rec(last["ats"], "W", "L")}}
    return {"summary": s, "games": rows}


def head_to_head(home: str, away: str, before: str, n: int = 6) -> list:
    g, _ = _load()
    m = g[(((g["home"] == home) & (g["away"] == away)) | ((g["home"] == away) & (g["away"] == home)))
          & (g["date"] < before)].tail(n).iloc[::-1]
    return [{"game_id": r.game_id, "date": r.date, "home": r.home, "away": r.away,
             "home_pts": int(r.home_pts), "away_pts": int(r.away_pts),
             "spread_home": None if pd.isna(r.spread_home) else float(r.spread_home),
             "total_line": None if pd.isna(r.total_line) else float(r.total_line)} for r in m.itertuples()]


def final_box(game_id: str) -> dict | None:
    """Actual box score of a stored final, by team (starters first, then minutes)."""
    g, p = _load()
    row = g[g["game_id"] == str(game_id)]
    if row.empty:
        return None
    pl = p[p["game_id"] == str(game_id)].sort_values(["starter", "min"], ascending=False)
    r = row.iloc[0]
    out = {"game_id": str(game_id), "date": r["date"], "home": r["home"], "away": r["away"],
           "home_pts": int(r["home_pts"]), "away_pts": int(r["away_pts"]), "teams": {}}
    for t in (r["away"], r["home"]):
        d = pl[pl["team"] == t]
        cols = ["name", "pos", "starter", "min", "pts", "fgm", "fga", "fg3m", "fg3a", "ftm", "fta",
                "oreb", "dreb", "reb", "ast", "stl", "blk", "tov", "pf", "pm"]
        rows = [{k: (int(v) if isinstance(v, (np.integer,)) else (float(v) if isinstance(v, np.floating) else v))
                 for k, v in x.items()} for x in d[cols].to_dict("records")]
        tot = {k: float(d[k].sum()) for k in cols[3:] if k not in ("starter", "pm")}
        out["teams"][t] = {"players": rows, "totals": tot}
    return out
