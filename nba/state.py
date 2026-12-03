"""
nba/state.py  —  point-in-time engine state: squad talent, positional units, styles
====================================================================================
Walks every game in date order and keeps three layers of team/player state, exactly
like the NFL engine's squad + units + styles split — but rebuilt GAME BY GAME so every
feature a game sees was known before tip (no leakage; same-day games never see each
other's results).

1. SQUAD TALENT (players)                         ~ nfl ml/squad.py
   Each player carries a minutes-weighted EWMA of his per-36 impact:
       impact36 = 36 * (GameScore + 0.2 * plus/minus) / minutes
   GameScore is Hollinger's box formula; the +/- term is a small nod to defense the box
   can't see. Ratings are shrunk toward a replacement prior (REPL_36) by PRIOR_MIN minutes,
   so a 40-minute sample can't make a star. Each player also carries expected minutes
   (EWMA of minutes when active). A team's talent for a game = minutes-weighted mean impact
   of the players AVAILABLE for it, with expected minutes rescaled to 240.
   Backtest availability = the players who actually played (the pregame injury report is
   not archived); live availability = rotation minus the ESPN injury report's Out list.

2. POSITION vs POSITION (units)                   ~ nfl ml/matchup_engine.py
   Players are bucketed into G (ball handlers), W (wings), B (bigs) from ESPN position
   plus their own cumulative rebound/3PA profile (an ESPN "F" who rebounds like a center
   is a big). Per team we track, per 100 possessions:
       off_<role>  points scored by that role
       def_<role>  points ALLOWED to the opponent's same role
   and the league mean for each role. The role matchup projects
       E_role = L_role + (off_role[team] - L_role) + (def_role[opp] - L_role)
   plus each side's role TALENT (available players only) vs the league.

3. PLAYING STYLE (four factors + pace)             ~ nfl engine/styles.py
   Offense: eFG%, TOV%, OREB%, FT rate, 3PA rate, pace. Defense: the same factors ALLOWED.
   Style matchup = offense factor vs the opponent's allowed factor (additive vs league),
   mapped to points per possession by a linear four-factor model, times expected pace
   (home pace + away pace - league pace).

Plus opponent-adjusted offensive/defensive ratings, rest days and back-to-backs.

Season rollover regresses team EWMAs 1/3 toward the league and halves players' rating
weight (aging, role changes), so October leans on squad talent, as the NFL engine does.

Usage:
  python -m nba.state            # build data/processed/features.parquet
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np
import pandas as pd

from nba.config import RAW, PROC

ROLES = ("G", "W", "B")

# ──── tuned constants (each with its reason) ─────────────────────────
PLAYER_DECAY = 0.98     # per game played: half-life ~35 games — talent is sticky; grid-searched (backtest corr .477 vs .476 at .96)
PRIOR_MIN = 250.0       # minutes of replacement-level prior: ~8 full games before data dominates
STYLE_KEYS = ("efg", "tov", "orb", "ftr", "par3", "fg3p", "fg2p", "ftp", "astr", "blkr", "stlr")
EXTRA0 = {"fg3p": 0.36, "fg2p": 0.53, "ftp": 0.78, "astr": 0.60, "blkr": 0.08, "stlr": 0.08}  # starting league values
CLASH_KEYS = ("par3", "fg3p", "fg2p", "orb", "tov", "ftr", "astr", "blkr", "stlr")
VAL_MAX_MIN = 40.0      # expected-minutes cap inside `value`
VAL_ALPHA = 0.10        # value norm EWMA: same half-life (~7 games) as the team ratings it corrects
REPL_36 = 9.0           # impact36 of a fringe-rotation player (≈ 20th-pct of rotation players)
MIN_ALPHA = 0.30        # expected-minutes EWMA: reacts within ~3 games to a role change
TEAM_ALPHA = 0.10       # team style/unit EWMA: half-life ~7 games; faster windows helped totals (corr .34 vs .33) at no margin cost
LEAGUE_ALPHA = 0.01     # league environment drifts slowly (per team-game)
SEASON_REGRESS = 1 / 3  # team EWMAs regress 1/3 to the league each October
# First game back from an absence: minutes vs the pre-absence EWMA, by team games missed (all
# player-games 2016-26 with a 20+ min EWMA: 1 missed .977, 2-3 .931, 4-7 .889, 8-15 .817, 16+ .748;
# back to ~.99 by the 4th game, which the minutes EWMA itself picks up).
RETURN_MIN_FACTOR = ((16, 0.75), (8, 0.82), (4, 0.89), (2, 0.93), (1, 0.98))
NEW_PLAYER_MIN = 12.0   # expected minutes for a player with no history (debut / call-up)


def gamescore(r) -> float:
    return (r["pts"] + 0.4 * r["fgm"] - 0.7 * r["fga"] - 0.4 * (r["fta"] - r["ftm"])
            + 0.7 * r["oreb"] + 0.3 * r["dreb"] + r["stl"] + 0.7 * r["ast"] + 0.7 * r["blk"]
            - 0.4 * r["pf"] - r["tov"])


def base_role(pos: str) -> str:
    p = (pos or "").upper()
    if p in ("G", "PG", "SG"):
        return "G"
    if p in ("C", "FC", "C-F"):
        return "B"
    return "W"                       # F / SF / PF / GF / unknown -> wing until stats say big


def stat_role(pos: str, cum: dict) -> str:
    """Role from ESPN position refined by the player's own history (needs 150+ minutes)."""
    r = base_role(pos)
    m = cum.get("min", 0.0)
    if m < 150:
        return r
    reb36 = 36 * cum["reb"] / m
    blk36 = 36 * cum["blk"] / m
    ast36 = 36 * cum["ast"] / m
    three_share = cum["fg3a"] / max(1.0, cum["fga"])
    if r == "W" and (reb36 >= 9.0 or (blk36 >= 1.4 and three_share < 0.30)):
        return "B"
    if r == "W" and ast36 >= 6.5 and reb36 < 6.5:
        return "G"                   # a point forward is a ball handler
    if r == "B" and three_share > 0.40 and reb36 < 8.0:
        return "W"                   # stretch "center" who plays like a wing
    return r


_ROW_TYPES = {}


def _rows(df: pd.DataFrame) -> list:
    """Rows as namedtuples, built column-wise. pandas 3's itertuples indexes every cell
    (~30x slower); on Railway's CPU that took the daily rebuild from minutes to ~50."""
    if isinstance(df, list):                         # already rows (state.build passes them)
        return df
    if df is None or not len(df):
        return []
    cols = tuple(df.columns)
    T = _ROW_TYPES.get(cols)
    if T is None:
        from collections import namedtuple
        T = _ROW_TYPES[cols] = namedtuple("Row", cols, rename=True)
    return [T(*v) for v in zip(*(df[c].tolist() for c in cols))]


def _fdict():
    return defaultdict(float)


def possessions(fga, oreb, tov, fta):
    return fga - oreb + tov + 0.44 * fta


class League:
    """All mutable state. `snapshot()` reads it for a game; `update()` writes a final."""

    STYLE = ("efg", "tov", "orb", "ftr", "par3", "pace", "ortg", "drtg")

    def __init__(self):
        self.p_w = defaultdict(float)       # player rating weight (decayed minutes)
        self.p_v = defaultdict(float)       # player rating value*weight
        self.p_min = {}                     # expected minutes when active
        self.p_team = {}                    # last team
        self.p_pos = {}
        self.p_name = {}
        self.p_last = {}                    # last date played
        self.p_cum = defaultdict(_fdict)
        self.team = defaultdict(dict)       # team -> {stat: ewma}
        self.lg = {"efg": 0.54, "tov": 0.13, "orb": 0.25, "ftr": 0.20, "par3": 0.39, **EXTRA0,
                   "pace": 99.0, "ortg": 115.0, "drtg": 115.0,
                   **{f"off_{r}": 115.0 / 3 for r in ROLES}, "impact36": 13.0}
        self.last_game = {}                 # team -> date
        self.gp = defaultdict(int)          # team -> games this season
        self.talent_ewm = {}                # team -> EWMA of its available talent
        self.val_ewm = {}                   # team -> EWMA of its available value (see `value`)
        self.p_gp = {}                      # player -> (team, season, team games played after his last game)
        self.rapm = {}                      # player -> plus-minus rating, refit monthly (nba/rapm.py)
        self.season = None

    # ── player helpers ───────────────────────────────────────────────
    def rating(self, pid) -> float:
        return (self.p_v[pid] + PRIOR_MIN * REPL_36) / (self.p_w[pid] + PRIOR_MIN)

    def role(self, pid) -> str:
        return stat_role(self.p_pos.get(pid, ""), self.p_cum[pid])

    def base(self, k):
        """League value a team stat starts from / regresses to."""
        if k in ("ortg", "drtg"):
            return self.lg["ortg"]
        if k.startswith("def_"):
            return self.lg[f"off_{k[4:]}"]
        if k.startswith("d") and k[1:] in STYLE_KEYS:
            return self.lg.get(k[1:], EXTRA0.get(k[1:]))
        return self.lg[k] if k in self.lg else EXTRA0[k]

    def tget(self, team, k):
        return self.team[team].get(k, self.base(k))

    # ── season rollover ──────────────────────────────────────────────
    def new_season(self, season):
        if self.season is not None:
            for t, d in self.team.items():
                for k, v in d.items():
                    d[k] = v + SEASON_REGRESS * (self.base(k) - v)
            for pid in list(self.p_w):
                self.p_w[pid] *= 0.5
                self.p_v[pid] *= 0.5
            self.gp.clear()
        self.season = season

    # ── squad talent for a given set of available players ────────────
    def squad(self, team, avail) -> dict:
        """`avail` = list of player ids, or {player_id: P(plays)} for the live injury report
        (a questionable player counts for that share of his expected minutes)."""
        if not isinstance(avail, dict):
            avail = {p: 1.0 for p in avail}
        mins = {p: self.exp_min(p, NEW_PLAYER_MIN) * pr for p, pr in avail.items() if pr > 0}
        tot = sum(mins.values()) or 1.0
        scale = 240.0 / tot
        out = {"talent": 0.0, **{f"t_{r}": 0.0 for r in ROLES}, **{f"m_{r}": 0.0 for r in ROLES}}
        lg = self.lg["impact36"]
        for p, m in mins.items():
            m = min(48.0, m * scale)
            w = m / 240.0
            r = self.rating(p)
            role = self.role(p)
            out["talent"] += w * r
            out[f"t_{role}"] += w * (r - lg)      # role talent vs league, minutes-weighted
            out[f"m_{role}"] += m
        return out

    def missed(self, p) -> int:
        """Team games this player's team has played since his last appearance (this season)."""
        x = getattr(self, "p_gp", {}).get(p)          # state pickled before 2026-12-02 lacks it
        if not x or x[0] != self.p_team.get(p) or x[1] != self.season:
            return 0
        return max(0, self.gp[x[0]] - x[2])

    def exp_min(self, p, default: float = 0.0) -> float:
        """Expected minutes when active, cut on the first game back from an absence (minutes limit)."""
        m = self.p_min.get(p, default)
        k = self.missed(p)
        return m * next((f for lo, f in RETURN_MIN_FACTOR if k >= lo), 1.0)

    def value(self, avail) -> float:
        """Points-scale value of who is available: sum over players of expected-minutes share
        x (impact36 - replacement), NOT re-spread to 240. `squad` re-spreads the minutes, so a
        star sitting barely moves it (his minutes go to the bench at nearly the same average);
        this keeps the star's absence as a hole, the way a line moves."""
        if not isinstance(avail, dict):
            avail = {p: 1.0 for p in avail}
        return sum(min(VAL_MAX_MIN, self.exp_min(p)) / 48.0 * pr * (self.rating(p) - REPL_36)
                   for p, pr in avail.items() if pr > 0)

    def rapm_value(self, avail) -> float:
        """Plus-minus value of who is available: expected-minutes share x RAPM (pts/48), not
        re-spread (see `value`). Unknown players count as average (0)."""
        if not isinstance(avail, dict):
            avail = {p: 1.0 for p in avail}
        r = getattr(self, "rapm", {})                    # state pickled before 2026-12-02 lacks it
        return sum(min(VAL_MAX_MIN, self.exp_min(p)) / 48.0 * pr * r.get(str(p), 0.0)
                   for p, pr in avail.items() if pr > 0)

    # ── features for one game, BEFORE it is played ───────────────────
    def snapshot(self, g: dict, avail_h: list[str], avail_a: list[str]) -> dict:
        H, A, d = g["home"], g["away"], pd.Timestamp(g["date"])
        lg = self.lg
        f = {"game_id": g["game_id"], "date": g["date"], "season": g["season"], "home": H, "away": A}
        sh, sa = self.squad(H, avail_h), self.squad(A, avail_a)
        f["talent_h"], f["talent_a"] = sh["talent"], sa["talent"]
        f["inj_h"] = sh["talent"] - self.talent_ewm.get(H, sh["talent"])   # vs the team's norm
        f["inj_a"] = sa["talent"] - self.talent_ewm.get(A, sa["talent"])
        for side, t, av in (("h", H, avail_h), ("a", A, avail_a)):
            v = self.value(av)
            f[f"val_{side}"] = v
            norm = getattr(self, "val_ewm", {})           # state pickled before 2026-12-01 lacks it
            f[f"lost_{side}"] = norm.get(t, v) - v         # value missing vs the team's recent norm
            f[f"rapm_{side}"] = self.rapm_value(av)
            f.update({f"{k}_{side}": v for k, v in self.missing(t, d, av).items()})
        for r in ROLES:
            f[f"t{r}_h"], f[f"t{r}_a"] = sh[f"t_{r}"], sa[f"t_{r}"]

        pace = self.tget(H, "pace") + self.tget(A, "pace") - lg["pace"]
        f["pace"] = pace

        # positional matchups: expected points per 100 by role
        for side, o, dd in (("h", H, A), ("a", A, H)):
            tot = 0.0
            for r in ROLES:
                L = lg[f"off_{r}"]
                e = L + (self.tget(o, f"off_{r}") - L) + (self.tget(dd, f"def_{r}") - L)
                f[f"pos{r}_{side}"] = e
                tot += e
            f[f"pos_{side}"] = tot
            # style: four-factor matchup (offense vs what the opponent allows)
            for k in STYLE_KEYS:
                L = lg[k]
                f[f"{k}_{side}"] = L + (self.tget(o, k) - L) + (self.tget(dd, f"d{k}") - L)
            # style CLASHES: offense's deviation x the defense's deviation, per stat. Positive when
            # both lean the same way (a 3-heavy offense meets a defense that concedes 3s); the
            # additive part is already in efg/ratings, this is the part that only exists in the pairing
            for k in CLASH_KEYS:
                L0 = lg.get(k, EXTRA0.get(k))
                f[f"ix_{k}_{side}"] = (self.tget(o, k) - L0) * (self.tget(dd, f"d{k}") - L0)
            f[f"pace_o_{side}"] = self.tget(o, "pace")
            # opponent-adjusted ratings
            f[f"rtg_{side}"] = lg["ortg"] + (self.tget(o, "ortg") - lg["ortg"]) + (self.tget(dd, "drtg") - lg["ortg"])

        f["lg_ortg"] = lg["ortg"]
        for side, t in (("h", H), ("a", A)):
            last = self.last_game.get(t)
            rest = 4 if last is None or self.gp[t] == 0 else min(4, (d - last).days)
            f[f"rest_{side}"] = rest
            f[f"b2b_{side}"] = int(rest <= 1)
            f[f"gp_{side}"] = self.gp[t]
        f["neutral"] = int(g.get("neutral", 0) or 0)
        return f

    # ── update with a final ──────────────────────────────────────────
    def _update_team(self, g: dict, pl: pd.DataFrame):
        H, A, d = g["home"], g["away"], pd.Timestamp(g["date"])
        mins = 48 + 5 * max(0, int(g.get("periods", 4)) - 4)
        ph = possessions(g["home_fga"], g["home_oreb"], g["home_tov"], g["home_fta"])
        pa = possessions(g["away_fga"], g["away_oreb"], g["away_tov"], g["away_fta"])
        poss = max(60.0, 0.5 * (ph + pa))
        pace = poss * 48.0 / mins

        def ff(s, o):
            fga = max(1, g[f"{s}_fga"])
            return {"efg": (g[f"{s}_fgm"] + 0.5 * g[f"{s}_fg3m"]) / fga,
                    "tov": g[f"{s}_tov"] / poss if g[f"{s}_tov"] else None,     # 0 = not recorded (2017-18)
                    "orb": g[f"{s}_oreb"] / max(1, g[f"{s}_oreb"] + g[f"{o}_dreb"]),
                    "ftr": g[f"{s}_fta"] / fga,
                    "par3": g[f"{s}_fg3a"] / fga,
                    "rtg": 100.0 * g[f"{s}_pts"] / poss,
                    # style-clash stats (offense's view; the d-version is what its defense allows)
                    "fg3p": g[f"{s}_fg3m"] / max(1, g[f"{s}_fg3a"]),
                    "fg2p": (g[f"{s}_fgm"] - g[f"{s}_fg3m"]) / max(1, fga - g[f"{s}_fg3a"]),
                    "ftp": g[f"{s}_ftm"] / max(1, g[f"{s}_fta"]),
                    "astr": g[f"{s}_ast"] / max(1, g[f"{s}_fgm"]) if g[f"{s}_ast"] else None,
                    "blkr": dstat[o]["blk"] / max(1, fga - g[f"{s}_fg3a"]),   # its 2s that got blocked
                    "stlr": dstat[o]["stl"] / poss}                           # its possessions stolen
        tm = {"home": H, "away": A}
        dstat = {side: {"blk": 0.0, "stl": 0.0} for side in ("home", "away")}
        side_of = {H: "home", A: "away"}
        rows = _rows(pl)
        for r in rows:
            if r.team in side_of and r.min > 0:
                dstat[side_of[r.team]]["blk"] += float(r.blk)
                dstat[side_of[r.team]]["stl"] += float(r.stl)
        fh, fa = ff("home", "away"), ff("away", "home")

        # role points per 100 possessions
        rp = {H: defaultdict(float), A: defaultdict(float)}
        for r in rows:
            if r.team in rp and r.min > 0:
                rp[r.team][self.role(r.player_id)] += r.pts
        for t in rp:
            for k in ROLES:
                rp[t][k] = 100.0 * rp[t][k] / poss

        lgr = dict(self.lg)                              # pre-update league values for adjustment
        for t, o, mine, theirs in ((H, A, fh, fa), (A, H, fa, fh)):
            d_t = self.team[t]

            def ew(k, x):
                if x is None:                            # stat not recorded for this game
                    return
                cur = d_t.get(k, self.base(k))
                d_t[k] = cur + TEAM_ALPHA * (x - cur)
            for k in STYLE_KEYS:
                ew(k, mine[k])
                ew(f"d{k}", theirs[k])
            ew("pace", pace)
            # opponent-adjusted ratings: credit the offense for the defense it faced
            opp_d = self.team[o].get("drtg", lgr["ortg"])
            opp_o = self.team[o].get("ortg", lgr["ortg"])
            ew("ortg", mine["rtg"] - (opp_d - lgr["ortg"]))
            ew("drtg", theirs["rtg"] - (opp_o - lgr["ortg"]))
            for r in ROLES:
                ew(f"off_{r}", rp[t][r])
                ew(f"def_{r}", rp[o][r])
        for k in STYLE_KEYS:
            if fh[k] is None or fa[k] is None:
                continue
            self.lg[k] = self.lg.get(k, EXTRA0.get(k)) + LEAGUE_ALPHA * ((fh[k] + fa[k]) / 2 - self.lg.get(k, EXTRA0.get(k)))
        self.lg["pace"] += LEAGUE_ALPHA * (pace - self.lg["pace"])
        self.lg["ortg"] += LEAGUE_ALPHA * ((fh["rtg"] + fa["rtg"]) / 2 - self.lg["ortg"])
        self.lg["drtg"] = self.lg["ortg"]
        for r in ROLES:
            self.lg[f"off_{r}"] += LEAGUE_ALPHA * ((rp[H][r] + rp[A][r]) / 2 - self.lg[f"off_{r}"])


    def update(self, g: dict, pl: pd.DataFrame, avail_talent: dict, avail_val: dict | None = None):
        H, A, d = g["home"], g["away"], pd.Timestamp(g["date"])
        # team box missing (13% of 2016-18 finals in ESPN's archive): no team-stat update at all,
        # a zero box would read as 0% shooting and drag every style/rating EWMA
        if min(g.get("home_fga", 0) or 0, g.get("away_fga", 0) or 0) > 0:
            self._update_team(g, pl)

        # players
        imp = []
        for r in _rows(pl):
            pid = r.player_id
            self.p_name[pid] = r.name
            if r.pos:
                self.p_pos[pid] = r.pos
            if not hasattr(self, "roster"):
                self.roster = defaultdict(set)
            old = self.p_team.get(pid)
            if old != r.team:
                if old in self.roster:
                    self.roster[old].discard(pid)
                self.roster[r.team].add(pid)
            self.p_team[pid] = r.team
            if r.dnp or r.min <= 0:
                continue
            gs = gamescore(r._asdict())
            val = 36.0 * (gs + 0.2 * r.pm) / max(r.min, 1.0)
            val = float(np.clip(val, -30, 60))           # a 2-minute stint can't swing anything
            self.p_w[pid] = PLAYER_DECAY * self.p_w[pid] + r.min
            self.p_v[pid] = PLAYER_DECAY * self.p_v[pid] + r.min * val
            prev = self.p_min.get(pid)
            self.p_min[pid] = r.min if prev is None else prev + MIN_ALPHA * (r.min - prev)
            self.p_last[pid] = d
            self.p_gp[pid] = (r.team, self.season, self.gp[r.team] + 1)
            c = self.p_cum[pid]
            for k in ("min", "reb", "blk", "ast", "fga", "fg3a"):
                c[k] += getattr(r, k)
            imp.append((r.min, val))
        if imp:
            m = sum(x for x, _ in imp)
            self.lg["impact36"] += 0.02 * (sum(x * v for x, v in imp) / m - self.lg["impact36"])

        for t in (H, A):
            tal = avail_talent[t]
            self.talent_ewm[t] = tal if t not in self.talent_ewm else self.talent_ewm[t] + 0.15 * (tal - self.talent_ewm[t])
            if avail_val:
                if not hasattr(self, "val_ewm"):
                    self.val_ewm = {}
                v = avail_val[t]
                self.val_ewm[t] = v if t not in self.val_ewm else self.val_ewm[t] + VAL_ALPHA * (v - self.val_ewm[t])
            self.last_game[t] = d
            self.gp[t] += 1

    # ── live rotation for an upcoming game ───────────────────────────
    def missing(self, team: str, asof, avail) -> dict:
        """Who from the recent rotation is NOT available tonight (P(plays) < 1 weights the miss),
        per player: expected-minutes share x (impact36 - replacement) and x plus-minus rating.
        miss = total, miss_top = the single biggest absence (a star is not just two role players),
        miss_pm = the plus-minus value missing."""
        if not isinstance(avail, dict):
            avail = {p: 1.0 for p in avail}
        r = getattr(self, "rapm", {})
        vals, pms = [], []
        for p in self.rotation(team, asof):
            out = 1.0 - min(1.0, max(0.0, avail.get(p, 0.0)))
            if out <= 0:
                continue
            w = min(VAL_MAX_MIN, self.p_min.get(p, 0.0)) / 48.0 * out
            vals.append(w * (self.rating(p) - REPL_36))
            pms.append(w * r.get(str(p), 0.0))
        return {"miss": float(sum(vals)), "miss_top": float(max(vals, default=0.0)),
                "miss_pm": float(sum(pms))}

    def rotation(self, team: str, asof, out_ids: set[str] = frozenset(), days: int = 21) -> list[str]:
        """Players whose most recent game was for `team` within `days`, minus `out_ids`."""
        asof = pd.Timestamp(asof)
        roster = getattr(self, "roster", None)
        cand = sorted(roster.get(team, ())) if roster is not None else [p for p, t in self.p_team.items() if t == team]
        return [p for p in cand
                if self.p_team.get(p) == team and p in self.p_last and (asof - self.p_last[p]).days <= days
                and p not in out_ids and self.p_min.get(p, 0) >= 4]


# ──── driver ─────────────────────────────────────────────────────────
def load_raw():
    g = pd.read_parquet(RAW / "games.parquet").sort_values(["date", "game_id"]).reset_index(drop=True)
    p = pd.read_parquet(RAW / "players.parquet")
    l = pd.read_parquet(RAW / "lines.parquet")
    return g, p, l


BOX_COLS = ("fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb", "tov", "ast")


def repair_box(games: pd.DataFrame, players: pd.DataFrame) -> pd.DataFrame:
    """ESPN's archive has team boxes that are all zeros (13% of 2016-18 finals), and 2017-18
    team turnovers/assists that read 1-4 a game (another field). Where the player box has the numbers, rebuild the
    team stat from the player sums (fga etc. match exactly; tov misses team turnovers, ~1)."""
    g = games.copy()
    ps = players[(players["dnp"] == 0)].groupby(["game_id", "team"])[list(BOX_COLS)].sum()
    for side in ("home", "away"):
        key = pd.MultiIndex.from_arrays([g["game_id"], g[side]])
        sums = ps.reindex(key)
        for c in BOX_COLS:
            col = f"{side}_{c}"
            if col not in g:
                continue
            ps_v = sums[c].fillna(0).values
            # zero, or far below the player sum (2017-18 team tov/ast hold ~1-4: a different field)
            fill = ((g[col].fillna(0) == 0) | (g[col].fillna(0) < 0.6 * ps_v)) & (ps_v > 0)
            g.loc[fill, col] = sums[c].values[fill.values]
    return g


def build(games=None, players=None, lines=None, return_state=False):
    """Walk all finals; return a per-game feature frame (+ the final League state)."""
    if games is None:
        games, players, lines = load_raw()
    from nba.teams import is_nba
    games = games[games.home.map(is_nba) & games.away.map(is_nba)]          # drop All-Star / exhibitions
    if "neutral" not in games.columns:
        games = games.assign(neutral=0)
    # 2020 Orlando bubble: no home court for anyone
    games = games.assign(neutral=games["neutral"].fillna(0).astype(int)
                         | games["date"].between("2020-07-30", "2020-10-12").astype(int))
    games = repair_box(games, players)
    allrows = _rows(players)
    by_game = defaultdict(list)
    for r in allrows:
        by_game[r.game_id].append(r)
    L = League()
    from nba.rapm import Rapm
    R = Rapm(games, players)
    import pickle
    cpath = PROC / "rapm_cache.pkl"                    # monthly fits are reused across daily rebuilds
    try:
        rcache = pickle.loads(cpath.read_bytes()) if cpath.exists() else {}
    except Exception:
        rcache = {}
    feats = []
    month = None
    for d, day in games.groupby("date", sort=True):
        if d[:7] != month:                              # plus-minus ratings refit monthly, games before d
            month = d[:7]
            L.rapm = R.fit(d, rcache)
        season = int(day["season"].iloc[0])
        if season != L.season:
            L.new_season(season)
        pending = []
        for g in day.to_dict("records"):
            pl = by_game.get(g["game_id"], [])
            act = [r for r in pl if r.dnp == 0 and r.min > 0]
            av_h = [r.player_id for r in act if r.team == g["home"]]
            av_a = [r.player_id for r in act if r.team == g["away"]]
            f = L.snapshot(g, av_h, av_a)
            f.update({"home_pts": g["home_pts"], "away_pts": g["away_pts"], "season_type": g["season_type"]})
            feats.append(f)
            pending.append((g, pl, {g["home"]: f["talent_h"], g["away"]: f["talent_a"]},
                            {g["home"]: f["val_h"], g["away"]: f["val_a"]}))
        for g, pl, tal, val in pending:                 # results land only after the whole day
            L.update(g, pl, tal, val)
    L.rapm = R.fit(pd.Timestamp(games["date"].max()) + pd.Timedelta(days=1))   # live: every final so far
    try:
        cpath.write_bytes(pickle.dumps(rcache))
    except Exception as e:
        print(f"rapm cache not saved: {e}", flush=True)
    F = pd.DataFrame(feats)
    F = F.merge(lines[["game_id", "spread_home", "total_line", "line_source"]], on="game_id", how="left")
    F["margin"] = F["home_pts"] - F["away_pts"]
    F["total"] = F["home_pts"] + F["away_pts"]
    try:                                                # referee crew features (point in time)
        from nba.refs import history
        rh, L.ref_table = history()
        F = F.merge(rh, on="game_id", how="left")
    except Exception as e:
        print(f"referee history unavailable: {e}", flush=True)
        L.ref_table = {}
    return (F, L) if return_state else F


if __name__ == "__main__":
    import time
    t = time.time()
    F = build()
    F.to_parquet(PROC / "features.parquet", index=False)
    print(f"{len(F)} games, {F.shape[1]} cols in {time.time() - t:.1f}s")
    print(F.describe().T[["mean", "std"]].round(3).to_string())
