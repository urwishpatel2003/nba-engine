"""
nba/props_model.py  —  player stat projections v2: learned, point-in-time, lineup-aware
=====================================================================================
Why   The first projection (nba/boxscore.py: EWMA minutes re-spread to 240 x decayed per-minute
      rates) loses to the books' closing prop lines (2026-12-02, 297 games, 17.6k lines: MAE pts
      5.00 vs 4.84). It ignores who the starters are, whose usage is free when a teammate sits,
      the opponent, blowout risk, and rest.

What  One row per player-game, features from the player's PREVIOUS games only (shifted), plus
      what is known at tip: starter flag, which usual rotation players are missing (and how much
      minutes / usage / points / assists / rebounds they normally carry), the market team total
      and spread, rest, the opponent's defensive profile and both teams' pace. A gradient-boosted
      model per stat predicts the stat (Poisson loss). Trained walk-forward: the model for season S
      only sees seasons before S.

Live  The same `frame` is used live: tonight's expected players are appended to history as rows
      without stats (starter flag from the lineup / depth chart, missing = injury report or active
      list), so live features are computed by the exact code that built the training set.

Known gap  In history "missing" = did not play, which includes the rare healthy DNP of a rotation
      player; live it is the injury report / active list. Close lines also know the active list.
"""
from __future__ import annotations

import json
import pickle

import numpy as np
import pandas as pd
from scipy.signal import lfilter

from nba.config import PROC, RAW

STATS = ["pts", "reb", "ast", "fg3m"]
RATES = ["pts", "reb", "ast", "fg3m", "fga", "fg3a", "fta", "tov", "oreb", "dreb", "stl", "blk"]
DECAY = 0.93          # per game back on per-minute rates (as boxscore.RATE_DECAY)
PRIOR_MIN = 60        # minutes of league-rate prior
MIN_ALPHA = 0.30      # EWMA on minutes
ROT_GAMES = 10        # rotation = played for the team in its previous ROT_GAMES games
ROT_MIN = 10.0        # with expected minutes >= this
MODEL = PROC / "props_model_v3d.pkl"            # live models, fit on Railway by the full refresh (renamed
#   2026-12-22 so boot refits the dressed-present minutes model at once)
WF = PROC / "props_v3_wf.parquet"               # walk-forward predictions 2023-24 on (lines backtest)
CAL = PROC / "props_v3_cal.json"                # spread + calibration of P(over), fit 2019-20..2022-23
LIVE_DAYS = 550                                 # history a live frame reads (features are recent-weighted)


# ──── helpers ────────────────────────────────────────────────────────
def _prior_decayed(x: np.ndarray, d: float) -> np.ndarray:
    s = lfilter([1.0], [1.0, -d], x)
    return np.concatenate([[0.0], s[:-1]])


def _prior_ewma(x: np.ndarray, a: float) -> np.ndarray:
    out = np.empty(len(x))
    cur = np.nan
    for i, v in enumerate(x):
        out[i] = cur
        if not np.isnan(v):
            cur = v if np.isnan(cur) else cur + a * (v - cur)
    return out


def _team_games(g: pd.DataFrame) -> pd.DataFrame:
    """Team-game view with possessions and what the team scored / allowed."""
    rows = []
    for side, opp in (("home", "away"), ("away", "home")):
        t = pd.DataFrame({"game_id": g.game_id, "date": g.date, "season": g.season,
                          "team": g[side], "opp": g[opp], "home": int(side == "home")})
        for k in ("pts", "fga", "fta", "fg3m", "fg3a", "oreb", "dreb", "tov", "ast"):
            t[f"t_{k}"] = g[f"{side}_{k}"].values
            t[f"o_{k}"] = g[f"{opp}_{k}"].values
        rows.append(t)
    t = pd.concat(rows, ignore_index=True)
    t["poss"] = t.t_fga - t.t_oreb + t.t_tov + 0.44 * t.t_fta
    t["opp_poss"] = t.o_fga - t.o_oreb + t.o_tov + 0.44 * t.o_fta
    t["pace"] = (t.poss + t.opp_poss) / 2
    bad = (t.t_fga <= 0) | (t.o_fga <= 0)
    t.loc[bad, ["poss", "opp_poss", "pace"]] = np.nan
    return t.sort_values(["team", "date", "game_id"]).reset_index(drop=True)


def _team_context(tg: pd.DataFrame) -> pd.DataFrame:
    """Point-in-time team form: pace, and what the team ALLOWS per 100 (defense profile)."""
    out = tg[["game_id", "team", "opp", "date", "home"]].copy()
    allowed = {"a_pts": tg.o_pts, "a_reb": tg.o_oreb + tg.o_dreb, "a_ast": tg.o_ast,
               "a_fg3a": tg.o_fg3a, "a_fg3m": tg.o_fg3m, "a_fta": tg.o_fta}
    for k, v in allowed.items():
        tg[k] = 100 * v / tg.opp_poss
    for k in list(allowed) + ["pace"]:
        out[k] = tg.groupby("team")[k].transform(lambda s: s.shift(1).ewm(alpha=0.08, ignore_na=True).mean())
    d = pd.to_datetime(tg.date)
    out["rest"] = (d - d.groupby(tg.team).shift(1)).dt.days.clip(upper=5).fillna(3)
    out["tgame"] = tg.groupby("team").cumcount()
    return out


# ──── the frame ──────────────────────────────────────────────────────
def frame(players: pd.DataFrame, games: pd.DataFrame, lines: pd.DataFrame | None = None,
          dressed_present: bool = False) -> pd.DataFrame:
    """players: box rows (played or DNP) plus optional target rows (stats NaN, `played` = 1).
    games: games.parquet rows (+ any target games with NaN team boxes). Returns one row per
    player-game that played (or is a target), with features and the target stats."""
    g = games.copy()
    tg = _team_games(g)
    ctx = _team_context(tg)
    p = players.merge(g[["game_id", "date", "season"]], on="game_id", how="inner")
    p["player_id"] = p.player_id.astype(str)
    if "played" not in p:
        p["played"] = ((p.dnp == 0) & (p["min"] > 0)).astype(int)
    p = p.merge(ctx[["game_id", "team", "tgame"]], on=["game_id", "team"], how="left")
    p = p.sort_values(["player_id", "date", "game_id"]).reset_index(drop=True)
    # dressed_present (the box minutes model only): a box DNP row of a player who played the team's
    # previous game counts as PRESENT, as live does (every dressed player is a target row). By default
    # history counts him missing, which tells the model a rotation player sat (known only after tip);
    # live that never happens, so live minutes ran ~0.9 low (2026-12-22, see fit_live).
    dressed: dict = {}
    if dressed_present:
        pp = p[p.played == 1]
        pl_set = set(zip(pp.team, pp.player_id, pp.tgame))
        d = p[(p.played == 0) & p.tgame.notna()]
        for t, pid, tgm in zip(d.team, d.player_id, d.tgame):
            if (t, pid, tgm - 1) in pl_set:
                dressed.setdefault((t, tgm), set()).add(pid)

    # league per-minute rates by season (prior season, as in props_backtest)
    pl = p[p.played == 1]
    lg = pl.groupby("season")[RATES + ["min"]].sum()
    lg = lg[RATES].div(lg["min"], axis=0).shift(1).bfill()

    # per-player shifted features over PLAYED games only
    q = p[p.played == 1].copy()
    q["is_target"] = q["min"].isna()
    feats = {}
    for pid, idx in q.groupby("player_id").indices.items():
        sub = q.iloc[idx]
        mins = sub["min"].values.astype(float)
        mz = np.nan_to_num(mins)
        f = {"exp_min": _prior_ewma(mins, MIN_ALPHA),
             "last_min": np.concatenate([[np.nan], mins[:-1]]),
             "n_prev": np.minimum(np.arange(len(idx)), 82),   # capped: live frames see ~2 seasons
             "S_min": _prior_decayed(mz, DECAY),
             "st_rate": _prior_ewma(sub.starter.values.astype(float), 0.2),
             "tg_last": np.concatenate([[np.nan], sub.tgame.values[:-1].astype(float)])}
        st = sub.starter.values.astype(float)
        f["exp_min_st"] = _prior_ewma(np.where(st == 1, mins, np.nan), MIN_ALPHA)
        f["exp_min_bn"] = _prior_ewma(np.where(st == 0, mins, np.nan), MIN_ALPHA)
        f["min3"] = pd.Series(mins).shift(1).rolling(3, min_periods=1).mean().values
        for s_ in STATS:
            f[f"avg3_{s_}"] = pd.Series(sub[s_].values.astype(float)).shift(1).rolling(3, min_periods=1).mean().values
            f[f"avg10_{s_}"] = pd.Series(sub[s_].values.astype(float)).shift(1).rolling(10, min_periods=1).mean().values
        seas = sub.season.values
        newseas = np.concatenate([[True], seas[1:] != seas[:-1]])
        f["season_g"] = pd.Series(1, index=range(len(idx))).groupby(np.cumsum(newseas)).cumcount().values
        for s in RATES:
            v = np.nan_to_num(sub[s].values.astype(float))
            f[f"S_{s}"] = _prior_decayed(v, DECAY)
            # last-5 per-minute
            cs, cm = np.cumsum(np.concatenate([[0], v])), np.cumsum(np.concatenate([[0], mz]))
            i = np.arange(len(idx))
            lo = np.maximum(i - 5, 0)
            f[f"r5_{s}"] = (cs[i] - cs[lo]) / np.maximum(cm[i] - cm[lo], 1)
        grp_id = np.cumsum(newseas)
        for s_ in ("pts", "reb", "ast", "fg3m", "fga"):
            v = pd.Series(np.nan_to_num(sub[s_].values.astype(float)))
            cs = v.groupby(grp_id).cumsum() - v
            cm = pd.Series(mz).groupby(grp_id).cumsum() - mz
            f[f"sea_{s_}"] = np.where(cm > 0, cs / cm.clip(lower=1), np.nan)
        for k, v in f.items():
            feats.setdefault(k, []).append(pd.Series(v, index=sub.index))
    for k, v in feats.items():
        q[k] = pd.concat(v)
    for s in RATES:
        q[f"rate_{s}"] = (q[f"S_{s}"] + PRIOR_MIN * q.season.map(lg[s])) / (q.S_min + PRIOR_MIN)
    q["usg"] = q.rate_fga + 0.44 * q.rate_fta + q.rate_tov
    q["missed"] = (q.tgame - q.tg_last - 1).clip(lower=0, upper=30).fillna(0)
    q["exp_min"] = q.exp_min.fillna(12.0)

    # rotation context per team-game: who usually plays and is missing tonight
    q = q.sort_values(["team", "date", "game_id"])
    miss_rows = []
    recent: dict = {}          # team -> {player_id: (last tgame, exp_min after that game, rates...)}
    cols = ["exp_min", "usg", "rate_pts", "rate_ast", "rate_reb", "rate_fg3a", "st_rate"]
    for (team, tgame), grp in q.groupby(["team", "tgame"], sort=True):
        roster = recent.setdefault(team, {})
        here = set(grp.player_id) | dressed.get((team, tgame), set())
        cand = {pid: v for pid, v in roster.items() if tgame - v[0] <= ROT_GAMES and v[1] >= ROT_MIN}
        miss = [v for pid, v in cand.items() if pid not in here]
        pres = [v for pid, v in cand.items() if pid in here]
        m = {"game_id": grp.game_id.iloc[0], "team": team,
             "miss_min": sum(v[1] for v in miss),
             "miss_usg": sum(v[1] * v[2] for v in miss),
             "miss_pts": sum(v[1] * v[3] for v in miss),
             "miss_ast": sum(v[1] * v[4] for v in miss),
             "miss_reb": sum(v[1] * v[5] for v in miss),
             "miss_fg3a": sum(v[1] * v[6] for v in miss),
             "miss_starters": sum(v[7] for v in miss),
             # ROTATION players only. Counting everyone who played leaked the result: in history a
             # 13-man night is a blowout (starters 27.5 min vs 31.5 on a 10-man night), and live
             # every dressed player is "present", so the model read every game as garbage time and
             # projected starters 1-2.5 pts low (2026-12-07).
             "pres_min": sum(v[1] for v in pres),
             "n_present": len(pres)}
        miss_rows.append(m)
        # update after the game (only with real results)
        for r in grp[~grp.is_target].itertuples():
            prev = roster.get(r.player_id)
            em = r._asdict()["min"] if prev is None else prev[1] + MIN_ALPHA * (r._asdict()["min"] - prev[1])
            roster[r.player_id] = (tgame, em, r.usg, r.rate_pts, r.rate_ast, r.rate_reb, r.rate_fg3a, r.st_rate)
    q = q.merge(pd.DataFrame(miss_rows), on=["game_id", "team"], how="left")
    q = q.merge(ctx.drop(columns=["date", "tgame"]), on=["game_id", "team"], how="left")
    opp = ctx[["game_id", "team", "a_pts", "a_reb", "a_ast", "a_fg3a", "a_fg3m", "a_fta", "pace", "rest"]].rename(
        columns=lambda c: c if c in ("game_id",) else ("opp" if c == "team" else f"opp_{c}"))
    q = q.merge(opp, on=["game_id", "opp"], how="left")
    # opponent's defense against this player's position bucket (per minute, vs league), point-in-time
    q["bucket"] = q.pos.fillna("F").astype(str).str.upper().str[-1].map({"G": "G", "C": "C"}).fillna("F")
    real = q[~q.is_target]
    agg = real.groupby(["game_id", "opp", "bucket", "date"])[["pts", "reb", "ast", "fg3m", "min"]].sum().reset_index()
    agg = agg.sort_values(["opp", "bucket", "date", "game_id"])
    for s_ in ("pts", "reb", "ast", "fg3m"):
        agg[f"rt_{s_}"] = agg[s_] / agg["min"].clip(lower=1)
        lgb = agg.groupby("bucket")[f"rt_{s_}"].transform(lambda x: x.shift(1).expanding().mean())
        agg[f"od_{s_}"] = agg.groupby(["opp", "bucket"])[f"rt_{s_}"].transform(
            lambda x: x.shift(1).ewm(alpha=0.06, ignore_na=True).mean()) / lgb
    # targets (no box yet) take the defense's latest value: merge_asof by date on (opp, bucket)
    od = agg[["opp", "bucket", "date", "game_id"] + [f"od_{s_}" for s_ in ("pts", "reb", "ast", "fg3m")]]
    q = q.merge(od.drop(columns="date"), on=["game_id", "opp", "bucket"], how="left")
    if q.is_target.any():                 # a target game has no box yet: the defense's latest value
        last = {}
        for s_ in ("pts", "reb", "ast", "fg3m"):
            lgall = agg.groupby("bucket")[f"rt_{s_}"].mean()
            cur = agg.groupby(["opp", "bucket"])[f"rt_{s_}"].apply(lambda x: x.ewm(alpha=0.06).mean().iloc[-1])
            last[f"od_{s_}"] = cur / cur.index.get_level_values(1).map(lgall).values
        L = pd.DataFrame(last).reset_index()
        t = q.is_target
        fill = q.loc[t, ["opp", "bucket"]].merge(L, on=["opp", "bucket"], how="left")
        for c in last:
            q.loc[t, c] = fill[c].values
    # market
    if lines is not None:
        l = lines[["game_id", "spread_home", "total_line"]]
        q = q.merge(l, on="game_id", how="left")
        sp = np.where(q.home == 1, q.spread_home, -q.spread_home)
        q["mkt_pts"] = (q.total_line - sp) / 2
        q["team_spread"] = sp
    # share of the minutes: expected minutes vs everyone present
    q["min_share"] = q.exp_min / q.pres_min.clip(lower=100)
    q["proj_min0"] = (240 * q.min_share).clip(upper=42)
    for s in ("pts", "reb", "ast", "fg3m"):
        q[f"base_{s}"] = q[f"rate_{s}"] * q.proj_min0
    return q


FEATURES = (["exp_min", "last_min", "n_prev", "st_rate", "season_g", "missed", "starter", "usg",
             "miss_min", "miss_usg", "miss_pts", "miss_ast", "miss_reb", "miss_fg3a", "miss_starters",
             "pres_min", "n_present", "min_share", "proj_min0", "home", "rest", "pace",
             "a_pts", "a_reb", "a_ast", "a_fg3a", "a_fg3m", "a_fta",
             "opp_a_pts", "opp_a_reb", "opp_a_ast", "opp_a_fg3a", "opp_a_fg3m", "opp_a_fta", "opp_pace", "opp_rest",
             "mkt_pts", "team_spread", "total_line", "exp_min_st", "exp_min_bn", "min3",
             "od_pts", "od_reb", "od_ast", "od_fg3m", "sea_pts", "sea_reb", "sea_ast", "sea_fg3m", "sea_fga"]
            + [f"avg3_{s}" for s in STATS] + [f"avg10_{s}" for s in STATS]
            + [f"rate_{s}" for s in RATES] + [f"r5_{s}" for s in RATES]
            + [f"base_{s}" for s in ("pts", "reb", "ast", "fg3m")])


def load_history():
    g = pd.read_parquet(RAW / "games.parquet")
    p = pd.read_parquet(RAW / "players.parquet")
    l = pd.read_parquet(RAW / "lines.parquet")
    return p, g, l


# ──── fit / predict ──────────────────────────────────────────────────
HGB = dict(loss="quantile", quantile=0.5, max_iter=400, learning_rate=0.05, max_leaf_nodes=31,
           min_samples_leaf=100, l2_regularization=1.0)
MEAN = dict(HGB, loss="poisson")
TRAIN_FROM = 2018      # season labels (end year); 2017 rows only seed the features
WF_FROM = 2020         # first walk-forward season (needs two seasons of training)


def _fit(tr: pd.DataFrame, s: str, kind: str):
    from sklearn.ensemble import HistGradientBoostingRegressor
    return HistGradientBoostingRegressor(**(HGB if kind == "med" else MEAN)).fit(tr[FEATURES], tr[s])


def usable(q: pd.DataFrame) -> pd.DataFrame:
    return q[(q.n_prev >= 3)]


def walk_forward(q: pd.DataFrame, seasons=None, log=print) -> pd.DataFrame:
    """Out-of-sample predictions: season S from models fit on seasons TRAIN_FROM..S-1.
    med_<s> = median (what a line is set at), mu_<s> = mean (Poisson)."""
    q = usable(q)
    seasons = seasons or sorted(x for x in q.season.unique() if x >= WF_FROM)
    out = []
    for S in seasons:
        tr = q[(q.season < S) & (q.season >= TRAIN_FROM) & q[STATS].notna().all(axis=1)]
        te = q[q.season == S]
        r = te[["game_id", "player_id", "date", "season"]].copy()
        for s in STATS:
            for kind in ("med", "mu"):
                r[f"{kind}_{s}"] = _fit(tr, s, kind).predict(te[FEATURES])
        out.append(r)
        log(f"props v2 walk-forward {S}: {len(te)} rows")
    return pd.concat(out, ignore_index=True)


# ──── probabilities ─────────────────────────────────────────────────
CAL_UNTIL = 2024       # calibration fit on walk-forward seasons before this; 2024 on is held out


def _naive(q: pd.DataFrame) -> pd.DataFrame:
    """Season-to-date per-game average before each game (the synthetic line)."""
    q = q.sort_values(["player_id", "date", "game_id"])
    out = q[["game_id", "player_id"]].copy()
    for s in STATS:
        g = q.groupby(["player_id", "season"])[s]
        out[f"naive_{s}"] = (g.cumsum() - q[s]) / g.cumcount().replace(0, np.nan)
    return out


def calibrate(W: pd.DataFrame, q: pd.DataFrame) -> dict:
    """sd = a * mu^k from walk-forward residuals, then logit P(over) = c0 + c1*logit(P_raw(mu, sd))
    + c2*log(mu) + c3*(line - median)/sd, fit on synthetic lines (season average rounded to .5) on
    walk-forward seasons before CAL_UNTIL; Brier reported on CAL_UNTIL on."""
    from nba.props import raw_p_over
    from nba.props_backtest import _fit_logistic, _logit
    x = W.merge(q[["game_id", "player_id"] + STATS], on=["game_id", "player_id"]).merge(
        _naive(q), on=["game_id", "player_id"])
    out = {}
    for s in STATS:
        d = x[x.season < CAL_UNTIL]
        b = pd.qcut(d[f"mu_{s}"].rank(method="first"), 20, labels=False)
        bb = pd.DataFrame({"m": d[f"mu_{s}"], "e": d[s] - d[f"mu_{s}"]}).groupby(b).agg(m=("m", "mean"), sd=("e", "std"))
        bb = bb[(bb.m > 0.05) & (bb.sd > 0)]
        k, la = np.polyfit(np.log(bb.m), np.log(bb.sd), 1)
        a = float(np.exp(la))
        L = np.floor(x[f"naive_{s}"]) + 0.5
        ok = (L >= (3.5 if s == "pts" else 0.5)) & x[f"naive_{s}"].notna()
        z, L = x[ok], L[ok].values
        X = _features_p(z[f"mu_{s}"].values, z[f"med_{s}"].values, L, s, (a, float(k)), raw_p_over, _logit)
        y = (z[s].values > L).astype(float)
        tr = (z.season < CAL_UNTIL).values
        w = _fit_logistic(X[tr], y[tr])
        pr = np.c_[np.ones((~tr).sum()), X[~tr]] @ w
        pc = 1 / (1 + np.exp(-pr))
        out[s] = {"sd_a": round(a, 4), "sd_k": round(float(k), 4), "coef": [round(float(v), 4) for v in w],
                  "holdout_n": int((~tr).sum()),
                  "holdout_brier_raw": round(float(((X[~tr, 0] * 0 + 1 / (1 + np.exp(-X[~tr, 0])) - y[~tr]) ** 2).mean()), 4),
                  "holdout_brier_cal": round(float(((pc - y[~tr]) ** 2).mean()), 4)}
    return out


def _features_p(mu, med, line, s, ak, raw_p_over=None, _logit=None):
    if raw_p_over is None:
        from nba.props import raw_p_over
        from nba.props_backtest import _logit
    mu = np.maximum(np.asarray(mu, dtype=float), 0.05)
    a, k = ak
    sd = a * mu ** k
    po = raw_p_over(mu, line, s, ak)
    return np.c_[_logit(po), np.log(np.maximum(mu, 0.1)), (np.asarray(line, dtype=float) - np.asarray(med, dtype=float)) / sd]


def p_over(mu, med, line, s: str, cal: dict):
    """Calibrated P(stat > line) from the v2 mean and median."""
    c = cal[s]
    X = _features_p(np.atleast_1d(mu), np.atleast_1d(med), np.atleast_1d(line), s, (c["sd_a"], c["sd_k"]))
    z = np.c_[np.ones(len(X)), X] @ np.asarray(c["coef"])
    return 1 / (1 + np.exp(-z))


def load_cal() -> dict | None:
    from nba.config import ROOT
    for f in (CAL, ROOT / "data_seed" / "processed" / CAL.name):
        try:
            return json.loads(f.read_text())
        except Exception:
            continue
    return None


# ──── artifacts ─────────────────────────────────────────────────────
def build_artifacts(log=print):
    """Offline (slow, ~10 min): frame, walk-forward 2019-20 on, calibration. Writes WF + CAL."""
    p, g, l = load_history()
    q = frame(p, g, l)
    W = walk_forward(q, log=log)
    cal = calibrate(W, q)
    W[W.season >= CAL_UNTIL].to_parquet(WF, index=False)
    CAL.write_text(json.dumps(cal, indent=1))
    log(f"props v2 calibration: {json.dumps(cal)}")
    return W, cal


def fit_live(log=print):
    """Daily (full refresh): fit the median and mean models on every usable season, for live."""
    import time
    t = time.time()
    p, g, l = load_history()
    q = usable(frame(p, g, l))
    q = q[(q.season >= TRAIN_FROM) & q[STATS].notna().all(axis=1)]
    models = {f"{kind}_{s}": _fit(q, s, kind) for s in STATS for kind in ("med", "mu")}
    # minutes if he plays, for the box: an AVERAGE (squared loss), not a median. Starter minutes skew low
    # (blowouts), so the median sat ~0.7 min above the average; live 12-11..16 starters ran +1.0 min high
    # (n=374). Walk-forward fit on earlier seasons: starters bias 2025-26 +0.73 -> +0.29, 2026-27 +0.42 ->
    # +0.07, MAE 4.173 -> 4.158 / 3.987 -> 3.983; bench MAE 4.568 -> 4.592 / 4.508 -> 4.499. (Key kept as
    # med_min for the box code.)
    from sklearn.ensemble import HistGradientBoostingRegressor
    kw = {k: v for k, v in HGB.items() if k not in ("loss", "quantile")}
    # Trained on a frame where a dressed DNP counts as present (as live), not missing: live boxes 12-18..21
    # ran -1.1 min (n=796). Replayed live-style on every November 2026 game (4,723 players who played,
    # model fit through 2025-26): bias -0.72 -> -0.07, MAE 4.368 -> 4.278. The stat models keep the
    # default frame: on the 17,575 real prop lines the same change moved pts MAE 4.900 -> 4.916, threes
    # 1.073 -> 1.080 and the daily gate lost ast / reb unders.
    q = usable(frame(p, g, l, dressed_present=True))
    q = q[(q.season >= TRAIN_FROM) & q[STATS].notna().all(axis=1)]
    pm = q[q["min"].notna()]
    models["med_min"] = HistGradientBoostingRegressor(loss="squared_error", **kw).fit(pm[FEATURES], pm["min"])
    with open(MODEL, "wb") as f:
        pickle.dump({"models": models, "features": FEATURES, "through": str(q.date.max())}, f)
    log(f"props v2 models fit on {len(q)} player-games through {q.date.max()} in {time.time() - t:.0f}s")


_LIVE: dict = {}


def _models():
    sig = MODEL.stat().st_mtime if MODEL.exists() else None
    if sig is None:
        return None
    if _LIVE.get("sig") != sig:
        with open(MODEL, "rb") as f:
            _LIVE.update(sig=sig, m=pickle.load(f))
    return _LIVE["m"]


def predict_board(boards: list) -> dict:
    """{(game_id, player_id): {med_<s>, mu_<s>}} for every box player with P(plays) >= 0.5 on the
    given boards, conditional on playing. Teammates below 0.5 count as missing."""
    from nba.espn import season_of
    M = _models()
    if M is None:
        return {}
    p, g, l = load_history()
    since = str((pd.Timestamp.now() - pd.Timedelta(days=LIVE_DAYS)).date())
    g = g[g.date >= since]
    p = p[p.game_id.isin(set(g.game_id))]
    pos = p.dropna(subset=["pos"]).groupby(p.player_id.astype(str)).pos.last().to_dict()
    tg, tp, tl = [], [], []
    for b in boards:
        for gm in b.get("games", []):
            box = gm.get("box") or {}
            if "home" not in box or str(gm["game_id"]) in set(g.game_id):
                continue
            tg.append({"game_id": str(gm["game_id"]), "date": b["date"], "season": season_of(b["date"]),
                       "season_type": 2, "periods": 4, "home": gm["home"], "away": gm["away"]})
            tl.append({"game_id": str(gm["game_id"]), "spread_home": gm.get("spread_home"), "total_line": gm.get("total_line")})
            for side in ("home", "away"):
                for pl in box[side].get("players", []):
                    if float(pl.get("p_play", 1.0) or 0) < 0.5:
                        continue
                    pid = str(pl["player_id"])
                    tp.append({"game_id": str(gm["game_id"]), "team": gm[side], "player_id": pid, "name": pl["name"],
                               "pos": pos.get(pid, pl.get("pos") or "F"), "starter": int(bool(pl.get("starter"))),
                               "dnp": 0, "played": 1})
    if not tp:
        return {}
    G = pd.concat([g, pd.DataFrame(tg)], ignore_index=True)
    Lx = pd.concat([l[l.game_id.isin(set(g.game_id))], pd.DataFrame(tl)], ignore_index=True)
    P = pd.concat([p.assign(played=((p.dnp == 0) & (p["min"] > 0)).astype(int)), pd.DataFrame(tp)], ignore_index=True)
    for c in ["min"] + RATES:
        P[c] = pd.to_numeric(P[c], errors="coerce")
    q = frame(P, G, Lx)
    q = q[q.game_id.isin({t["game_id"] for t in tg})]
    out = {}
    X = q[M["features"]]
    preds = {k: m.predict(X) for k, m in M["models"].items()}
    for i, r in enumerate(q[["game_id", "player_id"]].itertuples(index=False)):
        out[(str(r.game_id), str(r.player_id))] = {k: float(max(v[i], 0.0)) for k, v in preds.items()}
    return out


if __name__ == "__main__":
    build_artifacts()
