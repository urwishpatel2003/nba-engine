"""
nba/props_lines.py  —  best props tested against REAL historical prop lines
==========================================================================
Why   The first live night of "best props" went 21-33: the raw model probability was
      overconfident and ~25% of all lined markets cleared the 10-point edge floor. The only honest
      way to set a best-prop rule is to price old games against the lines the books actually hung.

Data  The Odds API historical endpoints (player props exist from 2023-05-03, 5-minute snapshots):
        /v4/historical/sports/basketball_nba/events?date=...          1 credit per call
        /v4/historical/sports/basketball_nba/events/{id}/odds?date=..  10 x markets x regions = 40
      One snapshot per game, SNAP_MIN minutes before tip (the close). Games are sampled at random
      (fixed seed, up to GAMES_PER_DAY per date so the sample spreads over the seasons) from
      2023-24 on, and the fetch stops at the credit budget. Rows append to
      data/processed/props_lines_hist.parquet, so a restart resumes where it stopped.
      Runs on Railway (where the key lives) when PROPS_HISTORY_CREDITS > 0; it never takes the
      account below CREDIT_FLOOR so live odds keep flowing.

Test  Each lined market gets the props backtest's projection for that player-game (point-in-time
      rates and minutes, nba/props_backtest.py; the same calibrated P(over) as live), the edge over
      the consensus vig-free probability, and the result graded at the consensus line, units at the
      median price on that line (no line shopping). Pushes and DNPs are void.

Gate  For each stat x side, the lowest edge floor (from FLOORS) whose props beat break-even at
      their own prices with n >= MIN_N in BOTH halves of the sample (older / newer games). A
      stat x side with no such floor gets no best props. Written to props_lines_backtest.json,
      which nba/props.qualifies reads.
"""
from __future__ import annotations

import base64
import gzip
import json
import os
import time

import numpy as np
import pandas as pd
import requests

from nba.config import ODDS_API_KEY, PROC, RAW
from nba.teams import NAME_TO_ABBR

BASE = "https://api.the-odds-api.com/v4/historical/sports/basketball_nba"
HIST = PROC / "props_lines_hist.parquet"
DONE = PROC / "props_lines_done.json"
OUT = PROC / "props_lines_backtest.json"
START = "2023-10-24"          # first full season with historical props
SNAP_MIN = 10
GAMES_PER_DAY = 3
CREDIT_FLOOR = 6000
FLOORS = [0.04, 0.06, 0.08, 0.10, 0.12, 0.15, 0.20]
MIN_N = 60
Z_GATE = 1.28           # a band's ROI must clear 1.28 standard errors above zero (one-sided 90%)


def _log(msg):
    try:
        from nba.pipeline import log
        log(msg)
    except Exception:
        print(msg, flush=True)


# ──── fetch ──────────────────────────────────────────────────────────
def _sample(seed: int = 7) -> list:
    """[(date, home, away, game_id)] in fetch order: dates shuffled, up to GAMES_PER_DAY each."""
    g = pd.read_parquet(RAW / "games.parquet")
    g = g[(g.date >= START) & (g.season_type.isin([2, 3]))]
    rng = np.random.default_rng(seed)
    out = []
    for d in rng.permutation(sorted(g.date.unique())):
        day = g[g.date == d]
        pick = day.iloc[rng.permutation(len(day))[:GAMES_PER_DAY]]
        out += [(d, r.home, r.away, r.game_id) for r in pick.itertuples()]
    return out


def fetch(budget: int, api_key: str | None = None) -> dict:
    from nba.props import MARKETS, parse
    key = api_key or ODDS_API_KEY
    if not key or budget <= 0:
        return {"spent": 0, "games": 0}
    done = json.loads(DONE.read_text()) if DONE.exists() else {"games": [], "spent": 0}
    seen = set(done["games"])
    todo = [x for x in _sample() if x[3] not in seen]
    events_cache, rows, remaining = {}, [], None
    spent0 = done["spent"]
    for d, home, away, gid in todo:
        if done["spent"] + 41 > budget:            # budget is the TOTAL across restarts
            break
        if remaining is not None and remaining - 41 < CREDIT_FLOOR:
            _log(f"props history: stopping, {remaining} credits left (floor {CREDIT_FLOOR})")
            break
        try:
            if d not in events_cache:      # ET date -> list at 23:00Z (evening tips not started yet)
                r = requests.get(f"{BASE}/events", timeout=30,
                                 params={"apiKey": key, "date": f"{d}T16:00:00Z"})
                r.raise_for_status()
                remaining = int(r.headers.get("x-requests-remaining", remaining or 10**9))
                done["spent"] += int(r.headers.get("x-requests-last", 1))
                evs = r.json().get("data", [])
                # a list taken at 16:00Z holds today's games; tomorrow's may appear too: keep by teams
                events_cache[d] = {(NAME_TO_ABBR.get(e["home_team"]), NAME_TO_ABBR.get(e["away_team"])): e
                                   for e in evs if str(e["commence_time"])[:10] in (d, str(pd.Timestamp(d) + pd.Timedelta(days=1))[:10])}
            ev = events_cache[d].get((home, away))
            if not ev:
                done["games"].append(gid)
                continue
            snap = (pd.Timestamp(ev["commence_time"]) - pd.Timedelta(minutes=SNAP_MIN)).strftime("%Y-%m-%dT%H:%M:%SZ")
            r = requests.get(f"{BASE}/events/{ev['id']}/odds", timeout=30, params={
                "apiKey": key, "date": snap, "regions": "us", "markets": ",".join(MARKETS),
                "oddsFormat": "american"})
            r.raise_for_status()
            remaining = int(r.headers.get("x-requests-remaining", remaining or 10**9))
            done["spent"] += int(r.headers.get("x-requests-last", 40))
            j = r.json()
            for m in parse(j.get("data") or {}):
                rows.append({"game_id": gid, "date": d, "home": home, "away": away, "snapshot": j.get("timestamp"),
                             "player": m["player"], "stat": m["stat"], "line": m["line"],
                             "p_over_book": m["p_over_book"], "med_over": m["med_over"], "med_under": m["med_under"],
                             "n_books": m["n_books"]})
            done["games"].append(gid)
        except Exception as e:
            _log(f"props history {d} {away}@{home} failed: {e}")
            time.sleep(2)
            continue
        if len(done["games"]) % 10 == 0:
            _save(rows, done)
            rows = []
            _log(f"props history: {len(done['games'])} games, {done['spent']} credits spent, {remaining} left")
    _save(rows, done)
    return {"spent": done["spent"] - spent0, "games": len(done["games"]), "remaining": remaining}


def _save(rows, done):
    if rows:
        n = pd.DataFrame(rows)
        old = pd.read_parquet(HIST) if HIST.exists() else None
        (pd.concat([old, n], ignore_index=True) if old is not None else n).to_parquet(HIST, index=False)
    DONE.write_text(json.dumps(done))


# ──── backtest ───────────────────────────────────────────────────────
def _units(price):
    """Win per unit staked at American odds. Rows pulled before the parse fix stored medians of
    raw prices, which can land inside (-100, 100) (median of -105 and +105 = 0): count those as
    even money."""
    price = np.asarray(price, dtype=float)
    price = np.where((price > -100) & (price < 100), 100.0, price)
    return np.where(price > 0, price / 100, 100 / np.abs(price))


def priced(P: pd.DataFrame | None = None) -> pd.DataFrame:
    """Every historical lined market with the point-in-time projection, calibrated P(over),
    edge, lean and the graded result."""
    from nba import props_backtest
    from nba.props import _cal, _norm_name, _sd_params, p_over
    h = pd.read_parquet(HIST)
    if P is None:
        P = props_backtest.build()
    P = P[P.game_id.isin(set(h.game_id))].copy()
    P["key"] = P["name"].map(_norm_name)
    h["key"] = h["player"].map(_norm_name)
    x = h.merge(P, on=["game_id", "key"], how="inner", suffixes=("", "_p"))
    sdp, cal = _sd_params(), _cal()
    x["actual"] = [r[r["stat"]] for r in x.to_dict("records")]
    from nba import props_model
    cal2 = props_model.load_cal()
    W = pd.read_parquet(props_model.WF) if props_model.WF.exists() else None
    if W is None:                                   # seeded copy (new file on an old volume)
        from nba.config import ROOT
        f = ROOT / "data_seed" / "processed" / props_model.WF.name
        W = pd.read_parquet(f) if f.exists() else None
    if W is not None and cal2:
        # v2: walk-forward predictions (each season from models fit on earlier seasons only)
        W["player_id"] = W.player_id.astype(str)
        x["player_id"] = x.player_id.astype(str)
        x = x.merge(W[["game_id", "player_id"] + [c for c in W if c[:3] in ("mu_", "med")]],
                    on=["game_id", "player_id"], how="inner")
        x["proj"] = [r[f"mu_{r['stat']}"] for r in x.to_dict("records")]
        x["med"] = [r[f"med_{r['stat']}"] for r in x.to_dict("records")]
        x["p_over"] = np.concatenate([props_model.p_over([m], [md], [l], s, cal2) for m, md, l, s
                                      in zip(x.proj, x.med, x.line, x.stat)]) if len(x) else []
        x["model"] = "v2"
    else:
        x["proj"] = [r[f"proj_{r['stat']}"] for r in x.to_dict("records")]
        x["med"] = x["proj"]
        x["p_over"] = [p_over(m, l, s, sdp, cal) for m, l, s in zip(x.proj, x.line, x.stat)]
        x["model"] = "v1"
    eo = x.p_over - x.p_over_book
    x["side"] = np.where(eo >= 0, "OVER", "UNDER")
    x["edge"] = eo.abs()
    diff = np.where(x.side == "OVER", x.actual - x.line, x.line - x.actual)
    x["win"] = np.where(diff > 0, 1.0, np.where(diff < 0, 0.0, np.nan))
    pr = np.where(x.side == "OVER", x.med_over, x.med_under)
    x["price"] = pr
    x["units"] = np.where(diff > 0, _units(pr), np.where(diff < 0, -1.0, 0.0))
    x["be"] = 1 / (1 + _units(pr))                    # break-even win rate at that price
    return x[x.win.notna()].reset_index(drop=True)


def _rec(d):
    n = len(d)
    return {"n": int(n), "hit": round(float(d.win.mean()), 4) if n else None,
            "be": round(float(d.be.mean()), 4) if n else None,
            "roi": round(float(d.units.mean()), 4) if n else None,
            "se": round(float(d.units.std() / np.sqrt(n)), 4) if n > 1 else None}


def report(x: pd.DataFrame) -> dict:
    mid = x.date.sort_values().iloc[len(x) // 2]
    out = {"n": int(len(x)), "games": int(x.game_id.nunique()), "dates": [x.date.min(), x.date.max()],
           "split_date": mid, "all": _rec(x),
           "model": str(x.model.iloc[0]) if len(x) else None,
           "mae": {s: {"model": round(float((d.proj - d.actual).abs().mean()), 3),
                       "model_median": round(float((d.med - d.actual).abs().mean()), 3),
                       "line": round(float((d.line - d.actual).abs().mean()), 3), "n": int(len(d))}
                   for s, d in x.groupby("stat")},
           "bands": {}, "gate": {}}
    for (s, side), d in x.groupby(["stat", "side"]):
        rows = []
        for f in FLOORS:
            q = d[d.edge >= f]
            a, b = q[q.date < mid], q[q.date >= mid]
            rows.append({"floor": f, **_rec(q), "older": _rec(a), "newer": _rec(b)})
        out["bands"][f"{s}|{side}"] = rows
        ok = [r["floor"] for r in rows                 # profitable in both halves AND clearly so overall
              if r["older"]["n"] >= MIN_N and r["newer"]["n"] >= MIN_N
              and r["older"]["roi"] > 0 and r["newer"]["roi"] > 0
              and r["roi"] > Z_GATE * r["se"]]
        if ok:
            out["gate"][f"{s}|{side}"] = min(ok)
    out["best_rule"] = best_rule(x, mid)
    # how much of the model to trust next to the book: logit P = a + b*logit(book) + c*logit(model)
    from nba.props_backtest import _fit_logistic, _logit
    y = ((x.side == "OVER") == (x.win == 1)).astype(float).values      # 1 = went over
    w = _fit_logistic(np.c_[_logit(x.p_over_book.values), _logit(x.p_over.values)], y)
    out["blend"] = {"intercept": round(float(w[0]), 3), "book": round(float(w[1]), 3), "model": round(float(w[2]), 3)}
    out["blend_oos"] = blend_oos(x, mid)
    out["ev_rule"] = ev_rule(x, mid)
    return out


BLEND_FLOORS = (0.0, 0.01, 0.02, 0.03, 0.04, 0.05)


def blend_oos(x: pd.DataFrame, mid) -> dict:
    """Is a book+model blend a better price than the model alone? (2026-12-14: live, the model's P for
    its side averaged 56% and hit 49.6% on 1,477 lines; the book said 50%.) Fit
    logit P(over) = a + b*logit(book) + c*logit(model) on the OLDER half only, then on the NEWER half
    take the blended lean and grade it by stat x side x blended-edge floor (median closing price)."""
    from nba.props_backtest import _fit_logistic, _logit
    old, new = x[x.date < mid], x[x.date >= mid].copy()
    if len(old) < 500 or len(new) < 500:
        return {}
    yo = ((old.side == "OVER") == (old.win == 1)).astype(float).values
    w = _fit_logistic(np.c_[_logit(old.p_over_book.values), _logit(old.p_over.values)], yo)
    z = w[0] + w[1] * _logit(new.p_over_book.values) + w[2] * _logit(new.p_over.values)
    pb = 1 / (1 + np.exp(-z))
    eo = pb - new.p_over_book.values
    new["bside"] = np.where(eo >= 0, "OVER", "UNDER")
    new["bedge"] = np.abs(eo)
    went_over = np.where(new.side == "OVER", new.win == 1, new.win == 0)
    diff_win = np.where(new.bside == "OVER", went_over, ~went_over)
    pr = np.where(new.bside == "OVER", new.med_over, new.med_under)
    new["win"] = diff_win.astype(float)
    new["units"] = np.where(diff_win, _units(pr), -1.0)
    new["be"] = 1 / (1 + _units(pr))
    new["price"] = pr
    yn = went_over.astype(float)
    brier = lambda p: round(float(np.mean((p - yn) ** 2)), 4)
    out = {"fit_on_older": {"intercept": round(float(w[0]), 3), "book": round(float(w[1]), 3), "model": round(float(w[2]), 3)},
           "brier_newer": {"book": brier(new.p_over_book.values), "model": brier(new.p_over.values), "blend": brier(pb)},
           "bands": {}}
    for (s, side), d in new.groupby(["stat", "bside"]):
        out["bands"][f"{s}|{side}"] = [{"floor": f, **_rec(d[d.bedge >= f])} for f in BLEND_FLOORS]
    return out


def ev_rule(x: pd.DataFrame, mid) -> dict:
    """The live best-prop rule (props.qualifies: blended P(win) x price) on the real lines, blend fit out
    of fold (5 folds by game). Only the MEDIAN closing price is stored, so this is the rule WITHOUT the
    better number it bets live: a floor for it, not its forecast."""
    from nba.props import BEST_PRICE, MAX_PER_GAME, MIN_BOOKS
    from nba.props_backtest import _fit_logistic, _logit
    over = np.where(x.side == "OVER", x.win == 1, x.win == 0)
    X = np.c_[_logit(x.p_over_book.values), _logit(x.p_over.values)]
    fold = x.game_id.astype("category").cat.codes.values % 5
    p = np.empty(len(x))
    for k in range(5):
        w = _fit_logistic(X[fold != k], over[fold != k].astype(float))
        p[fold == k] = 1 / (1 + np.exp(-(w[0] + X[fold == k] @ w[1:])))
    p = np.where(x.side == "OVER", p, 1 - p)
    d = x.assign(ev=p * (1 + _units(x.price)) - 1)
    pr = d.price.where(~d.price.between(-100, 100, inclusive="neither"), 100.0)
    d = d[pr.between(*BEST_PRICE) & (d.n_books >= MIN_BOOKS)].sort_values("ev", ascending=False)
    out = {}
    for f in (0.0, 0.01, 0.02, 0.03, 0.04):
        q = d[d.ev >= f]
        q = q[q.groupby("game_id").cumcount() < MAX_PER_GAME]
        out[str(f)] = {**_rec(q), "older": _rec(q[q.date < mid]), "newer": _rec(q[q.date >= mid])}
    return out


def best_rule(x: pd.DataFrame, mid=None) -> dict:
    """The edge rule used until 2026-12-23, replayed on the real lines: BEST_FLOORS (unders only), then the
    -150..+150 price window (median closing price of the side), then the biggest edges per game."""
    from nba.props import BEST_FLOORS, BEST_PRICE, MAX_PER_GAME
    mid = mid or x.date.sort_values().iloc[len(x) // 2]
    k = x.stat + "|" + x.side
    q = x[k.isin(BEST_FLOORS) & (x.edge >= k.map(BEST_FLOORS).fillna(9))]
    pr = q.price.where(~q.price.between(-100, 100, inclusive="neither"), 100.0)
    variants = {"floors": q, "floors+price": q[pr.between(*BEST_PRICE)]}
    for cap in sorted({3, MAX_PER_GAME}):
        v = variants["floors+price"].sort_values("edge", ascending=False)
        variants[f"floors+price+top{cap}"] = v[v.groupby("game_id").cumcount() < cap]
    out = {}
    for name, d in variants.items():
        out[name] = {**_rec(d), "older": _rec(d[d.date < mid]), "newer": _rec(d[d.date >= mid]),
                     "per_game": round(len(d) / max(x.game_id.nunique(), 1), 2),
                     "by_stat": {s: _rec(g) for s, g in d.groupby("stat")}}
    return out


def dump_to_log(x: pd.DataFrame, chunk: int = 3000):
    """The volume isn't reachable from outside Railway; the priced rows go to the log as gzip+base64
    so they can be pulled and studied offline."""
    cols = ["game_id", "date", "player", "stat", "line", "p_over_book", "med_over", "med_under", "n_books",
            "proj", "proj_min", "actual", "p_over", "side", "edge", "win", "units"]
    b = base64.b64encode(gzip.compress(x[cols].to_csv(index=False).encode())).decode()
    parts = [b[i:i + chunk] for i in range(0, len(b), chunk)]
    for i, p in enumerate(parts):
        _log(f"PROPSDUMP {i + 1}/{len(parts)} {p}")


def run(budget: int | None = None, dump: bool | None = None):
    """Fetch (up to the budget), refit the projection calibration, price, report, set the gate."""
    from nba import props_backtest
    budget = int(os.environ.get("PROPS_HISTORY_CREDITS", "0")) if budget is None else budget
    fetched = 0
    if budget > 0:
        before = len(json.loads(DONE.read_text())["games"]) if DONE.exists() else 0
        r = fetch(budget)
        fetched = r.get("games", 0) - before
        _log(f"props history fetch: {r}")
    if not HIST.exists():
        return None
    P = props_backtest.build()
    props_backtest.OUT.write_text(json.dumps(props_backtest.report(P), indent=1))
    x = priced(P)
    rep = report(x)
    OUT.write_text(json.dumps(rep, indent=1, default=str))
    _log(f"PROPSBT model {rep.get('model')}: {rep['n']} lined markets, {rep['games']} games {rep['dates']}: all {rep['all']} blend {rep['blend']}")
    for k, v in rep["mae"].items():
        _log(f"PROPSBT mae {k}: model mean {v['model']} median {v['model_median']} line {v['line']} (n={v['n']})")
    for k, rows in rep["bands"].items():
        _log(f"PROPSBT {k}: " + " | ".join(f">={r['floor']}: {r['n']} {r['hit']} roi {r['roi']} (old {r['older']['roi']} new {r['newer']['roi']})" for r in rows))
    _log(f"PROPSBT gate {rep['gate']}")
    for k, v in rep.get("best_rule", {}).items():
        _log(f"PROPSBT rule {k}: n {v['n']} ({v['per_game']}/game) hit {v['hit']} roi {v['roi']} se {v['se']} (old {v['older']['roi']} new {v['newer']['roi']})")
    if dump if dump is not None else fetched > 0:
        dump_to_log(x)
    return rep


if __name__ == "__main__":
    print(json.dumps(run(), indent=1, default=str))
