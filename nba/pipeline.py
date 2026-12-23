"""
nba/pipeline.py  —  the daily job (and the light odds refresh)
==============================================================
full refresh  (once a day, morning ET; ~1-2 min):
  1. ESPN: fetch every final since the last stored game        nba/espn.update_history
  2. rebuild point-in-time state over all history              nba/state.build
  3. refit the engine on every game since TRAIN_START          nba/model.Engine
  4. walk-forward backtest (so the page's hit rates are fresh)  nba/backtest
  5. board for today + tomorrow                                 (see light refresh)

light refresh  (every ODDS_REFRESH_MIN during the day; seconds):
  injuries (ESPN) + odds (Odds API, 3 credits) + scoreboard -> boards -> ledger

State and model are pickled to data/processed/ so the web server can boot and serve the
board without rebuilding anything.

Usage:
  python -m nba.pipeline                 # full refresh
  python -m nba.pipeline --light         # odds/injuries/boards only
  python -m nba.pipeline --date 2026-12-02 --light
"""
from __future__ import annotations

import argparse
import json
import pickle
import threading
import time
import traceback
from datetime import timedelta

import pandas as pd

from nba import espn, odds as odds_mod, ledger, lineups as lineups_mod, props as props_mod
from nba.config import PROC, TZ
from nba.slate import build_board, save_board

STATUS = {"running": False, "last_full": None, "last_light": None, "last_error": None, "log": []}
_LOCK = threading.Lock()
_CACHE = {}


def log(msg):
    line = f"{pd.Timestamp.now(tz=TZ).strftime('%m-%d %H:%M:%S')}  {msg}"
    print(line, flush=True)
    STATUS["log"] = (STATUS["log"] + [line])[-60:]


def today_et():
    return pd.Timestamp.now(tz=TZ).normalize().tz_localize(None)


def load_artifacts(force=False):
    if force or "L" not in _CACHE:
        with open(PROC / "state.pkl", "rb") as f:
            _CACHE["L"] = pickle.load(f)
        with open(PROC / "engine.pkl", "rb") as f:
            _CACHE["eng"] = pickle.load(f)
        bt = PROC / "backtest.json"
        _CACHE["bt"] = json.loads(bt.read_text()) if bt.exists() else None
    return _CACHE["L"], _CACHE["eng"], _CACHE["bt"]


def summary():
    """Plain-text daily report into the logs (readable from Railway when the site is not):
    yesterday's graded leans and the running records, then today's Top Picks and leans."""
    from nba.slate import load_board
    try:
        r = ledger.grade()
        fmt = lambda k: (lambda v: f"{v.get('w', 0)}-{v.get('l', 0)}" + (f" ({v['units']:+.1f}u)" if v.get("units") is not None else ""))(r.get(k) or {})
        log(f"SUMMARY records  Top ATS {fmt('top_ats')} | Top totals {fmt('top_ou')} | all ATS {fmt('ats_all')} | all O/U {fmt('ou_all')}")
        y = (today_et() - timedelta(days=1)).strftime("%Y-%m-%d")
        for x in [x for x in r.get("rows", []) if x["date"] == y]:
            res = lambda w: "push" if w is None else ("W" if w else "L")
            top = ("ATS#%d " % x["ats_rank"] if x.get("ats_rank") else "") + ("OU#%d " % x["ou_rank"] if x.get("ou_rank") else "")
            log(f"SUMMARY {y} {x['away']}@{x['home']} {x['away_pts']}-{x['home_pts']}  {top}"
                f"{x.get('pick_side')} {x.get('pick_line')} (edge {x.get('edge')}) {res(x.get('ats_win'))}  "
                f"{x.get('pick_total')} {x.get('total_line')} (edge {x.get('t_edge')}) {res(x.get('ou_win'))}")
    except Exception as e:
        log(f"SUMMARY record failed: {e}")
    for d in (today_et(), today_et() + timedelta(days=1)):
        b = load_board(d)
        if not b:
            continue
        for g in sorted(b["games"], key=lambda g: (g.get("ats_rank") or 9, g.get("ou_rank") or 9)):
            top = ("ATS#%d " % g["ats_rank"] if g.get("ats_rank") else "") + ("OU#%d " % g["ou_rank"] if g.get("ou_rank") else "")
            log(f"SUMMARY {b['date']} {g['away']}@{g['home']} tip {str(g.get('tip_utc'))[11:16]}Z  {top}"
                f"proj {g.get('pred_away')}-{g.get('pred_home')}  spread {g.get('spread_home')} edge {g.get('edge')} -> {g.get('pick_side')}  "
                f"total {g.get('total_line')} model {g.get('pred_total')} edge {g.get('t_edge')} -> {g.get('pick_total')}")


def full_refresh(fetch=True):
    from nba.state import build
    from nba.model import Engine
    from nba.backtest import run as run_backtest, TRAIN_START
    if fetch:
        try:
            espn.update_history(log=log)
        except Exception as e:
            log(f"history update failed (continuing on stored data): {e}")
    t = time.time()
    F, L = build(return_state=True)
    F.to_parquet(PROC / "features.parquet", index=False)
    with open(PROC / "state.pkl", "wb") as f:
        pickle.dump(L, f)
    log(f"state rebuilt: {len(F)} games in {time.time() - t:.0f}s")
    eng = Engine().fit(F[F.date >= TRAIN_START])
    from nba.totals import TotalsModel
    eng.totals = TotalsModel().fit(F[F.date >= TRAIN_START])      # market-anchored total (nba/totals.py)
    eng.save()
    with open(PROC / "engine.pkl", "wb") as f:
        pickle.dump(eng, f)
    _, rep = run_backtest(F)
    try:
        from nba import props_backtest
        props_backtest.OUT.write_text(json.dumps(props_backtest.report(props_backtest.build()), indent=1))
        from nba import props_lines, props_model
        props_model.fit_live(log=log)                  # v2 player projections for live props
        from nba import appearance
        appearance.fit(log=log)                        # P(gets in | dressed) for the box (deep bench)
        if props_lines.HIST.exists():
            props_lines.run(budget=0, dump=False)      # re-grade the historical lines, refresh the gate
    except Exception as e:
        log(f"props backtest failed: {e}")
    log(f"backtest: {rep['n_games']} games, ATS {rep['ats'][0]['hit']:.3f}, margin MAE {rep['margin']['model_mae']} vs mkt {rep['margin']['market_mae']}")
    load_artifacts(force=True)
    STATUS["last_full"] = pd.Timestamp.now(tz=TZ).isoformat()
    summary()


PROPS_PRETIP_MIN = 40       # re-pull a game's prop lines once it is this close to tip ...
PROPS_PRETIP_AGE = 25       # ... and its prices are older than this


def _props_pretip(scheds: dict, pr: dict) -> dict:
    """Best props appear when lineups post, but the regular pull can be 4 hours old by then, so picks
    were priced at numbers no longer on offer. Re-pull just the games about to tip (4 credits a game,
    once or twice each), never below 300 credits so the main odds keep flowing."""
    import os
    left = pr.get("remaining")
    if int(os.environ.get("PROPS_REFRESH_MIN", "240")) <= 0 or (left is not None and float(left) < 300):
        return pr
    now, due = pd.Timestamp.now(tz="UTC"), set()
    for g in (g for v in scheds.values() for g in v):
        if g.get("status") != "STATUS_SCHEDULED" or not g.get("tip_utc"):
            continue
        t = pd.Timestamp(g["tip_utc"])
        t = t.tz_localize("UTC") if t.tzinfo is None else t
        k = f"{g['home']}|{g['away']}"
        ev = (pr.get("events") or {}).get(k) or {}
        age = (time.time() - (ev.get("fetched_at") or pr.get("fetched_at") or 0)) / 60
        if 0 < (t - now).total_seconds() / 60 <= PROPS_PRETIP_MIN and age > PROPS_PRETIP_AGE:
            due.add(k)
    if not due:
        return pr
    try:
        new = props_mod.fetch(log=log, only=due)
        if new.get("error"):
            return pr
        log(f"props pre-tip: {', '.join(sorted(due))}, {new.get('remaining')} credits left")
        return new
    except Exception as e:
        log(f"props pre-tip fetch failed: {e}")
        return pr


def _props_odds() -> dict:
    """Player-prop lines: pulled at most every PROPS_REFRESH_MIN (default 240) between 10:00 and
    22:00 ET (~4 credits per game per pull), else the cache. PROPS_REFRESH_MIN=0 turns props off."""
    import os
    every = int(os.environ.get("PROPS_REFRESH_MIN", "240"))
    pr = props_mod.cached()
    now = pd.Timestamp.now(tz=TZ)
    if every <= 0 or not (10 <= now.hour < 22):
        return pr
    if (time.time() - (pr.get("fetched_at") or 0)) / 60 < every:
        return pr
    try:
        pr = props_mod.fetch(log=log)
        if pr.get("error"):
            log(f"props: {pr['error']}")
            return props_mod.cached()
        log(f"props: {len(pr['events'])} games, {pr.get('remaining')} credits left")
    except Exception as e:
        log(f"props fetch failed: {e}")
        pr = props_mod.cached()
    return pr


def _sched_from_board(d) -> list:
    """ESPN unreachable: rebuild the day's schedule from the last saved board, so odds keep
    flowing into it. Status comes from the tip time (a game past tip counts as started and stays
    locked), scores stay as last seen."""
    from nba.slate import load_board
    b = load_board(d)
    if not b:
        return []
    now = pd.Timestamp.now(tz="UTC")
    out = []
    for g in b.get("games", []):
        tip = pd.Timestamp(g["tip_utc"]) if g.get("tip_utc") else None
        if tip is not None and tip.tzinfo is None:
            tip = tip.tz_localize("UTC")
        st = g.get("status") or "STATUS_SCHEDULED"
        if st == "STATUS_SCHEDULED" and tip is not None and now >= tip:
            st = "STATUS_IN_PROGRESS"
        t = g.get("teams") or {}
        out.append({"game_id": g["game_id"], "tip_utc": g.get("tip_utc"), "status": st,
                    "home": g["home"], "away": g["away"], "neutral": g.get("neutral", 0),
                    "home_pts": g.get("home_pts"), "away_pts": g.get("away_pts"), "period": g.get("period"),
                    "home_logo": (t.get("home") or {}).get("logo"), "away_logo": (t.get("away") or {}).get("logo"),
                    "home_rec": (t.get("home") or {}).get("record"), "away_rec": (t.get("away") or {}).get("record"),
                    "refs": g.get("refs", "")})
    return out


def _attach_refs(sched: list):
    """Referee crews (posted the morning of the game) onto the schedule rows; cached so a crew is
    fetched once. Failures leave the crew empty (= an average crew)."""
    p = PROC / "refs_live.json"
    cache = json.loads(p.read_text()) if p.exists() else {}
    for g in sched:
        gid = str(g["game_id"])
        if not cache.get(gid) and g.get("status") in (None, "STATUS_SCHEDULED"):
            try:
                cache[gid] = espn.officials(gid)
            except Exception as e:
                log(f"officials {gid} failed: {e}")
        g["refs"] = cache.get(gid, "")
    p.write_text(json.dumps(dict(list(cache.items())[-400:])))


def light_refresh(days=None, fetch_odds=True):
    L, eng, bt = load_artifacts()
    days = days or [today_et(), today_et() + timedelta(days=1)]
    try:
        inj = espn.injuries()
        inj.to_csv(PROC / "injuries.csv", index=False)
    except Exception as e:
        log(f"injuries failed: {e}")
        inj = pd.read_csv(PROC / "injuries.csv", dtype=str) if (PROC / "injuries.csv").exists() else pd.DataFrame(
            columns=["team", "player_id", "name", "status", "date", "detail"])
    inj = inj.fillna("")
    od = odds_mod.cached()
    if fetch_odds:
        try:
            od = odds_mod.fetch()
            if od.get("error"):
                log(f"odds: {od['error']}")
                od = odds_mod.cached()
            else:
                log(f"odds: {len(od['games'])} games, {od.get('remaining')} credits left")
        except Exception as e:
            log(f"odds failed (using cache): {e}")
            od = odds_mod.cached()
    scheds = {}
    for d in sorted(set(days) | {max(days) + timedelta(days=1)}):   # +1 day: who plays again tomorrow
        try:
            scheds[d] = espn.scoreboard(d)
        except Exception as e:
            fb = _sched_from_board(d)
            if fb:
                scheds[d] = fb
            if d in days:
                log(f"scoreboard {d.date()} failed ({e}); {'using the saved board schedule' if fb else 'no saved board'}")
    upcoming = [g for v in scheds.values() for g in v]
    pr = _props_pretip(scheds, _props_odds())
    for d in days:
        if d not in scheds:
            continue
        sched = scheds[d]
        _attach_refs(sched)
        ledger.freeze_started({g["game_id"]: g["status"] for g in sched})
        try:
            lu = lineups_mod.fetch(sched, log=log)
        except Exception as e:
            log(f"lineups failed (using cache): {e}")
            lu = lineups_mod.load()
        b = build_board(d, L, eng, sched, inj, od, bt, lu, upcoming)
        preds = None
        try:                                   # learned minutes (and v2 prop means) for the box
            from nba import props_model, boxscore
            preds = props_model.predict_board([b])
            boxscore.apply_model_minutes(b, preds)
        except Exception as e:
            log(f"minutes model failed (box keeps the re-spread): {e}")
        save_board(b)
        try:
            props_mod.freeze_started({g["game_id"]: g["status"] for g in sched})
            rows = props_mod.price_board(b, pr, preds)
            props_mod.save(b["date"], rows, pr.get("fetched_at"))
            nb = sum(bool(r.get("is_best")) for r in rows)
            if rows:
                props_mod.record(rows)
                log(f"props {b['date']}: {len(rows)} lined markets, {nb} best")
        except Exception as e:
            log(f"props pricing failed: {e}")
        n = ledger.record(b)
        log(f"board {b['date']}: {len(b['games'])} games ({n} ledger rows open)")
    STATUS["last_light"] = pd.Timestamp.now(tz=TZ).isoformat()


def run(kind="full", **kw):
    """Thread-safe entry for the server and the scheduler."""
    if not _LOCK.acquire(blocking=False):
        return False
    STATUS["running"] = kind
    try:
        if kind == "full":
            full_refresh(**kw)
        if kind == "lineups":                      # pre-tip: injuries + active lists; odds only if stale
            import os
            age_min = (time.time() - (odds_mod.cached().get("fetched_at") or 0)) / 60
            pretip = int(os.environ.get("ODDS_PRETIP_MIN", "30"))   # a closing line within ~30 min of tip
            light_refresh(days=[today_et()], fetch_odds=pretip > 0 and age_min >= pretip)
        else:
            light_refresh()
        STATUS["last_error"] = None
    except Exception as e:
        STATUS["last_error"] = f"{e}"
        log("ERROR " + traceback.format_exc()[-800:])
    finally:
        STATUS["running"] = False
        _LOCK.release()
    return True


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--light", action="store_true")
    ap.add_argument("--no-fetch", action="store_true", help="skip the ESPN history update")
    ap.add_argument("--date")
    a = ap.parse_args()
    if a.light:
        light_refresh(days=[pd.Timestamp(a.date)] if a.date else None)
    else:
        full_refresh(fetch=not a.no_fetch)
        try:
            light_refresh(days=[pd.Timestamp(a.date)] if a.date else None)
        except Exception as e:
            log(f"light refresh failed: {e}")
