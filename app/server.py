"""
app/server.py  —  Flask dashboard + JSON API (Railway: gunicorn app.server:app)
===============================================================================
Pages (hash-routed SPA in app/templates/index.html):
  #/slate      today's board: projections, market lines, edges, flags
  #/game/<id>  matchup page: components, guards/wings/bigs, style, rosters, injuries
  #/teams      power ratings (squad talent, adjusted ratings, style profile)
  #/backtest   walk-forward results vs the market
  #/record     live ledger graded on finals
  #/refresh    run a refresh (needs REFRESH_TOKEN)

API:
  GET  /api/slate?date=YYYY-MM-DD   (builds from cached state + cached odds if no board yet)
  GET  /api/teams   GET /api/backtest   GET /api/record   GET /api/health
  POST /api/refresh?kind=full|light   header X-Refresh-Token or ?token=   (REFRESH_TOKEN)
  GET  /api/refresh/status

Scheduler (in-process thread, one gunicorn worker):
  REFRESH_DAILY=1 (default)   full refresh at REFRESH_HOUR ET (default 9)
  ODDS_REFRESH_MIN=120        light refresh (odds + injuries + boards) every N minutes
                              between 10:00 and 23:00 ET; 0 disables. Each costs 3 Odds-API credits.
"""
from __future__ import annotations

import os
import threading
import time

import pandas as pd
from flask import Flask, jsonify, request, render_template

from nba import pipeline, ledger
from nba.config import PROC, TZ
from nba.slate import load_board
from nba.teams import TEAMS

app = Flask(__name__, template_folder="templates")


def _token_ok():
    want = os.environ.get("REFRESH_TOKEN", "")
    body = request.get_json(silent=True) or {}
    got = request.headers.get("X-Refresh-Token") or request.args.get("token") or body.get("token")
    return bool(want) and got == want


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/api/health")
def health():
    ok = (PROC / "state.pkl").exists() and (PROC / "engine.pkl").exists()
    # always 200 so Railway's healthcheck passes while the first build runs; `ok` says if a model is loaded
    return jsonify({"ok": ok, "status": {k: v for k, v in pipeline.STATUS.items() if k != "log"}})


@app.get("/api/slate")
def slate():
    day = request.args.get("date") or pipeline.today_et().strftime("%Y-%m-%d")
    b = load_board(day)
    if b is None:
        try:
            pipeline.light_refresh(days=[pd.Timestamp(day)], fetch_odds=False)
            b = load_board(day)
        except Exception as e:
            return jsonify({"date": day, "games": [], "error": f"no board yet: {e}"})
    return jsonify(b or {"date": day, "games": []})


@app.get("/api/teams")
def teams():
    L, eng, _ = pipeline.load_artifacts()
    today = pipeline.today_et()
    rows = []
    for t in TEAMS:
        rot = L.rotation(t, today)
        sq = L.squad(t, rot)
        r = {"team": t, "name": TEAMS[t], "talent": round(sq["talent"], 2),
             **{f"t_{k}": round(sq[f"t_{k}"], 2) for k in ("G", "W", "B")},
             "ortg": round(L.tget(t, "ortg"), 1), "drtg": round(L.tget(t, "drtg"), 1),
             "pace": round(L.tget(t, "pace"), 1)}
        r["net"] = round(r["ortg"] - r["drtg"], 1)
        for k in ("efg", "tov", "orb", "ftr", "par3"):
            r[k] = round(L.tget(t, k), 3)
            r["d" + k] = round(L.tget(t, "d" + k), 3)
        for k in ("G", "W", "B"):
            r[f"off_{k}"] = round(L.tget(t, f"off_{k}"), 1)
            r[f"def_{k}"] = round(L.tget(t, f"def_{k}"), 1)
        rows.append(r)
    rows = pd.DataFrame(rows).sort_values("net", ascending=False).to_dict("records")
    return jsonify({"teams": rows, "league": {k: round(v, 4) for k, v in L.lg.items()}})


@app.get("/api/backtest")
def backtest():
    _, eng, bt = pipeline.load_artifacts()
    return jsonify({"report": bt, "model": eng.to_json()})


@app.get("/api/record")
def record():
    return jsonify(ledger.grade())


@app.post("/api/refresh")
def refresh():
    if not _token_ok():
        return jsonify({"error": "bad or missing token (set REFRESH_TOKEN)"}), 403
    kind = request.args.get("kind", "light")
    if pipeline.STATUS["running"]:
        return jsonify({"started": False, "reason": "already running"}), 409
    threading.Thread(target=pipeline.run, kwargs={"kind": kind}, daemon=True).start()
    return jsonify({"started": True, "kind": kind}), 202


@app.get("/api/refresh/status")
def refresh_status():
    return jsonify(pipeline.STATUS)


# ──── scheduler ──────────────────────────────────────────────────────
def _scheduler():
    hour = int(os.environ.get("REFRESH_HOUR", "9"))
    every = int(os.environ.get("ODDS_REFRESH_MIN", "120"))
    daily = os.environ.get("REFRESH_DAILY", "1") == "1"
    last_full_day, last_light = None, 0.0
    time.sleep(20)
    if daily and not (PROC / "state.pkl").exists():
        pipeline.run("full")
        last_full_day = pipeline.today_et().date()
    while True:
        now = pd.Timestamp.now(tz=TZ)
        try:
            if daily and now.hour >= hour and last_full_day != now.date():
                pipeline.run("full")
                last_full_day, last_light = now.date(), time.time()
            elif every > 0 and 10 <= now.hour < 23 and time.time() - last_light >= every * 60:
                pipeline.run("light")
                last_light = time.time()
        except Exception as e:
            pipeline.log(f"scheduler error: {e}")
        time.sleep(60)


if os.environ.get("SCHEDULER", "1") == "1" and not os.environ.get("NBA_NO_SCHEDULER"):
    threading.Thread(target=_scheduler, daemon=True).start()


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=False)
