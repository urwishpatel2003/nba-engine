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
  LINEUP_REFRESH_MIN=10       inside 90 min of a tip: injuries + ESPN active lists / starters +
                              boards; 0 disables. Pulls odds too when the last pull is older than
  ODDS_PRETIP_MIN=30          minutes (the closing line for CLV; ~3 credits per pull, 0 = never).
"""
from __future__ import annotations

import json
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
    resp = app.make_response(render_template("index.html"))
    resp.headers["Cache-Control"] = "no-store"          # a redeploy shows up on the next load
    return resp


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


@app.get("/api/game/<game_id>")
def game(game_id):
    """Matchup page: the board's row for the game (projection, market, units, style, rotations,
    lineups, projected box) + recent form, head-to-head and the actual box score once final."""
    from nba import boxscore
    day = request.args.get("date")
    days = [day] if day else []
    t = pipeline.today_et()
    days += [d.strftime("%Y-%m-%d") for d in (t, t + pd.Timedelta(days=1), t - pd.Timedelta(days=1))]
    row, bday = None, None
    for d in days:
        b = load_board(d)
        row = next((g for g in (b or {}).get("games", []) if str(g["game_id"]) == str(game_id)), None)
        if row:
            bday = d
            break
    if row is None:
        return jsonify({"error": "game not on a stored board (boards cover yesterday, today, tomorrow)"}), 404
    out = {"game": row, "date": bday}
    try:
        out["form"] = {s: boxscore.recent_form(row[s], bday) for s in ("home", "away")}
        out["h2h"] = boxscore.head_to_head(row["home"], row["away"], bday)
        out["final_box"] = boxscore.final_box(game_id)
        out["last_meeting_box"] = boxscore.final_box(out["h2h"][0]["game_id"]) if out["h2h"] else None
    except Exception as e:
        out["history_error"] = str(e)
    return jsonify(out)


@app.get("/api/props")
def props_api():
    from nba import props as props_mod
    day = request.args.get("date") or pipeline.today_et().strftime("%Y-%m-%d")
    d = props_mod.load(day) or {"date": day, "props": []}
    try:
        d["model"] = json.loads((PROC / "props_model.json").read_text())
    except Exception:
        d["model"] = None
    return jsonify(d)


@app.get("/api/props/lines")
def props_lines_report():
    """Historical prop-lines test (nba/props_lines.py): the report and best-prop gate as JSON."""
    f = PROC / "props_lines_backtest.json"
    if not f.exists():
        return jsonify({"n": 0}), 404
    return app.response_class(f.read_text(), mimetype="application/json")


@app.get("/api/props/lines/rows")
def props_lines_rows():
    """The stored historical prop lines themselves (props_lines_hist.parquet on the volume) as CSV, so
    the real-lines tests can be re-run offline: game, player, stat, consensus line, vig-free book
    P(over), median prices, books. Only market data; projections are rebuilt from the repo."""
    from nba.props_lines import HIST
    if not HIST.exists():
        return jsonify({"n": 0}), 404
    import pandas as pd
    return app.response_class(pd.read_parquet(HIST).to_csv(index=False), mimetype="text/csv")


@app.get("/api/props/record")
def props_record():
    from nba import props as props_mod
    day = request.args.get("date")
    return jsonify(props_mod.grade_day(day) if day else props_mod.grade())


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
def _tip_window(now) -> bool:
    """True when a game on today's board tips within the next 90 minutes (or tipped < 10 min
    ago): that is when ESPN posts active lists and starters."""
    b = load_board(pipeline.today_et())
    for g in (b or {}).get("games", []):
        t = pd.Timestamp(g.get("tip_utc")) if g.get("tip_utc") else None
        if t is None or g.get("status") == "STATUS_FINAL":
            continue
        mins = (t - now.tz_convert("UTC")).total_seconds() / 60
        if -10 <= mins <= 90:
            return True
    return False


def _scheduler():
    hour = int(os.environ.get("REFRESH_HOUR", "9"))
    every = int(os.environ.get("ODDS_REFRESH_MIN", "120"))
    daily = os.environ.get("REFRESH_DAILY", "1") == "1"
    last_full_day, last_light = None, 0.0
    time.sleep(20)
    try:
        pipeline.summary()                          # yesterday + today into the logs on every boot
    except Exception as e:
        pipeline.log(f"summary failed: {e}")
    lineup_every = int(os.environ.get("LINEUP_REFRESH_MIN", "10"))
    last_lineup = 0.0
    if daily and not (PROC / "state.pkl").exists():
        pipeline.run("full")
        last_full_day, last_light = pipeline.today_et().date(), time.time()
    while True:
        now = pd.Timestamp.now(tz=TZ)
        try:
            if daily and now.hour >= hour and last_full_day != now.date():
                pipeline.run("full")
                last_full_day, last_light = now.date(), time.time()
            elif every > 0 and 10 <= now.hour < 23 and time.time() - last_light >= every * 60:
                pipeline.run("light")
                last_light = last_lineup = time.time()
            elif lineup_every > 0 and time.time() - last_lineup >= lineup_every * 60 and _tip_window(now):
                pipeline.run("lineups")
                last_lineup = time.time()
        except Exception as e:
            pipeline.log(f"scheduler error: {e}")
        time.sleep(60)


def _props_boot():
    """On boot: fit the v2 prop models if the volume has none, then (re)grade the historical prop
    lines and refresh the best-prop gate (nba/props_lines.py; fetches only while
    PROPS_HISTORY_CREDITS has budget left, and resumes, so a restart costs nothing twice)."""
    time.sleep(90)
    try:
        from nba import props_lines, props_model
        if not props_model.MODEL.exists():
            with pipeline._LOCK:
                props_model.fit_live(log=pipeline.log)
        from nba import appearance
        if not appearance.PATH.exists():
            appearance.fit(log=pipeline.log)
        props_lines.run()
    except Exception as e:
        pipeline.log(f"props boot failed: {e}")


if os.environ.get("SCHEDULER", "1") == "1" and not os.environ.get("NBA_NO_SCHEDULER"):
    threading.Thread(target=_scheduler, daemon=True).start()
    threading.Thread(target=_props_boot, daemon=True).start()


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=False)
