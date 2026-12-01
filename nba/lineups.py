"""
nba/lineups.py  —  who is actually dressing / starting tonight (ESPN)
=====================================================================
Two ESPN feeds, read on every light refresh and on the pre-tip lineup refresh:

  game roster   core .../events/{id}/competitions/{id}/competitors/{team}/roster
                ~30-60 min before tip ESPN replaces the full team roster with the ACTIVE list
                for the game (every entry gets a didNotPlay/starter flag; seen 2026-12-01:
                IND/CLE 11-12 names at T-30 min vs 17 for a 11 PM tip). Once posted it is the
                truth: anyone not on it is inactive. At tip the five starters are flagged.
  depth chart   site .../teams/{id}/depthcharts — rank-1 player at PG/SG/SF/PF/C is the
                projected starting five, with the latest injury status attached. Used before
                the active list exists.

`fetch(sched)` -> {game_id: {TEAM: {"posted": bool, "active": [ids], "starters": [ids],
                   "starters_src": "official"|"depth"|None}}}, cached to PROC/lineups.json so a
failed call keeps the last good answer.
"""
from __future__ import annotations

import json

from nba.config import PROC
from nba.espn import CORE, SITE, _get

POSITIONS = ("pg", "sg", "sf", "pf", "c")
CACHE = PROC / "lineups.json"


def game_roster(event_id: str, team_id: str) -> dict:
    r = _get(f"{CORE}/events/{event_id}/competitions/{event_id}/competitors/{team_id}/roster")
    e = r.get("entries", []) or []
    posted = any(x.get("didNotPlay") or x.get("starter") or x.get("active") for x in e)
    return {"posted": bool(posted),
            "active": [str(x["playerId"]) for x in e] if posted else [],
            "starters": [str(x["playerId"]) for x in e if x.get("starter")]}


def depth_starters(team_id: str) -> list[str]:
    j = _get(f"{SITE}/teams/{team_id}/depthcharts")
    dc = (j.get("depthchart") or [{}])[0].get("positions", {})
    out = []
    for pos in POSITIONS:
        ath = (dc.get(pos) or {}).get("athletes") or []
        for a in ath:                                    # first healthy name at the spot
            st = ((a.get("injuries") or [{}])[0].get("status") or "").lower()
            if st in ("out", "doubtful", "suspended"):
                continue
            pid = str(a.get("id", ""))
            if pid and pid not in out:
                out.append(pid)
                break
    return out


def load() -> dict:
    try:
        return json.loads(CACHE.read_text())
    except Exception:
        return {}


def fetch(sched: list[dict], log=print) -> dict:
    cache = load()
    for g in sched:
        if g.get("status") not in (None, "STATUS_SCHEDULED", "STATUS_IN_PROGRESS", "STATUS_HALFTIME",
                                   "STATUS_END_PERIOD", "STATUS_FINAL"):
            continue
        cur = cache.get(g["game_id"], {})
        for side in ("home", "away"):
            team, tid = g[side], g.get(f"{side}_tid")
            if not tid:
                continue
            prev = cur.get(team, {})
            if prev.get("posted") and len(prev.get("starters", [])) == 5:
                continue                                  # final answer already stored
            try:
                r = game_roster(g["game_id"], tid)
            except Exception as e:
                log(f"lineup roster {team} failed: {e}")
                r = {"posted": prev.get("posted", False), "active": prev.get("active", []), "starters": []}
            if len(r["starters"]) == 5:
                r["starters_src"] = "official"
            else:
                try:
                    r["starters"], r["starters_src"] = depth_starters(tid), "depth"
                except Exception as e:
                    log(f"depth chart {team} failed: {e}")
                    r["starters"], r["starters_src"] = prev.get("starters", []), prev.get("starters_src")
            cur[team] = r
        cache[g["game_id"]] = cur
    if len(cache) > 120:                                  # keep ~a week of games
        for k in list(cache)[:-120]:
            cache.pop(k)
    CACHE.write_text(json.dumps(cache))
    return cache
