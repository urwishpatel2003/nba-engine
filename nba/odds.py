"""
nba/odds.py  —  live market lines from The Odds API
===================================================
One request per refresh: /v4/sports/basketball_nba/odds, markets=spreads,totals,h2h,
regions=us (costs 3 credits per call). The key comes from ODDS_API_KEY — never committed.

Per game we keep the CONSENSUS (median across books) home spread and total, plus the best
available price on each side, keyed by (home_abbr, away_abbr). Spread convention matches
nba/espn.py: `spread_home` is the home team's own line, negative = home favored.

Responses are cached to data/processed/odds_cache.json with a timestamp so a page load
never spends credits; only the refresh job calls the API.
"""
from __future__ import annotations

import json
import statistics
import time

import requests

from nba.config import ODDS_API_KEY, PROC
from nba.teams import NAME_TO_ABBR

URL = "https://api.the-odds-api.com/v4/sports/basketball_nba/odds"
CACHE = PROC / "odds_cache.json"


def fetch(api_key: str | None = None) -> dict:
    """Pull live lines and write the cache. Returns {"fetched_at", "remaining", "games": {...}}."""
    key = api_key or ODDS_API_KEY
    if not key:
        return {"error": "ODDS_API_KEY not set", "games": {}}
    r = requests.get(URL, params={"apiKey": key, "regions": "us", "markets": "spreads,totals,h2h",
                                  "oddsFormat": "american", "dateFormat": "iso"}, timeout=25)
    r.raise_for_status()
    out = {"fetched_at": time.time(), "remaining": r.headers.get("x-requests-remaining"),
           "used": r.headers.get("x-requests-used"), "games": parse(r.json())}
    CACHE.write_text(json.dumps(out))
    try:
        snapshot(out)
    except Exception as e:                       # history is a nice-to-have; never fail a refresh on it
        print(f"odds history write failed: {e}", flush=True)
    return out


HISTORY = PROC / "odds_history.parquet"


def snapshot(od: dict):
    """Append one row per game per pull: consensus + best prices. This is the line history the
    closing-line-value numbers are measured on (the archive only has one line per game)."""
    import pandas as pd
    rows = []
    for k, g in (od.get("games") or {}).items():
        H, A = k.split("|")
        b = g.get("best") or {}
        r = {"fetched_at": pd.Timestamp(od["fetched_at"], unit="s", tz="UTC"), "home": H, "away": A,
             "commence_time": g.get("commence_time"), "spread_home": g.get("spread_home"),
             "total_line": g.get("total_line"), "ml_home": g.get("ml_home"), "ml_away": g.get("ml_away"),
             "n_books": g.get("n_books")}
        for side in ("home", "away", "over", "under"):
            x = b.get(side) or {}
            r[f"best_{side}_point"], r[f"best_{side}_price"], r[f"best_{side}_book"] = x.get("point"), x.get("price"), x.get("book")
        rows.append(r)
    if not rows:
        return
    new = pd.DataFrame(rows)
    old = pd.read_parquet(HISTORY) if HISTORY.exists() else None
    df = pd.concat([old, new], ignore_index=True) if old is not None else new
    cut = pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=400)          # keep a season and change
    df[pd.to_datetime(df["fetched_at"], utc=True) >= cut].to_parquet(HISTORY, index=False)


def parse(events: list) -> dict:
    games = {}
    for ev in events:
        H, A = NAME_TO_ABBR.get(ev.get("home_team")), NAME_TO_ABBR.get(ev.get("away_team"))
        if not H or not A:
            continue
        sp, tot, ml_h, ml_a, books = [], [], [], [], []
        best = {"home": None, "away": None, "over": None, "under": None}
        for bk in ev.get("bookmakers", []):
            for m in bk.get("markets", []):
                oc = {o["name"]: o for o in m.get("outcomes", [])}
                if m["key"] == "spreads" and ev["home_team"] in oc:
                    h = oc[ev["home_team"]]
                    sp.append(float(h["point"]))
                    books.append(bk["key"])
                    for side, o in (("home", h), ("away", oc.get(ev["away_team"]))):
                        if o and (best[side] is None or (o["point"], o["price"]) > (best[side]["point"], best[side]["price"])):
                            best[side] = {"point": o["point"], "price": o["price"], "book": bk["title"]}
                elif m["key"] == "totals" and "Over" in oc:
                    tot.append(float(oc["Over"]["point"]))
                    o, u = oc["Over"], oc.get("Under")
                    if best["over"] is None or (-o["point"], o["price"]) > (-best["over"]["point"], best["over"]["price"]):
                        best["over"] = {"point": o["point"], "price": o["price"], "book": bk["title"]}
                    if u and (best["under"] is None or (u["point"], u["price"]) > (best["under"]["point"], best["under"]["price"])):
                        best["under"] = {"point": u["point"], "price": u["price"], "book": bk["title"]}
                elif m["key"] == "h2h":
                    if ev["home_team"] in oc:
                        ml_h.append(oc[ev["home_team"]]["price"])
                    if ev["away_team"] in oc:
                        ml_a.append(oc[ev["away_team"]]["price"])
        games[f"{H}|{A}"] = {
            "commence_time": ev.get("commence_time"),
            "spread_home": statistics.median(sp) if sp else None,
            "total_line": statistics.median(tot) if tot else None,
            "ml_home": statistics.median(ml_h) if ml_h else None,
            "ml_away": statistics.median(ml_a) if ml_a else None,
            "n_books": len(set(books)), "best": best,
        }
    return games


def cached() -> dict:
    try:
        return json.loads(CACHE.read_text())
    except Exception:
        return {"games": {}}


def lookup(odds: dict, home: str, away: str) -> dict | None:
    return (odds.get("games") or {}).get(f"{home}|{away}")
