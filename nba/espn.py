"""
nba/espn.py  —  ESPN public API: schedule, box scores, archived lines, injuries
===============================================================================
The ONLY module (with nba/odds.py) that touches the network. Everything else reads the
parquet tables under data/raw/:

  games.parquet    one row per final game: teams, score, periods, team box (FG/3P/FT,
                   OREB/DREB, TOV, AST) for both sides
  players.parquet  one row per player per game: minutes + full box line, ESPN position,
                   starter / did-not-play flags
  lines.parquet    pregame market per game: `spread_home` and `total_line`

SPREAD CONVENTION (do not get this wrong — see tests/test_spread_convention.py):
  `spread_home` is the number ADDED TO THE HOME SCORE, i.e. the home team's own line.
  NEGATIVE = home favored ("BOS -6.5" at home -> -6.5).
  Home covers  iff  (home_pts - away_pts) + spread_home > 0.
  Market home margin = -spread_home.
ESPN's `details` string ("DEN -4.5") names the favorite; we derive the sign from it rather
than trusting the bare `spread` field, whose perspective has changed across seasons.

Line sources, in order: summary `pickcenter` (one book, usually DraftKings) and, where it is
empty (most 2023-25 games), the core-API odds list — the median across every non-live book.

Usage:
  python -m nba.espn --update            # fetch every final game since the last stored date
  python -m nba.espn --slate 2026-12-02  # print a day's scheduled games
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
from datetime import date, datetime, timedelta

import pandas as pd
import requests

from nba.config import RAW
from nba.teams import is_nba

SITE = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba"
CORE = "https://sports.core.api.espn.com/v2/sports/basketball/leagues/nba"
UA = {"User-Agent": "Mozilla/5.0 (nba-engine)"}

# summary box-score keys we keep, in ESPN's own order
PLAYER_KEYS = ["minutes", "points", "fieldGoalsMade-fieldGoalsAttempted",
               "threePointFieldGoalsMade-threePointFieldGoalsAttempted",
               "freeThrowsMade-freeThrowsAttempted", "rebounds", "assists", "turnovers",
               "steals", "blocks", "offensiveRebounds", "defensiveRebounds", "fouls", "plusMinus"]
PLAYER_COLS = ["min", "pts", "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "reb", "ast", "tov",
               "stl", "blk", "oreb", "dreb", "pf", "pm"]
TEAM_BOX = ["fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb", "tov", "ast"]


def season_of(d) -> int:
    """Season label = the year it ENDS (2025-26 -> 2026). Oct-Dec belong to next year's label."""
    d = pd.Timestamp(d)
    return d.year + 1 if d.month >= 8 else d.year


# ──── HTTP ───────────────────────────────────────────────────────────
# ESPN's edge has started answering 403 to some cloud IPs (Railway, 2026-12-02 13:56 ET). The same
# API is served on a second hostname; on a 403/429 try it before giving up.
MIRRORS = {"https://site.api.espn.com/": "https://site.web.api.espn.com/"}


def _get(url: str, params: dict | None = None, tries: int = 3) -> dict:
    urls = [url] + [url.replace(a, b, 1) for a, b in MIRRORS.items() if url.startswith(a)]
    last = None
    for u in urls:
        for t in range(tries):
            try:
                r = requests.get(u, params=params, headers=UA, timeout=20)
                if r.status_code in (403, 429):
                    last = requests.HTTPError(f"{r.status_code} for {u}")
                    break                                   # blocked: next host, don't hammer
                r.raise_for_status()
                return r.json()
            except Exception as e:
                last = e
                if t == tries - 1:
                    break
                time.sleep(1.0 + t)
    raise last


# ──── line parsing ───────────────────────────────────────────────────
def spread_from_details(details: str, home: str, away: str, raw_spread=None):
    """Home-perspective spread from ESPN's favorite string. 'BOS -6.5' -> -6.5 if BOS is home,
    +6.5 if BOS is away. 'EVEN'/'PK' -> 0. Falls back to None if the favorite is unknown."""
    if not details:
        return None
    s = details.strip().upper()
    if s in ("EVEN", "PK", "PICK"):
        return 0.0
    parts = s.split()
    if len(parts) < 2:
        return None
    team, num = parts[0], parts[-1]
    try:
        v = abs(float(num))
    except ValueError:
        return 0.0 if "EVEN" in s else None
    if team == home.upper():
        return -v
    if team == away.upper():
        return v
    return None


# ESPN lists projection services next to sportsbooks; they are models, not markets.
MODEL_PROVIDERS = {"accuscore", "betegy", "numberfire", "teamrankings", "espn bet - live odds"}


def lines_from_core(items: list, home: str, away: str) -> dict | None:
    """Median home spread / total across every non-live book in the core odds list."""
    sp, tot, books = [], [], []
    for it in items:
        prov = ((it.get("provider") or {}).get("name") or "")
        if "live" in prov.lower() or prov.lower() in MODEL_PROVIDERS:
            continue
        h = spread_from_details(it.get("details") or "", home, away)
        if h is not None:
            sp.append(h)
            books.append(prov)
        if it.get("overUnder") is not None:
            tot.append(float(it["overUnder"]))
    if not sp and not tot:
        return None
    return {"spread_home": statistics.median(sp) if sp else None,
            "total_line": statistics.median(tot) if tot else None,
            "line_source": "espn_core_median", "n_books": len(books)}


# ──── summary -> rows ────────────────────────────────────────────────
def _split(v: str):
    a, b = (v or "0-0").split("-")[:2]
    return int(a or 0), int(b or 0)


def _num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return 0.0


def officials_of(s: dict) -> str:
    """Referee crew from a summary payload, "A|B|C" (crew chief first); posted the morning of
    the game, empty before that."""
    return "|".join(o.get("displayName", "") for o in sorted((s.get("gameInfo") or {}).get("officials") or [],
                                                             key=lambda o: o.get("order", 9)))


def officials(game_id) -> str:
    return officials_of(_get(f"{SITE}/summary", {"event": game_id}))


def parse_summary(s: dict, game_id: str, game_date: str, season_type: int, periods: int):
    """(game_row, [player_rows], line_row|None) from one ESPN summary payload."""
    comp = s["header"]["competitions"][0]
    h = next(c for c in comp["competitors"] if c["homeAway"] == "home")
    a = next(c for c in comp["competitors"] if c["homeAway"] == "away")
    H, A = h["team"]["abbreviation"], a["team"]["abbreviation"]
    g = {"game_id": str(game_id), "date": pd.Timestamp(game_date).strftime("%Y-%m-%d"),
         "season": season_of(game_date), "season_type": int(season_type), "periods": int(periods or 4),
         "home": H, "away": A, "home_pts": int(h.get("score") or 0), "away_pts": int(a.get("score") or 0),
         "refs": officials_of(s)}
    for side, ab in (("home", H), ("away", A)):
        t = next((t for t in s["boxscore"]["teams"] if t["team"]["abbreviation"] == ab), None)
        m = {x["name"]: x["displayValue"] for x in (t or {}).get("statistics", [])}
        g[f"{side}_fgm"], g[f"{side}_fga"] = _split(m.get("fieldGoalsMade-fieldGoalsAttempted"))
        g[f"{side}_fg3m"], g[f"{side}_fg3a"] = _split(m.get("threePointFieldGoalsMade-threePointFieldGoalsAttempted"))
        g[f"{side}_ftm"], g[f"{side}_fta"] = _split(m.get("freeThrowsMade-freeThrowsAttempted"))
        g[f"{side}_oreb"] = int(_num(m.get("offensiveRebounds")))
        g[f"{side}_dreb"] = int(_num(m.get("defensiveRebounds")))
        g[f"{side}_tov"] = int(_num(m.get("totalTurnovers", m.get("turnovers"))))
        g[f"{side}_ast"] = int(_num(m.get("assists")))

    players = []
    for t in s["boxscore"].get("players", []):
        st = (t.get("statistics") or [None])[0]
        if not st:
            continue
        idx = {k: i for i, k in enumerate(st.get("keys", []))}
        for ath in st.get("athletes", []):
            vals = ath.get("stats") or []
            players.append(player_row(game_id, t["team"]["abbreviation"], ath, vals, idx))

    line = None
    pc = (s.get("pickcenter") or [None])[0]
    if pc and (pc.get("details") or pc.get("overUnder") is not None):
        sp = spread_from_details(pc.get("details") or "", H, A)
        line = {"game_id": str(game_id), "spread_home": sp,
                "total_line": float(pc["overUnder"]) if pc.get("overUnder") is not None else None,
                "line_source": "espn_pickcenter", "n_books": 1}
    return g, players, line


def player_row(game_id, team, ath, vals, idx) -> dict:
    a = ath["athlete"]
    r = {"game_id": str(game_id), "team": team, "player_id": str(a["id"]), "name": a.get("displayName", ""),
         "pos": (a.get("position") or {}).get("abbreviation", ""),
         "starter": int(bool(ath.get("starter"))), "dnp": int(bool(ath.get("didNotPlay")) or not vals)}

    def v(k):
        i = idx.get(k)
        return vals[i] if (i is not None and i < len(vals)) else None
    r["min"] = _num(v("minutes"))
    r["pts"] = _num(v("points"))
    r["fgm"], r["fga"] = _split(v("fieldGoalsMade-fieldGoalsAttempted"))
    r["fg3m"], r["fg3a"] = _split(v("threePointFieldGoalsMade-threePointFieldGoalsAttempted"))
    r["ftm"], r["fta"] = _split(v("freeThrowsMade-freeThrowsAttempted"))
    for k, c in (("rebounds", "reb"), ("assists", "ast"), ("turnovers", "tov"), ("steals", "stl"),
                 ("blocks", "blk"), ("offensiveRebounds", "oreb"), ("defensiveRebounds", "dreb"),
                 ("fouls", "pf"), ("plusMinus", "pm")):
        r[c] = _num((v(k) or "0").replace("+", ""))
    return r


# ──── scoreboard ─────────────────────────────────────────────────────
def scoreboard(day: date | str) -> list[dict]:
    """Every game on an (Eastern) date: id, status, tip time, teams, season type."""
    ds = pd.Timestamp(day).strftime("%Y%m%d")
    j = _get(f"{SITE}/scoreboard", {"dates": ds})
    out = []
    for e in j.get("events", []):
        c = e["competitions"][0]
        h = next(x for x in c["competitors"] if x["homeAway"] == "home")
        a = next(x for x in c["competitors"] if x["homeAway"] == "away")
        out.append({"game_id": e["id"], "date": pd.Timestamp(ds).strftime("%Y-%m-%d"),
                    "tip_utc": e.get("date"), "status": e["status"]["type"]["name"],
                    "period": e["status"].get("period", 4),
                    "season_type": (e.get("season") or {}).get("type"),
                    "home": h["team"]["abbreviation"], "away": a["team"]["abbreviation"],
                    "home_tid": str(h["team"].get("id", "")), "away_tid": str(a["team"].get("id", "")),
                    "home_logo": h["team"].get("logo"), "away_logo": a["team"].get("logo"),
                    "home_color": h["team"].get("color"), "away_color": a["team"].get("color"),
                    "home_rec": next((r.get("summary") for r in h.get("records", []) if r.get("type") in ("total", None)), None),
                    "away_rec": next((r.get("summary") for r in a.get("records", []) if r.get("type") in ("total", None)), None),
                    "home_name": h["team"].get("displayName"), "away_name": a["team"].get("displayName"),
                    "neutral": bool(c.get("neutralSite")),
                    "home_pts": h.get("score"), "away_pts": a.get("score")})
    return out


def fetch_game(meta: dict):
    s = _get(f"{SITE}/summary", {"event": meta["game_id"]})
    g, pl, line = parse_summary(s, meta["game_id"], meta["date"], meta["season_type"], meta["period"])
    g["neutral"] = int(bool(meta.get("neutral")))
    if line is None or line.get("spread_home") is None:
        try:
            core = _get(f"{CORE}/events/{meta['game_id']}/competitions/{meta['game_id']}/odds")
            cl = lines_from_core(core.get("items", []), g["home"], g["away"])
            if cl:
                line = {"game_id": g["game_id"], **cl}
        except Exception:
            pass
    return g, pl, line


# ──── incremental history update ─────────────────────────────────────
def load_tables():
    def rd(n):
        p = RAW / f"{n}.parquet"
        return pd.read_parquet(p) if p.exists() else pd.DataFrame()
    return rd("games"), rd("players"), rd("lines")


def save_tables(games, players, lines):
    games.sort_values(["date", "game_id"]).reset_index(drop=True).to_parquet(RAW / "games.parquet", index=False)
    players.reset_index(drop=True).to_parquet(RAW / "players.parquet", index=False)
    lines.reset_index(drop=True).to_parquet(RAW / "lines.parquet", index=False)


def update_history(until: date | None = None, start: date | None = None, log=print) -> int:
    """Fetch every FINAL regular-season/play-in/playoff game after the last stored date
    through `until` (default yesterday, Eastern). Returns the number of new games."""
    games, players, lines = load_tables()
    until = until or (pd.Timestamp.now(tz="America/New_York").date() - timedelta(days=1))
    if start is None:
        start = (pd.Timestamp(games["date"].max()).date() - timedelta(days=2)) if len(games) else date(2023, 10, 24)
    have = set(games["game_id"]) if len(games) else set()
    new_g, new_p, new_l = [], [], []
    d = start
    while d <= until:
        if d.month in (7, 8, 9):
            d += timedelta(days=1)
            continue
        try:
            evs = scoreboard(d)
        except Exception as e:
            log(f"scoreboard {d} failed: {e}")
            d += timedelta(days=1)
            continue
        for m in evs:
            if (m["status"] != "STATUS_FINAL" or m["season_type"] not in (2, 3, 5) or m["game_id"] in have
                    or not (is_nba(m["home"]) and is_nba(m["away"]))):
                continue
            try:
                g, pl, ln = fetch_game(m)
            except Exception as e:
                log(f"summary {m['game_id']} failed: {e}")
                continue
            new_g.append(g); new_p.extend(pl)
            if ln:
                new_l.append(ln)
            have.add(m["game_id"])
        d += timedelta(days=1)
    if new_g:
        games = pd.concat([games, pd.DataFrame(new_g)], ignore_index=True)
        players = pd.concat([players, pd.DataFrame(new_p)], ignore_index=True)
        if new_l:
            lines = pd.concat([lines, pd.DataFrame(new_l)], ignore_index=True).drop_duplicates("game_id", keep="last")
        save_tables(games, players, lines)
    log(f"history update: +{len(new_g)} games (through {until})")
    return len(new_g)


# ──── injuries ───────────────────────────────────────────────────────
def injuries() -> pd.DataFrame:
    """League injury report: team, player_id, name, status (Out / Day-To-Day / ...), detail.
    ESPN groups entries by team display name and only exposes the athlete id inside the
    player-card links (".../id/4278039/..."), so both are recovered from there."""
    import re
    from nba.teams import NAME_TO_ABBR
    j = _get(f"{SITE}/injuries")
    rows = []
    for t in j.get("injuries", []):
        team = NAME_TO_ABBR.get(t.get("displayName"))
        for inj in t.get("injuries", []):
            ath = inj.get("athlete") or {}
            pid = ""
            for ln in ath.get("links", []):
                m = re.search(r"/id/(\d+)", ln.get("href", ""))
                if m:
                    pid = m.group(1)
                    break
            rows.append({"team": team, "player_id": pid, "name": ath.get("displayName", ""),
                         "status": inj.get("status", ""), "date": inj.get("date"),
                         "detail": (inj.get("shortComment") or "")[:240]})
    return pd.DataFrame(rows, columns=["team", "player_id", "name", "status", "date", "detail"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--update", action="store_true")
    ap.add_argument("--slate")
    a = ap.parse_args()
    if a.update:
        update_history()
    if a.slate:
        for g in scoreboard(a.slate):
            print(g["away"], "@", g["home"], g["status"], g["tip_utc"])
