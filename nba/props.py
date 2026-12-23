"""
nba/props.py  —  player props: projected box score vs the books
===============================================================
Lines   The Odds API event endpoint, one request per game:
        /v4/sports/basketball_nba/events/{id}/odds?markets=player_points,player_rebounds,
        player_assists,player_threes&regions=us  ->  4 credits per game per pull. The events list
        itself is free. Pulls are throttled by PROPS_REFRESH_MIN (default 240) in pipeline.
Model   the board's projected box score (nba/boxscore.py, one game one number) gives the mean;
        the spread is the out-of-sample error fit from nba/props_backtest.py (sd = a * mean^k per
        stat, data/processed/props_model.json). Points: normal. Rebounds / assists / threes:
        negative binomial with that variance (they are small counts).
Book    per player-market: the consensus line (median across books), the vig-free over
        probability from books on that line, and the best over / under price anywhere.
Edge    model P(side) - book's vig-free P(side): how far the model disagrees with the book.
Best    chosen on expected value, not on edge: P(win) is a blend of the book and the model (the
        weights that fit real closing lines, ~0.87 book + 0.20 model), moved to the best line on
        offer, against the best price on offer. See MIN_EV. Every lined market is written to the
        props ledger before tip and graded on the box score.
"""
from __future__ import annotations

import json
import re
import statistics
import time
import unicodedata

import numpy as np
import pandas as pd
import requests
from scipy.stats import nbinom, norm

from nba.config import ODDS_API_KEY, PROC
from nba.teams import NAME_TO_ABBR

BASE = "https://api.the-odds-api.com/v4/sports/basketball_nba"
MARKETS = {"player_points": "pts", "player_rebounds": "reb", "player_assists": "ast", "player_threes": "fg3m"}
# Best props = expected value at the best number on offer (2026-12-23). The edge rule before it bet the
# biggest disagreements with the book, went 204-172 for -14.8 units (376 picks, -3.9%), and ignored the
# price it was laying. The blend is fit on the 17,575 real closing lines of 2023-10..2026-11 and was then
# run on the live ledger it had never seen (12-01..12-22, 6,141 props, best price inside BEST_PRICE):
#   EV >= .02 +4.7% (n=1,471)   >= .04 +7.6% (n=725, SE 3.6)   >= .05 +8.3% (n=500)
#   EV >= .04, top 5 a game (what is flagged): 465 picks, 248-217, +2.2% (SE 4.5)
# Better than the old rule's -3.9% on the same nights, not yet proof of profit. At the MEDIAN closing
# price the same rule does NOT win on the old lines (top 5 at >= .04: -4.4%, SE 5.5), so what it earns
# is the better number: a pick is only worth taking at the price shown.
MIN_EV = 0.04
BLEND = (-0.058, 0.872, 0.200)   # intercept, logit(book), logit(model): used until the volume has a report
RULE_SINCE = "2026-12-23"        # first slate picked by this rule (its own record line)
MAX_LINE_AGE_MIN = 60    # a best prop needs a price pulled within the hour (was up to 4 h old)
MIN_EDGE = 0.10          # calibrated probability points over the vig-free book price (was raw, see below)
MIN_PPLAY = 0.95         # best props only for players sure to play
MIN_BOOKS = 3            # and only on a line at least three books agree on
# Edge floors per stat x side, set from the v2 real-line test (2026-12-03, 297 games, 17,575 closing
# lines, graded at the median closing price). Unders only: every over band lost or was flat. Points
# needs 0.15 because at 0.10 the older half lost (-2.5%). ROI at these floors (older / newer half):
#   reb UNDER >= .10  +6.4% n=857 (+1.7 / +12.1)   ast UNDER >= .10  +8.4% n=686 (+10.8 / +6.1)
#   fg3m UNDER >= .10 +7.7% n=675 (+4.7 / +11.5)   pts UNDER >= .15  +6.1% n=286 (+10.4 / +2.6)
BEST_FLOORS = {"reb|UNDER": 0.10, "ast|UNDER": 0.10, "fg3m|UNDER": 0.10, "pts|UNDER": 0.15}
MAX_PER_GAME = 5         # Uvi 2026-12-03: 3-5 a game at most; the biggest edges in each game
BEST_PRICE = (-150, 150)  # Uvi 2026-12-03: only lines priced -150..+150 (median price of the side)
MAX_MIN = 40.0           # same cap as the projected box
# History: through 2026-12-01 the edge used the RAW model probability, which flagged ~25% of all
# lined markets as best and went 21-33 on its first graded night (see PROPS.md).
CACHE = PROC / "props_cache.json"
MODEL = PROC / "props_model.json"
LEDGER = PROC / "props_ledger.parquet"
GATE = PROC / "props_lines_backtest.json"
_FALLBACK_SD = {"pts": (3.14, 0.27), "reb": (1.76, 0.25), "ast": (1.30, 0.35), "fg3m": (1.14, 0.40)}


# ──── fetch ──────────────────────────────────────────────────────────
def fetch(api_key: str | None = None, log=print, only: set | None = None) -> dict:
    """Pull prop lines. `only` = {"HOME|AWAY", ...}: just those games, merged into the cache (the
    pre-tip pull, 4 credits a game)."""
    key = api_key or ODDS_API_KEY
    if not key:
        return {"error": "ODDS_API_KEY not set", "events": {}}
    evs = requests.get(f"{BASE}/events", params={"apiKey": key}, timeout=25).json()
    now = pd.Timestamp.now(tz="UTC")
    out = {"fetched_at": time.time(), "events": {}, "remaining": None}
    if only is not None:
        old = cached()
        out.update(fetched_at=old.get("fetched_at") or 0, events=dict(old.get("events") or {}),
                   remaining=old.get("remaining"))
    for ev in evs:
        t = pd.Timestamp(ev["commence_time"])
        if not (now - pd.Timedelta(minutes=5) <= t <= now + pd.Timedelta(hours=30)):
            continue                                  # today's and tomorrow's games, not started
        H, A = NAME_TO_ABBR.get(ev["home_team"]), NAME_TO_ABBR.get(ev["away_team"])
        if not H or not A or (only is not None and f"{H}|{A}" not in only):
            continue
        try:
            r = requests.get(f"{BASE}/events/{ev['id']}/odds", timeout=25, params={
                "apiKey": key, "regions": "us", "markets": ",".join(MARKETS), "oddsFormat": "american"})
            r.raise_for_status()
            out["remaining"] = r.headers.get("x-requests-remaining")
            out["events"][f"{H}|{A}"] = {"commence_time": ev["commence_time"], "fetched_at": time.time(),
                                            "markets": parse(r.json())}
        except Exception as e:
            log(f"props {A}@{H} failed: {e}")
    CACHE.write_text(json.dumps(out))
    return out


def cached() -> dict:
    try:
        return json.loads(CACHE.read_text())
    except Exception:
        return {"events": {}}


def _ip(price) -> float:
    """American odds -> implied probability (with vig)."""
    price = float(price)
    return 100 / (price + 100) if price > 0 else -price / (-price + 100)


def _american(p: float) -> float:
    """Implied probability -> American odds. Medians are taken on probabilities: the median of
    -105 and +105 as prices is 0, which is not a price."""
    p = float(p)
    return round(-100 * p / (1 - p)) if p >= 0.5 else round(100 * (1 - p) / p)


def parse(ev: dict) -> list:
    """-> [{player, stat, line, p_over_book, best_over, best_under, n_books}] (consensus line)."""
    rows = {}
    for bk in ev.get("bookmakers", []):
        for m in bk.get("markets", []):
            stat = MARKETS.get(m["key"])
            if not stat:
                continue
            by = {}
            for o in m.get("outcomes", []):
                by.setdefault((o.get("description"), o.get("point")), {})[o["name"]] = o["price"]
            for (player, pt), sides in by.items():
                if player is None or pt is None or "Over" not in sides or "Under" not in sides:
                    continue
                rows.setdefault((player, stat), []).append(
                    {"book": bk["title"], "line": float(pt), "over": sides["Over"], "under": sides["Under"]})
    out = []
    for (player, stat), qs in rows.items():
        line = statistics.median([q["line"] for q in qs])
        on = [q for q in qs if q["line"] == line] or qs
        po = [(_ip(q["over"]) / (_ip(q["over"]) + _ip(q["under"]))) for q in on]       # vig-free
        # best number among offers priced inside BEST_PRICE (a half point at -250 is not a better bet
        # and isn't what Uvi takes), any offer only if none is
        oo = [q for q in qs if in_price(q["over"])] or qs
        ou = [q for q in qs if in_price(q["under"])] or qs
        bo = max(oo, key=lambda q: (-q["line"], q["over"]))                             # lowest line, best price
        bu = max(ou, key=lambda q: (q["line"], q["under"]))
        out.append({"player": player, "stat": stat, "line": line, "p_over_book": float(np.median(po)),
                    "med_over": _american(np.median([_ip(q["over"]) for q in on])),
                    "med_under": _american(np.median([_ip(q["under"]) for q in on])),
                    "n_books": len({q["book"] for q in qs}),
                    "best_over": {"line": bo["line"], "price": bo["over"], "book": bo["book"]},
                    "best_under": {"line": bu["line"], "price": bu["under"], "book": bu["book"]}})
    return out


# ──── model probability ──────────────────────────────────────────────
def _sd_params() -> dict:
    try:
        st = json.loads(MODEL.read_text())["stats"]
        return {s: (st[s]["sd_a"], st[s]["sd_k"]) for s in MARKETS.values()}
    except Exception:
        return _FALLBACK_SD


def raw_p_over(mean, line, stat: str, ak: tuple):
    """Uncalibrated P(X > line): normal for points, negative binomial for counts (vectorised)."""
    a, k = ak
    m = np.maximum(np.asarray(mean, dtype=float), 0.05)
    line = np.asarray(line, dtype=float)
    sd = a * m ** k
    if stat == "pts":
        return 1 - norm.cdf((line - m) / sd)
    var = np.maximum(sd * sd, m * 1.01)                # negative binomial: var > mean
    n = m * m / (var - m)
    p = n / (n + m)
    return nbinom.sf(np.floor(line), n, p)             # P(X > line) for a .5 line; P(X >= line+1) for whole


def _cal() -> dict:
    """Calibration from the volume's props_model.json (rewritten by every full refresh), else the
    build-time copy (a volume seeded before calibration existed has none until the next refresh)."""
    from nba.config import ROOT
    for f in (MODEL, ROOT / "data_seed" / "processed" / "props_model.json"):
        try:
            return {s: v["coef"] for s, v in json.loads(f.read_text())["cal"].items()}
        except Exception:
            continue
    return {}


def p_over(mean: float, line: float, stat: str, sdp: dict, cal: dict | None = None) -> float:
    """Calibrated P(over): the raw distribution's probability passed through the per-stat logistic
    fit in props_backtest.calibrate (the raw one is overconfident and ignores the points skew)."""
    po = float(raw_p_over(mean, line, stat, sdp.get(stat, _FALLBACK_SD[stat])))
    c = (cal or {}).get(stat)
    if not c:
        return po
    po = min(max(po, 1e-4), 1 - 1e-4)
    z = c[0] + c[1] * np.log(po / (1 - po)) + c[2] * np.log(max(mean, 0.1))
    return float(1 / (1 + np.exp(-z)))


def blend_coef() -> tuple:
    """(intercept, book, model) logit weights, refit on the real closing lines by the daily refresh."""
    try:
        b = json.loads(GATE.read_text())["blend"]
        return float(b["intercept"]), float(b["book"]), float(b["model"])
    except Exception:
        return BLEND


def move_line(p: float, line: float, new_line: float, stat: str, ak: tuple) -> float:
    """P(over new_line) given P(over line) = p: find the mean that gives p, then read the new line."""
    if new_line == line:
        return p
    lo, hi = 0.05, 80.0
    for _ in range(40):
        mid = (lo + hi) / 2
        if raw_p_over(mid, line, stat, ak) < p:
            lo = mid
        else:
            hi = mid
    return float(raw_p_over((lo + hi) / 2, new_line, stat, ak))


def bet_value(p_model: float, p_book: float, line: float, side: str, best: dict, stat: str,
              ak: tuple, coef: tuple = BLEND) -> tuple[float, float]:
    """(P(win), expected value per unit) of `side` at the best offer {line, price}. P is the
    book + model blend at the consensus line, moved to the offer's line. Offers sit on half points
    nearly always; a whole-number push is counted as a loss, which only understates the value."""
    lg = lambda q: float(np.log(min(max(q, 0.02), 0.98) / (1 - min(max(q, 0.02), 0.98))))
    p = 1 / (1 + np.exp(-(coef[0] + coef[1] * lg(p_book) + coef[2] * lg(p_model))))
    p = move_line(p, line, float(best["line"]), stat, ak)
    if side == "UNDER":
        p = 1 - p
        if float(best["line"]).is_integer():          # P(under) must not include landing on the number
            p = 1 - move_line(1 - p, float(best["line"]), float(best["line"]) - 1, stat, ak)
    return float(p), float(p / _ip(best["price"]) - 1)


def _norm_name(s: str) -> str:
    s = unicodedata.normalize("NFKD", s or "").encode("ascii", "ignore").decode().lower()
    s = re.sub(r"[^a-z ]", "", s)
    return " ".join(w for w in s.split() if w not in ("jr", "sr", "ii", "iii", "iv"))


def _gate() -> dict | None:
    """Which (stat, side) edge bands beat break-even on real historical prop lines
    (nba/props_lines.py writes props_lines_backtest.json). None until that backtest exists."""
    try:
        return json.loads(GATE.read_text()).get("gate")
    except Exception:
        return None


def in_price(price) -> bool:
    """American price inside BEST_PRICE (-150..+150). -100 and +100 are the same even money."""
    try:
        price = float(price)
    except (TypeError, ValueError):
        return False
    return BEST_PRICE[0] <= price <= BEST_PRICE[1]


def qualifies(ev: float, price, p_play: float, n_books: int, line_age_min: float, model: str = "v2") -> bool:
    """A best prop: expected value >= MIN_EV at an offer priced inside BEST_PRICE and pulled within
    MAX_LINE_AGE_MIN, the player sure to play (P >= MIN_PPLAY: an uncertain player's teammates'
    minutes are uncertain too), and a real consensus (>= MIN_BOOKS) behind the book's probability."""
    return bool(model == "v2" and ev >= MIN_EV and in_price(price) and (p_play or 0) >= MIN_PPLAY
                and (n_books or 0) >= MIN_BOOKS and line_age_min <= MAX_LINE_AGE_MIN)


def price_board(board: dict, props: dict, v2_preds: dict | None = None) -> list:
    """Every lined player market on the board's games, priced against the projected box.
    Means are CONDITIONAL on playing (the books void a DNP): the projected box carries a
    Questionable player at P(plays) x minutes, which priced a .6 player at 60% of his line and
    made his UNDER look like a lock."""
    sdp, cal, coef = _sd_params(), _cal(), blend_coef()
    v2, cal2 = {}, None
    try:                                   # v2: learned, lineup-aware projection (nba/props_model.py)
        from nba import props_model
        cal2 = props_model.load_cal()
        v2 = (v2_preds if v2_preds is not None else props_model.predict_board([board])) if cal2 else {}
    except Exception as e:
        print(f"props v2 failed, using the box projection: {e}", flush=True)
    out = []
    for g in board.get("games", []):
        ev = (props.get("events") or {}).get(f"{g['home']}|{g['away']}")
        box = g.get("box") or {}
        if not ev or "home" not in box:
            continue
        age = (time.time() - (ev.get("fetched_at") or props.get("fetched_at") or 0)) / 60
        proj = {}
        for side in ("home", "away"):
            for p in box[side].get("players", []):
                proj[_norm_name(p["name"])] = (p, g[side])
        for mk in ev["markets"]:
            hit = proj.get(_norm_name(mk["player"]))
            if not hit:
                continue
            p, team = hit
            pp = float(p.get("p_play", 1.0) or 0.0)
            mins = float(p.get("min", 0) or 0)
            f = 1.0
            if 0 < pp < 1 and mins > 0:
                f = min(1 / pp, MAX_MIN / mins)        # minutes if he plays, capped like the box
            mean = float(p.get(mk["stat"], 0.0)) * f
            pv = v2.get((str(g["game_id"]), str(p.get("player_id"))))
            if pv and cal2:
                from nba import props_model
                mean = pv[f"mu_{mk['stat']}"]
                po = float(props_model.p_over(mean, pv[f"med_{mk['stat']}"], mk["line"], mk["stat"], cal2)[0])
            else:
                po = p_over(mean, mk["line"], mk["stat"], sdp, cal)
            e_over, e_under = po - mk["p_over_book"], (1 - po) - (1 - mk["p_over_book"])
            side = "OVER" if e_over >= e_under else "UNDER"
            edge = max(e_over, e_under)
            best, ver = mk["best_over"] if side == "OVER" else mk["best_under"], "v2" if (pv and cal2) else "v1"
            ak = (cal2[mk["stat"]]["sd_a"], cal2[mk["stat"]]["sd_k"]) if cal2 else sdp[mk["stat"]]
            p_bet, value = bet_value(po, mk["p_over_book"], mk["line"], side, best, mk["stat"], ak, coef)
            lu = (g.get("lineups") or {}).get("home" if team == g["home"] else "away") or {}
            out.append({"game_id": g["game_id"], "date": board["date"], "tip_utc": g.get("tip_utc"),
                        "status": g.get("status"), "player_id": p.get("player_id"), "player": p["name"],
                        "team": team, "opp": g["away"] if team == g["home"] else g["home"],
                        "stat": mk["stat"], "line": mk["line"], "proj": round(mean, 2),
                        "proj_min": round(mins * f, 1), "p_play": pp,
                        "p_over": round(po, 4), "p_over_book": round(mk["p_over_book"], 4),
                        "side": side, "edge": round(edge, 4),
                        "p_bet": round(p_bet, 4), "ev": round(value, 4), "line_age_min": round(age),
                        # the blend was fit on lines 10 min before tip with the real lineups: best
                        # props wait for the team's active list
                        # A whole-number consensus is books split across it or a push line: its book
                        # probability is not P(over), so its value is not real (Ejiofor 4.0, 12-23).
                        "is_best": bool(lu.get("posted")) and not float(mk["line"]).is_integer()
                                   and qualifies(value, best["price"], pp, mk["n_books"], age, ver),
                        "best": best, "n_books": mk["n_books"], "model": ver})
    out.sort(key=lambda r: -r["ev"])
    n = {}
    for r in out:                       # cap: the MAX_PER_GAME best qualifying values of each game
        if r["is_best"]:
            n[r["game_id"]] = n.get(r["game_id"], 0) + 1
            r["is_best"] = n[r["game_id"]] <= MAX_PER_GAME
    return out


def save(day: str, rows: list, fetched_at=None):
    d = PROC / "props"
    d.mkdir(exist_ok=True)
    (d / f"{day}.json").write_text(json.dumps({"date": day, "fetched_at": fetched_at, "min_edge": MIN_EDGE,
                                               "rule": {"min_ev": MIN_EV, "min_p_play": MIN_PPLAY,
                                                        "min_books": MIN_BOOKS, "blend": blend_coef(),
                                                        "since": RULE_SINCE, "max_per_game": MAX_PER_GAME,
                                                        "max_line_age_min": MAX_LINE_AGE_MIN,
                                                        "price": list(BEST_PRICE)},
                                               "props": rows}, default=str))


def load(day: str) -> dict | None:
    p = PROC / "props" / f"{day}.json"
    return json.loads(p.read_text()) if p.exists() else None


# ──── ledger: every lined market frozen at tip, graded on the box score ──────
def record(rows: list) -> int:
    led = pd.read_parquet(LEDGER) if LEDGER.exists() else pd.DataFrame()
    frozen = set(led.loc[led["frozen"].astype(bool), "key"]) if len(led) else set()
    new = []
    for r in rows:
        key = f"{r['game_id']}|{r['player_id']}|{r['stat']}"
        if key in frozen:
            continue
        b = r.get("best") or {}
        new.append({"key": key, **{k: r[k] for k in ("game_id", "date", "player_id", "player", "team", "opp", "stat",
                                                    "line", "proj", "p_over", "p_over_book", "side", "edge")},
                    "p_bet": r.get("p_bet"), "ev": r.get("ev"), "line_age_min": r.get("line_age_min"),
                    "best_line": b.get("line"), "best_price": b.get("price"), "best_book": b.get("book"),
                    "is_best": bool(r.get("is_best", r["edge"] >= MIN_EDGE)),
                    "frozen": r.get("status") not in (None, "STATUS_SCHEDULED", "STATUS_POSTPONED")})
    if not new:
        return 0
    n = pd.DataFrame(new)
    led = pd.concat([led[~led["key"].isin(n["key"])], n], ignore_index=True) if len(led) else n
    led.to_parquet(LEDGER, index=False)
    return len(new)


def freeze_started(statuses: dict):
    if not LEDGER.exists():
        return
    led = pd.read_parquet(LEDGER)
    started = {str(k) for k, s in statuses.items() if s not in ("STATUS_SCHEDULED", "STATUS_POSTPONED")}
    led.loc[led["game_id"].astype(str).isin(started), "frozen"] = True
    led.to_parquet(LEDGER, index=False)


def _graded() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Frozen ledger rows of finished games: (graded rows, voided rows = player did not play)."""
    from nba.config import RAW
    if not LEDGER.exists():
        return pd.DataFrame(), pd.DataFrame()
    led = pd.read_parquet(LEDGER)
    led = led[led["frozen"].astype(bool)].copy()
    pl = pd.read_parquet(RAW / "players.parquet",
                         columns=["game_id", "player_id", "min", "pts", "reb", "ast", "fg3m", "dnp"])
    pl["player_id"] = pl["player_id"].astype(str)
    pl["game_id"] = pl["game_id"].astype(str)
    led["player_id"] = led["player_id"].astype(str)
    led["game_id"] = led["game_id"].astype(str)
    led = led[led["game_id"].isin(set(pl["game_id"]))]       # only finals
    x = led.merge(pl, on=["game_id", "player_id"], how="left")
    played = (x["dnp"].fillna(1) == 0) & (x["min"].fillna(0) > 0)
    void = x[~played].copy()                                  # did not play = void, like the books
    x = x[played].copy()
    if not len(x):
        return x, void
    x["actual"] = [r[r["stat"]] for r in x.to_dict("records")]
    diff = np.where(x["side"] == "OVER", x["actual"] - x["line"], x["line"] - x["actual"])
    x["win"] = pd.Series(np.where(diff > 0, True, np.where(diff < 0, False, None)), index=x.index, dtype=object)
    bl = pd.to_numeric(x["best_line"], errors="coerce").fillna(x["line"])
    bd = np.where(x["side"] == "OVER", x["actual"] - bl, bl - x["actual"])
    pr = pd.to_numeric(x["best_price"], errors="coerce").fillna(-110)
    win_u = np.where(pr > 0, pr / 100, 100 / pr.abs())
    # `win` is the lean against the consensus line (model calibration); `bet_win` is the bet the units
    # describe, at the best line on offer. The record counts bets.
    x["bet_win"] = pd.Series(np.where(bd > 0, True, np.where(bd < 0, False, None)), index=x.index, dtype=object)
    x["units"] = np.where(bd > 0, win_u, np.where(bd < 0, -1.0, 0.0))
    x["is_best"] = x["is_best"].fillna(False).astype(bool)
    return x, void


def _rec(d: pd.DataFrame) -> dict:
    if not len(d):
        return {"n": 0, "w": 0, "l": 0, "p": 0, "pct": None, "units": 0.0}
    w = d["bet_win"].dropna().astype(bool)
    return {"n": int(len(w)), "w": int(w.sum()), "l": int((~w).sum()), "p": int(d["bet_win"].isna().sum()),
            "pct": round(float(w.mean()), 4) if len(w) else None,
            "units": round(float(d["units"].sum()), 2)}


ROW_COLS = ["date", "game_id", "player", "team", "opp", "stat", "side", "line", "proj", "p_over", "p_over_book",
            "edge", "best_line", "best_price", "best_book", "is_best", "actual", "win", "bet_win", "units", "p_bet", "ev"]


def _rows(d: pd.DataFrame) -> list:
    d = d.reindex(columns=ROW_COLS)                  # ledgers from before 2026-12-23 have no p_bet / ev
    return d[ROW_COLS].astype(object).where(lambda v: v.notna(), None).to_dict("records")


def grade() -> dict:
    x, void = _graded()
    if not len(x):
        return {"n": 0, "days": []}
    best = x[x["is_best"]]
    days = []
    for day, d in sorted(x.groupby("date"), key=lambda t: str(t[0]), reverse=True):
        v = void[void["date"] == day] if len(void) else void
        days.append({"date": str(day), "all": _rec(d), "best": _rec(d[d["is_best"]]),
                     "over": _rec(d[d["side"] == "OVER"]), "under": _rec(d[d["side"] == "UNDER"]),
                     "by_stat": {s: _rec(g) for s, g in d.groupby("stat")}, "void": int(len(v)),
                     "games": int(d["game_id"].nunique())})
    return {"n": int(len(x)), "best": _rec(best), "best_rule": {"since": RULE_SINCE, **_rec(best[best["date"].astype(str) >= RULE_SINCE])},
            "all": _rec(x), "void": int(len(void)),
            "over": _rec(x[x["side"] == "OVER"]), "under": _rec(x[x["side"] == "UNDER"]),
            "by_stat": {s: {"best": _rec(d[d["is_best"]]), "all": _rec(d)} for s, d in x.groupby("stat")},
            "by_edge": [{"min": lo, "max": hi, **_rec(x[(x["edge"] >= lo) & (x["edge"] < hi)])}
                        for lo, hi in ((0, 0.05), (0.05, 0.10), (0.10, 0.15), (0.15, 9))],
            "days": days,
            "rows": _rows(best.sort_values("date", ascending=False).head(300))}


def grade_day(day: str) -> dict:
    """Every graded prop of one date (and the voids), biggest edge first."""
    x, void = _graded()
    d = x[x["date"].astype(str) == day] if len(x) else x
    v = void[void["date"].astype(str) == day] if len(void) else void
    rows = _rows(d.sort_values(["is_best", "edge"], ascending=False)) if len(d) else []
    voids = (v[["player", "team", "opp", "stat", "side", "line"]].astype(object)
             .where(lambda t: t.notna(), None).to_dict("records")) if len(v) else []
    return {"date": day, "rows": rows, "void": voids}