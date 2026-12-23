"""
scripts/daily_review.py  —  the daily "what went wrong" check on the live record
=================================================================================
Reads the live app's API (nothing local is needed), and reports:

  1. the record: yesterday and since launch, by market (ATS, O/U, Top Picks, best props,
     props by stat x side);
  2. projection errors on every graded game: margin and total vs the closing line, and the
     projected box (minutes, pts, reb, ast, threes) vs the real box, by role;
  3. prop projections vs actuals and P(over) calibration, by stat;
  4. FINDINGS: each bias/miscalibration with n, mean error, t-stat and both halves of the
     sample. A finding is ACTIONABLE only when it clears the evidence gate:
        n >= MIN_N[kind], |t| >= T_MIN, same sign in both date halves, size >= MIN_SIZE[kind].
     Everything else is WATCH. One night never clears the gate.

Each component is measured only on games since its last model change (`CHANGES` below), so a
bias that a fix already addressed isn't "found" again from the pre-fix games. When a daily run
ships a fix, it adds the component's date here in the same PR.

    python scripts/daily_review.py                 # markdown to stdout, JSON to /tmp/daily_review.json
    python scripts/daily_review.py --date 2026-12-07 --json out.json
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
import urllib.request
from collections import defaultdict
from datetime import date, datetime, timedelta, timezone

BASE = "https://nba-engine.up.railway.app"

# component -> first slate date (ET) priced by the current version of that component.
# Update in the same PR that changes the component.
CHANGES = {
    "game_margin": "2026-12-01",      # spread engine (ridge + rapm + miss), live since launch
    "game_total": "2026-12-11",       # market-anchored totals + recency blend (PR 14)
    "box_minutes": "2026-12-22",      # dressed DNPs present for med_min (PR 19 average minutes 12-18, PR 15 P(gets in))
    "box_stats": "2026-12-23",        # box pts/reb/ast/threes = props model means (PR 21)
    "props_model": "2026-12-08",      # PR 9 presence-leak fix (props_v3_*)
    "props_best": "2026-12-23",       # best = expected value at the best price (was edge floors)
}

T_MIN = 3.0
MIN_N = {"game": 80, "player": 300, "prop": 250, "calib": 300, "pplay": 150}
MIN_SIZE = {"game_margin": 1.0, "game_total": 1.5, "min": 1.0, "pts": 0.75, "reb": 0.4,
            "ast": 0.3, "fg3m": 0.2, "prop_pts": 0.75, "prop_reb": 0.4, "prop_ast": 0.3,
            "prop_fg3m": 0.2, "calib": 0.05, "pplay": 0.08}
STATS = ("min", "pts", "reb", "ast", "fg3m")


def get(path, tries=4):
    for i in range(tries):
        try:
            with urllib.request.urlopen(BASE + path, timeout=90) as r:
                return json.loads(r.read())
        except Exception as e:                       # Railway 502s while a refresh runs
            if i == tries - 1:
                raise
            time.sleep(5 * (i + 1))


def mean(v):
    return sum(v) / len(v) if v else float("nan")


def stats(v):
    n = len(v)
    if n < 2:
        return {"n": n, "mean": mean(v) if v else None, "se": None, "t": None}
    m = mean(v)
    sd = math.sqrt(sum((x - m) ** 2 for x in v) / (n - 1))
    se = sd / math.sqrt(n)
    return {"n": n, "mean": round(m, 3), "se": round(se, 3), "t": round(m / se, 2) if se else None}


def halves(rows, key):
    """Split rows (with a 'date') into first/second half by date; return each half's mean of key."""
    rows = sorted(rows, key=lambda r: r["date"])
    k = len(rows) // 2
    a, b = [r[key] for r in rows[:k]], [r[key] for r in rows[k:]]
    return (round(mean(a), 3) if a else None, round(mean(b), 3) if b else None)


def finding(name, kind, size_key, rows, key, note=""):
    s = stats([r[key] for r in rows])
    h1, h2 = halves(rows, key) if rows else (None, None)
    ok = (s["n"] >= MIN_N[kind] and s["t"] is not None and abs(s["t"]) >= T_MIN
          and h1 is not None and h2 is not None and (h1 > 0) == (h2 > 0) == (s["mean"] > 0)
          and abs(s["mean"]) >= MIN_SIZE[size_key])
    weak = s["t"] is not None and abs(s["t"]) >= 2
    return {"name": name, "status": "ACTIONABLE" if ok else ("WATCH" if weak else "ok"),
            "n": s["n"], "mean_err": s["mean"], "se": s["se"], "t": s["t"], "half1": h1, "half2": h2,
            "gate": f"n>={MIN_N[kind]}, |t|>={T_MIN}, both halves same sign, |mean|>={MIN_SIZE[size_key]}",
            "note": note}


def rec_line(d):
    if not d or not d.get("n", (d.get("w", 0) + d.get("l", 0))):
        return "none"
    w, l = d.get("w", 0), d.get("l", 0)
    u = d.get("units")
    pct = f" ({100 * w / (w + l):.1f}%)" if w + l else ""
    return f"{w}-{l}{pct}" + (f", {u:+.1f}u" if u is not None else "")


def tally(rows, wkey):
    w = sum(1 for r in rows if r.get(wkey) is True)
    l = sum(1 for r in rows if r.get(wkey) is False)
    return {"w": w, "l": l, "n": w + l, "units": round(w * 100 / 110 - l, 2)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", help="the slate to call 'yesterday' (default: yesterday ET)")
    ap.add_argument("--json", default="/tmp/daily_review.json")
    ap.add_argument("--ignore-changes", action="store_true",
                    help="measure every component on all live games (diagnostic; the gate still applies)")
    a = ap.parse_args()
    if a.ignore_changes:
        for k in CHANGES:
            CHANGES[k] = "2000-01-01"
    et_now = datetime.now(timezone.utc) - timedelta(hours=5)
    yday = a.date or (et_now.date() - timedelta(days=1)).isoformat()

    rec = get("/api/record")
    prec = get("/api/props/record")
    out = {"yesterday": yday, "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "changes": CHANGES}

    # ---------------- 1. record ----------------
    grows = rec.get("rows", [])
    yrows = [r for r in grows if r["date"] == yday]
    pday = next((d for d in prec.get("days", []) if d["date"] == yday), None)
    out["record"] = {
        "yesterday": {"games": len(yrows), "ats": tally(yrows, "ats_win"), "ou": tally(yrows, "ou_win"),
                      "props_best": (pday or {}).get("best"), "props_all": (pday or {}).get("all"),
                      "props_by_stat": (pday or {}).get("by_stat")},
        "rolling": {k: rec.get(k) for k in ("n", "ats_all", "ou_all", "ou_plays", "top_ats", "top_ou", "best_ats",
                                            "best_ou", "clv_ats", "clv_ou", "margin_mae", "market_mae")},
        "props_rolling": {k: prec.get(k) for k in ("all", "best", "over", "under", "by_stat", "by_edge")},
    }

    # ---------------- 2a. game margin / total ----------------
    g = []
    for r in grows:
        if r.get("home_pts") is None or r.get("pred_margin") is None:
            continue
        m = r["home_pts"] - r["away_pts"]
        t = r["home_pts"] + r["away_pts"]
        x = {"date": r["date"], "game_id": r.get("game_id")}
        x["m_err"] = r["pred_margin"] - m
        x["m_err_mkt"] = (-r["spread_home"] - m) if r.get("spread_home") is not None else None
        x["t_err"] = (r["pred_total"] - t) if r.get("pred_total") is not None else None
        x["t_err_mkt"] = (r["total_line"] - t) if r.get("total_line") is not None else None
        g.append(x)
    gm = [x for x in g if x["date"] >= CHANGES["game_margin"] and x["m_err_mkt"] is not None]
    gt = [x for x in g if x["date"] >= CHANGES["game_total"] and x["t_err"] is not None and x["t_err_mkt"] is not None]
    out["games"] = {
        "margin": {"n": len(gm), "mae": round(mean([abs(x["m_err"]) for x in gm]), 2) if gm else None,
                   "mae_market": round(mean([abs(x["m_err_mkt"]) for x in gm]), 2) if gm else None},
        "total": {"n": len(gt), "mae": round(mean([abs(x["t_err"]) for x in gt]), 2) if gt else None,
                  "mae_market": round(mean([abs(x["t_err_mkt"]) for x in gt]), 2) if gt else None},
    }
    F = []
    F.append(finding("Margin bias (pred - actual, + = too high on home)", "game", "game_margin", gm, "m_err"))
    F.append(finding("Total bias (pred - actual)", "game", "game_total", gt, "t_err"))
    for x in gt:
        x["t_vs_mkt_err"] = x["t_err"] - x["t_err_mkt"]     # did moving off the line help or hurt
    F.append(finding("Total: our move off the line, signed error delta", "game", "game_total", gt, "t_vs_mkt_err",
                     "negative = our total beat the line on average"))

    # ---------------- 2b. projected box vs real box ----------------
    since_box = min(CHANGES["box_minutes"], CHANGES["box_stats"])
    players, pplay = [], []
    seen = set()
    ids = []
    for day in sorted({r["date"] for r in grows if r["date"] >= since_box}):
        try:
            ids += [(g["game_id"], day) for g in get(f"/api/slate?date={day}").get("games", [])
                    # the day's last saved board is often built mid-game; final_box decides below
                    if g.get("status") not in (None, "STATUS_SCHEDULED", "STATUS_POSTPONED")]
        except Exception as e:
            print(f"warn: slate {day}: {e}", file=sys.stderr)
    for gid, day in ids:
        if gid in seen:
            continue
        seen.add(gid)
        try:
            gd = get(f"/api/game/{gid}?date={day}")
        except Exception as e:
            print(f"warn: game {gid}: {e}", file=sys.stderr)
            continue
        box = (gd.get("game") or {}).get("box") or {}
        fb = (gd.get("final_box") or {}).get("teams") or {}
        for side in ("home", "away"):
            team = gd["game"][side]
            proj = (box.get(side) or {}).get("players") or []
            act = {p["name"]: p for p in (fb.get(team) or {}).get("players") or []}
            if not act:
                continue
            for p in proj:
                pp = p.get("p_play", 1.0) * p.get("p_in", 1.0)   # P(gets in) from nba/appearance.py (12-11)
                a_ = act.get(p["name"])
                played = bool(a_ and (a_.get("min") or 0) > 0)
                pplay.append({"date": day, "p": pp, "played": played})
                # box numbers are expectations (minutes x P(plays)), so compare to the actual with a
                # DNP (or a name missing from the final box) as 0 — conditioning on "played" would
                # make every deep-bench projection look low (garbage-time selection)
                pm = p.get("min") or 0
                role = "starter" if p.get("starter") else ("bench 20+" if pm >= 20 else ("bench 10-20" if pm >= 10 else "bench <10"))
                row = {"date": day, "role": role}
                for s in STATS:
                    row[s] = (p.get(s) or 0) - ((a_ or {}).get(s) or 0 if played else 0)
                players.append(row)
            for o in (box.get(side) or {}).get("out") or []:
                a_ = act.get(o["name"])
                pplay.append({"date": day, "p": o.get("p_play", 0.0),
                              "played": bool(a_ and (a_.get("min") or 0) > 0)})
    out["box"] = {"since": since_box, "players": len(players), "games": len(seen)}
    for role in ("starter", "bench 20+", "bench 10-20", "bench <10", None):
        sub = [x for x in players if role is None or x["role"] == role]
        for s in STATS:
            if role is None and s != "min":
                continue
            F.append(finding(f"Box {s} bias, {role or 'all projected'} (proj - actual, DNP = 0)", "player", s, sub, s))
    for lo, hi in ((0.0, 0.05), (0.05, 0.5), (0.5, 0.95), (0.95, 1.01)):
        sub = [dict(x, d=(1.0 if x["played"] else 0.0) - x["p"]) for x in pplay if lo <= x["p"] < hi]
        F.append(finding(f"P(plays) {lo:.2f}-{min(hi, 1):.2f}: actual play rate - predicted", "pplay", "pplay", sub, "d",
                         "a healthy deep-bench player at P=1 who sits (coach's decision) counts as a miss"))

    # ---------------- 3. props ----------------
    since_p = CHANGES["props_model"]
    allp = []                                     # /api/props/record lists best rows only; the day view has all
    for d in prec.get("days", []):
        if d["date"] >= min(since_p, CHANGES["props_best"]):
            allp += get(f"/api/props/record?date={d['date']}").get("rows", [])
    prows = [r for r in allp if r.get("actual") is not None and r["date"] >= since_p]
    for st in ("pts", "reb", "ast", "fg3m"):
        sub = [dict(r, e=r["proj"] - r["actual"]) for r in prows if r["stat"] == st and r.get("proj") is not None]
        F.append(finding(f"Prop projection bias {st} (proj - actual)", "prop", f"prop_{st}", sub, "e"))
        for side in ("OVER", "UNDER"):
            # calibration of the side we picked: hit - model's P(side), pushes excluded
            c = []
            for r in sub:
                if r["side"] != side or r.get("win") is None or r.get("p_over") is None:
                    continue
                p_side = r["p_over"] if side == "OVER" else 1 - r["p_over"]
                c.append(dict(r, c=(1.0 if r["win"] else 0.0) - p_side))
            F.append(finding(f"Prop calibration {st} {side}: hit - model P", "calib", "calib", c, "c",
                             "negative = model overconfident on this side"))
    best = [r for r in allp if r.get("is_best") and r["date"] >= CHANGES["props_best"]]
    out["props_best_since_change"] = tally([dict(r, bet_win=r.get("bet_win", r.get("win"))) for r in best], "bet_win") | {
        "units_at_price": round(sum(r.get("units") or 0 for r in best), 2)}

    # the best-prop rule changed 2026-12-23 (value at the best price, PR 22): its own record, and the
    # old edge-floor rule's picks kept apart so the two are never mixed in one line
    br = prec.get("best_rule") or {}
    since_rule = br.get("since") or "2026-12-23"
    allb = prec.get("best") or {}                 # every best prop since launch (graded at the bet line)
    old_r = {k: (allb.get(k) or 0) - (br.get(k) or 0) for k in ("w", "l", "units")}
    old_r = dict(old_r, n=old_r["w"] + old_r["l"], units=round(old_r["units"], 2))
    out["props_rule"] = {"since": since_rule, "new": br, "old": old_r}

    out["findings"] = F
    json.dump(out, open(a.json, "w"), indent=1, default=str)

    # ---------------- markdown ----------------
    R = out["record"]
    y = R["yesterday"]
    ro = R["rolling"]
    L = [f"# Daily review for {yday}", ""]
    L.append(f"**Yesterday ({y['games']} games):** ATS {rec_line(y['ats'])}, O/U {rec_line(y['ou'])}, "
             f"best props {rec_line(y['props_best'])}, all props {rec_line(y['props_all'])}")
    if y["props_by_stat"]:
        L.append("Props by stat: " + ", ".join(f"{k} {rec_line(v)}" for k, v in sorted(y["props_by_stat"].items())))
    L.append("")
    L.append(f"**Since launch ({ro.get('n')} games):** ATS {rec_line(ro.get('ats_all'))}, O/U plays (edge >= 2) {rec_line(ro.get('ou_plays'))}, every lean {rec_line(ro.get('ou_all'))}, "
             f"Top Picks ATS {rec_line(ro.get('top_ats'))}, O/U {rec_line(ro.get('top_ou'))}; margin MAE {ro.get('margin_mae')} "
             f"vs market {ro.get('market_mae')}")
    pr = R["props_rolling"]
    L.append(f"Props: best {rec_line(pr.get('best'))}, all {rec_line(pr.get('all'))}, overs {rec_line(pr.get('over'))}, "
             f"unders {rec_line(pr.get('under'))}; best since last change {rec_line(out['props_best_since_change'])}")
    PRu = out["props_rule"]
    L.append(f"**Best props, new value rule (since {PRu['since']}): {rec_line(PRu['new'])}**; "
             f"old edge-floor rule (before {PRu['since']}): {rec_line(PRu['old'])}")
    bs = pr.get("by_stat") or {}
    L.append("Props by stat (best / all): " + ", ".join(f"{k} {rec_line(v.get('best'))} / {rec_line(v.get('all'))}" for k, v in sorted(bs.items())))
    L.append("")
    G = out["games"]
    L.append(f"Margin MAE {G['margin']['mae']} vs line {G['margin']['mae_market']} (n={G['margin']['n']}); "
             f"total MAE {G['total']['mae']} vs line {G['total']['mae_market']} (n={G['total']['n']}); "
             f"box: {out['box']['players']} player-games in {out['box']['games']} games since {since_box}")
    L.append("")
    for status in ("ACTIONABLE", "WATCH"):
        fs = [f for f in F if f["status"] == status]
        L.append(f"## {status} ({len(fs)})")
        for f in fs:
            L.append(f"- {f['name']}: mean {f['mean_err']} (SE {f['se']}, t {f['t']}, n {f['n']}; halves {f['half1']} / {f['half2']})"
                     + (f" — {f['note']}" if f["note"] else ""))
        L.append("")
    print("\n".join(L))


if __name__ == "__main__":
    main()
