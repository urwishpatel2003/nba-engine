"""Best props: expected value at the best offer, fresh prices only, bets graded at the offer's line."""
import os
import sys
import time

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from nba import props as P  # noqa: E402
from nba import pipeline  # noqa: E402

AK = {"pts": (3.14, 0.27), "reb": (1.76, 0.25), "ast": (1.30, 0.35), "fg3m": (1.14, 0.40)}


def off(line, price):
    return {"line": line, "price": price, "book": "X"}


def test_value():
    # no disagreement, fair coin, -110: the value is about minus the vig
    p, ev = P.bet_value(0.5, 0.5, 5.5, "UNDER", off(5.5, -110), "reb", AK["reb"], (0, 1, 0))
    assert abs(p - 0.5) < 1e-6 and abs(ev - (0.5 * (1 + 100 / 110) - 1)) < 1e-6
    # a better line or a better price is worth more, on both sides and for every stat
    for s, l in (("pts", 20.5), ("reb", 5.5), ("ast", 4.5), ("fg3m", 2.5)):
        for side, better in (("UNDER", l + 1), ("OVER", l - 1)):
            base = P.bet_value(0.45, 0.5, l, side, off(l, -110), s, AK[s])[1]
            assert P.bet_value(0.45, 0.5, l, side, off(better, -110), s, AK[s])[1] > base
            assert P.bet_value(0.45, 0.5, l, side, off(l, 105), s, AK[s])[1] > base
    # a push on a whole number is never counted as a win
    half = P.bet_value(0.5, 0.5, 5.5, "UNDER", off(5.5, -110), "reb", AK["reb"])[0]
    whole = P.bet_value(0.5, 0.5, 5.5, "UNDER", off(6.0, -110), "reb", AK["reb"])[0]
    assert abs(half - whole) < 1e-6
    # Maxey, 2026-12-23: model 40% over 2.5 threes, book 49%, -118. A lean worth ~0, not a bet.
    ev = P.bet_value(0.4044, 0.488, 2.5, "UNDER", off(2.5, -118), "fg3m", AK["fg3m"])[1]
    assert ev < 0.02 and not P.qualifies(ev, -118, 1.0, 7, 5)


def test_qualifies():
    ok = dict(ev=0.05, price=-110, p_play=1.0, n_books=5, line_age_min=10)
    assert P.qualifies(**ok)
    for bad in (dict(ev=0.03), dict(price=-160), dict(p_play=0.8), dict(n_books=2), dict(line_age_min=200),
                dict(model="v1")):
        assert not P.qualifies(**{**ok, **bad}), bad


def test_record_counts_the_bet():
    d = pd.DataFrame({"bet_win": [True, False, None], "units": [0.9, -1.0, 0.0]})
    r = P._rec(d)
    assert (r["w"], r["l"], r["p"], r["units"]) == (1, 1, 1, -0.1)


def test_pretip_pull():
    now = pd.Timestamp.now(tz="UTC")
    g = lambda h, a, m, st="STATUS_SCHEDULED": {"home": h, "away": a, "status": st,
                                                "tip_utc": (now + pd.Timedelta(minutes=m)).isoformat()}
    scheds = {0: [g("PHI", "HOU", 30), g("BOS", "NYK", 120), g("LAL", "DEN", 20), g("MIA", "ORL", -5, "STATUS_IN_PROGRESS")]}
    old = time.time() - 3 * 3600
    pr = {"fetched_at": old, "remaining": "5000", "events": {"LAL|DEN": {"fetched_at": time.time() - 300, "markets": []}}}
    calls = []
    real = P.fetch
    P.fetch = lambda log=print, only=None, **k: calls.append(only) or {"events": {}, "remaining": 1}
    try:
        pipeline._props_pretip(scheds, pr)
        assert calls == [{"PHI|HOU"}]                        # close, stale; not far off, fresh or started
        pipeline._props_pretip(scheds, {**pr, "remaining": "100"})
        assert len(calls) == 1                               # credit floor
    finally:
        P.fetch = real


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f()
            print("ok", k)
