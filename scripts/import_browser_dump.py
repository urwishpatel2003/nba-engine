"""
scripts/import_browser_dump.py — one-off: convert the ESPN dumps collected through a browser
(used to bootstrap history when the dev sandbox could not reach ESPN) into the same parquet
tables nba/espn.py writes. Railway never needs this; it fetches ESPN directly.

  team dump   : id,yyyymmdd,season_type,periods,H,A,hpts,apts,"fgm/fga|3m/3a|ftm/fta",oreb,dreb,tov,ast (x2),spread,total,"details"
  player dump : id,team,player_id,"name",pos,starter,dnp,"<14 stats space-separated in espn.PLAYER_KEYS order>"
  odds dump   : id \t core \t n \t [[provider, spread, total, details], ...]
"""
import csv, io, json, sys
import pandas as pd
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent.parent))
from nba.espn import season_of, spread_from_details, lines_from_core, PLAYER_KEYS, player_row
from nba.config import RAW


def teams(path):
    G, L = [], []
    for ln in open(path):
        ln = ln.rstrip("\n")
        if not ln:
            continue
        cut = ln.rfind(",")
        det = json.loads(ln[cut + 1:]); f = ln[:cut].split(",")
        gid, ds, st, per, H, A, hp, ap = f[:8]
        g = {"game_id": gid, "date": pd.Timestamp(ds).strftime("%Y-%m-%d"), "season": season_of(ds),
             "season_type": int(st), "periods": int(per or 4), "home": H, "away": A,
             "home_pts": int(hp), "away_pts": int(ap)}
        for side, box, rest in (("home", f[8], f[9:13]), ("away", f[13], f[14:18])):
            (fgm, fga), (m3, a3), (ftm, fta) = [tuple(int(x or 0) for x in p.split("/")) for p in box.split("|")]
            oreb, dreb, tov, ast = [int(float(x or 0)) for x in rest]
            g.update({f"{side}_fgm": fgm, f"{side}_fga": fga, f"{side}_fg3m": m3, f"{side}_fg3a": a3,
                      f"{side}_ftm": ftm, f"{side}_fta": fta, f"{side}_oreb": oreb, f"{side}_dreb": dreb,
                      f"{side}_tov": tov, f"{side}_ast": ast})
        G.append(g)
        sp, ou = f[18], f[19]
        if det or ou:
            L.append({"game_id": gid, "spread_home": spread_from_details(det, H, A),
                      "total_line": float(ou) if ou else None, "line_source": "espn_pickcenter", "n_books": 1})
    return pd.DataFrame(G), pd.DataFrame(L)


def players(path):
    idx = {k: i for i, k in enumerate(PLAYER_KEYS)}
    rows = []
    for rec in csv.reader(open(path)):
        if not rec:
            continue
        gid, team, pid, name, pos, starter, dnp, stats = rec[:8]
        vals = stats.split(" ") if stats else []
        ath = {"athlete": {"id": pid, "displayName": name, "position": {"abbreviation": pos}},
               "starter": starter == "1", "didNotPlay": dnp == "1"}
        rows.append(player_row(gid, team, ath, vals, idx))
    return pd.DataFrame(rows)


def core_odds(path, games):
    ha = games.set_index("game_id")[["home", "away"]]
    L = []
    for ln in open(path):
        p = ln.rstrip("\n").split("\t")
        if len(p) < 4 or p[0] not in ha.index:
            continue
        items = [{"provider": {"name": x[0]}, "spread": x[1], "overUnder": x[2], "details": x[3]} for x in json.loads(p[3])]
        h, a = ha.loc[p[0]]
        r = lines_from_core(items, h, a)
        if r:
            L.append({"game_id": p[0], **r})
    return pd.DataFrame(L)


if __name__ == "__main__":
    # every dump set: _team_js*.txt / _players_js*.txt / _odds_js*.txt (one per backfill run)
    G, Lp = zip(*[teams(p) for p in sorted(RAW.glob("_team_js*.txt"))])
    g = pd.concat(G).drop_duplicates("game_id")
    l = pd.concat(Lp)
    l = l[l.spread_home.notna()] if len(l) else l
    od = [core_odds(p, g) for p in sorted(RAW.glob("_odds_js*.txt"))]
    if od:
        l = pd.concat([l] + od).drop_duplicates("game_id", keep="first")
    l = l[l.game_id.isin(g.game_id)]
    g.sort_values(["date", "game_id"]).to_parquet(RAW / "games.parquet", index=False)
    l.to_parquet(RAW / "lines.parquet", index=False)
    pl = [players(p) for p in sorted(RAW.glob("_players_js*.txt"))]
    if pl:
        pd.concat(pl).drop_duplicates(["game_id", "player_id"]).to_parquet(RAW / "players.parquet", index=False)
    print(len(g), "games;", len(l), "lines;", int(l.spread_home.notna().sum()), "spreads;",
          int(l.total_line.notna().sum()), "totals")
