# CLAUDE.md

Operational guide for this repo. Read this first. Sister projects: `nfl-engine` (same
squad / units / styles / market design, Flask on Railway) and `mlb-signal`.

## What this is

A daily NBA spread and total engine, served as a Flask web app on Railway. It pulls ESPN
(schedule, box scores, injuries, archived lines) and The Odds API (live lines), rebuilds a
point-in-time model of every team and player, projects each game, and compares the
projection to the market with an honest walk-forward backtest and a live ledger.

## Pipeline

```
nba/espn.py ─▶ data/raw/{games,players,lines}.parquet ─▶ nba/state.py (point-in-time walk)
   ─▶ data/processed/features.parquet ─▶ nba/model.py (ridge, refit) ─▶ nba/slate.py (board)
   ─▶ app/server.py (pages + API)        nba/backtest.py (walk-forward)   nba/ledger.py (live record)
```

`nba/pipeline.py` runs it: **full** (ESPN history update, rebuild, refit, backtest, boards)
once a day, **light** (injuries + Odds API + boards) every `ODDS_REFRESH_MIN`.

```bash
pip install -r requirements.txt
python -m nba.pipeline                # full refresh (needs ESPN reachable)
python -m nba.pipeline --no-fetch     # rebuild from stored parquet only
python -m nba.pipeline --light        # odds + injuries + today's/tomorrow's boards
python -m nba.backtest                # walk-forward report -> data/processed/backtest.json
python tests/test_spread_convention.py
NBA_NO_SCHEDULER=1 python -m app.server   # http://localhost:5000
```

## The model (three layers, like the NFL engine)

1. **Squad talent** (`League.squad`): per-player minutes-weighted EWMA of
   `36 * (GameScore + 0.2*plus_minus) / minutes`, shrunk to a replacement prior; expected
   minutes EWMA. Team talent = available players only, minutes rescaled to 240. Backtest
   availability = who actually played; live = rotation x P(plays) from ESPN injuries.
2. **Position vs position**: G / W / B buckets (ESPN position refined by the player's own
   rebound/assist/3PA profile, point-in-time). Per team: points per 100 scored by each unit
   and allowed to the opponent's same unit; plus unit talent of the available players.
3. **Playing style**: four factors + 3PA rate + pace, offense vs the factors the opponent's
   defense allows, mapped to points per possession (`STYLE_PPP`, fit on 2023-24 only).

4. **Lineup value** (`League.value`, features `val`/`lost`, added 2026-12-01): who is available,
   as expected-minutes share x (impact36 - replacement), NOT re-spread to 240 — so a star sitting
   leaves a hole (Harden out: -2.1 pts; Harden + Mobley: -3.9) instead of the ~0.7 the re-spread
   squad talent gave. `lost` = value below the team's recent norm (recent ratings already carry a
   long absence). Walk-forward margin MAE 10.73 -> 10.69. Shown as one "Lineup" bar.

5. **Plus-minus ratings** (`nba/rapm.py`, feature `rapm`, added 2026-12-02): ridge-regularized
   plus-minus from each player's game +/- (no stints in the archive, so floor-sharing is inferred
   from minutes), refit monthly on the 3 years before, 2-year half-life. Team feature = available
   players' expected-minutes share x rating, not re-spread. Pipeline walk-forward: margin MAE
   10.69 -> 10.62, ATS 49.5 -> 50.1% (edge >= 3: 51.1%). `LAM`/`HALF_DAYS` came off a small grid
   that included graded seasons.

6. **Tonight's absences** (`League.missing`, feature `miss`, added 2026-12-02): value of the
   recent rotation (21 days) who are out tonight, min(exp_min, 40)/48 x (impact36 - replacement).
   Walk-forward residuals fell 0.10 pt per unit of missing value (t=-4) while the closing line's did
   not: the engine under-charged absences. Tune MAE 10.4881 -> 10.4853; held out 2024-25+: games with
   a 5+ unit star gap MAE 11.406 -> 11.379, ATS edge >= 4 51.6 -> 52.8% (n=233). Cunningham out now
   costs DET ~2.1 pts (was 1.8). Part of the "Lineup" bar.

Plus opponent-adjusted ratings, rest, back-to-backs, home court. A ridge fit turns the layers
(each already in points) into margin and total; `Engine.components` shows where the margin
comes from. Constants carry inline reasons; keep the reason next to the number when tuning.

## Totals: market total + what it misses (2026-12-02)

The engine's own total loses to the line (MAE 14.86 vs 14.33; edges 48-49% O/U). The board's total
is now `nba/totals.py`: the closing total plus a heavily shrunk ridge (ALPHA 3000) on (final total -
line) using the point-in-time team features, the line, and the referee crew (`nba/refs.py`; crews
backfilled 2016-17 on into `data/raw/officials.parquet`, live crews fetched the morning of the game
by `pipeline._attach_refs`). Protocol: alpha picked on 2018-19..2023-24, then ONE run on 2024-25..
2026-27. Held out: MAE 14.292 vs market 14.306; O/U at edge >= 2 54.0% (n=687), >= 3 58.0% (n=224).
Pipeline walk-forward (monthly refits, all graded seasons): MAE 14.330 vs 14.334; >= 2 54.3%
(n=1,830), >= 3 54.9% (n=526). Edges are small by design; `MIN_EDGE_TOTAL` is 3 on this scale (Uvi's choice).

**Totals add-ons tested 2026-12-03 (not in the model):** team over/under form (last 5/15 games of
total - line, points for/against vs the implied team total), pace clash, early season, summed
absences. Tune (alpha 3000) MAE 14.3445 -> 14.3407, but held out 14.2891 -> 14.2938 (worse), so
none kept. The current model re-checked on the held-out seasons with the `miss` features in: MAE
14.289 vs market 14.307, O/U at edge >= 3 59.2% (n=196). Extra referee features (crew home-cover
residual, home-minus-away FTA, possessions, built like `refs.py`): quintile cover/over rates flat,
held-out corr <= 0.035. Not used.

**Totals "no play" floor (2026-12-11)**: live O/U went 21-31 on every lean (12-01..12-10), but 44 of 52
leans were under 2 pts, and the walk-forward says those are coin flips (|edge| < 2: 50.8%, n=7,880; >= 2:
53.9%, n=2,007; >= 3: 56.6%). Live (market-anchored totals, 12-02..12-10): edges >= 2 went 5-6. Leans under `MIN_EDGE_TOTAL_PLAY`
(2) now show as "no play"; the record's `ou_plays` (edge >= 2, market-anchored totals only) is the totals
record. Also tested: dropping the ridge intercept (the model leans ~+0.3 over because finals ran 0.36 above
the close historically): tune MAE 14.4769 -> 14.4762, >= 2 54.0 -> 53.4%, held out >= 3 59.4 -> 61.6% —
a wash on the tune seasons, so not shipped.

**Recency blend (2026-12-11)**: `TotalsModel` averages the all-history ridge with one whose game weights
halve every `HALF_LIFE_DAYS` (730), so the miss model follows the current scoring era faster. Monthly
walk-forward: 2018-19..2023-24 MAE 14.477 -> 14.478 (O/U >= 2 54.0 -> 53.1%); 2024-25 + 2025-26 MAE
14.297 -> 14.300, >= 2 53.6 -> 54.3% (n 539 -> 407), >= 3 58.3 -> 59.4% (n 180 -> 96); 2026-27 to Nov
MAE 14.220 -> 14.184 vs market 14.186. Fewer edges clear 2 and 3. Also tried (not shipped): recency-only
fits (half-life 365 / 730), alpha 1000 / 10000, league drift (last-300-game and season-to-date total minus
line), the engine's own total minus the line, a shallow GBM on the residual: none better on both the
tune and recent seasons. The line already prices the 3-point era; MAE differences between all of these
are within +-0.03 (paired SE ~0.01-0.02).

**Spreads are NOT beaten with pregame information.** A residual GBM with the backtest's
"who actually played" availability shows 54-60% ATS, but the same model with availability known
before the game (who played in the team's previous game) is 49.9%, and `played > 0 min` also leaks
garbage-time usage. Live, the active list is known ~30-60 min pre-tip and the close usually has it.
Only the live ledger can show a lineup-timing edge; don't quote the backtest number.

**Market-anchored spread (tested 2026-12-03, not in the model).** The totals recipe applied to spreads:
ridge on (margin + spread_home) with the line (spread, spread^2, |spread|, spread x total), every
non-availability team feature, refs, and point-in-time ATS form (last 5 / 15 cover margins, cover
streak, last result). Monthly walk-forward, alpha 300..10000 on 2018-19..2023-24: team features corr
+0.008, no band above 50.2%; ATS form alone 52.6% at |pred| >= 1 (n=1,211), so it got the one
held-out run (2024-25..2026-27): 50.0% (n=268), corr -0.02. Noise. With the backtest's actual
availability added it reads 54.5% at >= 2 — the known lineup leak, not an edge.

**Opening lines / line movement (tested 2026-12-03, not in the model).** `data/raw/open_lines.parquet`:
median opening spread and total across ESPN core-API books (`homeTeamOdds.open`, `open.total`), only
populated from 2023-24 on (4,257 games; pulled through the browser). The open is worse than the close
(spread MAE 10.97 vs 10.77) and lines move toward the model: an availability-free engine's edge vs
the open correlates +0.26 with the spread move and +0.41 with the total move. Against the OPEN that
model hits 53.3% at spread edge >= 4 (n=1,243) and 54.6% at total edge >= 3 (n=2,080) — but the
win lives in big moves (news, stale opens): totals with |move| <= 3 hit 51.5%, and against a line
that has made half its move (where a morning bet would sit) spreads 50.2%, totals 50.1%. Spread by
season at >= 4: 49.4 / 57.3 / 53.5 / 47.0%. Following the move itself: 51.1%. No bettable edge;
the live ledger's CLV is the right place to watch it.

## Style clashes (tested 2026-12-01, not in the model)

`state` tracks 3P%, 2P%, FT%, assisted-FG rate, blocked-2s rate and steal rate (offense and
allowed) next to the four factors, and the snapshot stores `ix_<stat>_<side>` = offense deviation x
defense deviation for each. Walk-forward, each clash term alone and all together left margin and
total MAE flat or worse (best: orb, -0.001), so they are shown on the matchup page ("Style
clashes") but are not model inputs. Re-test before adding any.

**Box-score repair**: ESPN's archive has all-zero team boxes (13% of 2016-18) and 2017-18 team
tov/ast that read 1-4 a game. `state.repair_box` rebuilds them from player sums, and
`_update_team` skips games with no box; this moved totals MAE 14.95 -> 14.86 and ATS 49.3 -> 49.5%.

## What the line misses: schedule spots (tested 2026-12-01, not in the model)

`nba/schedule.py` builds schedule-only features (3-in-4 / 4-in-6, miles, time-zone shift,
road-trip / home-stand length, plays-again-tomorrow, altitude visitor). Walk-forward ridge on
(result - closing line), monthly refits, 2018-19 on: ATS corr -0.003, no |pred| bucket above
52.4%; totals residual 50.9% overall, 51.0% at |pred| >= 0.5. Single spots: best is away team
playing again tomorrow (covers 51.9%, n=2,034) — still below break-even. The line prices these;
they are shown on the matchup page only. Also: the model's own edge has a NEGATIVE coefficient on
the totals residual (fading our total helped slightly) — the market total is the better number.

## Closing-line value

Every Odds API pull is appended to `odds_history.parquet` (consensus + best number/price/book);
the ledger records the open line + lean at first sight and the best price on the lean until tip;
`ledger.grade` reports CLV and units at the best price. The pre-tip lineup refresh pulls odds when
the cache is older than `ODDS_PRETIP_MIN` (30), so the frozen line is a real close.

## Player props

`nba/props_backtest.py` replays the projected box point-in-time over every stored game (EWMA
minutes re-spread to 240, decayed per-minute rates shrunk to the league, points scaled to the
market-implied team total) and writes `props_model.json`: MAE vs a season-to-date average, 2018-19
on, 215,909 player-games: pts 4.53 vs 4.70, reb 1.91 vs 1.95, ast 1.30 vs 1.34, threes 0.870 vs
0.872. It also fits the error spread `sd = a * mean^k` per stat. `nba/props.py` pulls Odds API
event props (points/rebounds/assists/threes), takes the consensus line and the median vig-free
P(over), prices the board's projected box (Normal for points, negative binomial for counts) and
flags best props with `props.qualifies`. Rows freeze at tip into `props_ledger.parquet`
and are graded on the box score (DNP = void, units at the best price).

**Best props fix (2026-12-02)**: the first graded night went 21-33 with ~25% of all lined markets
flagged (edge >= 0.10 on the RAW probability). Against synthetic lines (season average rounded to
.5) the raw P was overconfident (said 10%, hit 24%) and Normal points ignore the right skew (P over
the mean hits ~45%), so it leaned OVER on points. Now: (1) `props_backtest.calibrate` fits
`logit P = c0 + c1*logit(P_raw) + c2*log(mean)` per stat on 2018-19..2023-24 (held-out 2024-25 on:
Brier pts .2367 -> .2330, reb .2408 -> .2347, ast .2348 -> .2320, threes flat) and every price uses
it; (2) means are conditional on playing (the box carried a Questionable player at P x minutes,
pricing his UNDER as a lock; DNP is void); (3) best = calibrated edge >= `MIN_EDGE` (0.10), P(plays)
>= 0.95, >= 3 books, and once `props_lines_backtest.json` exists only stat x side bands that beat
break-even on real historical lines in both halves of the sample (`nba/props_lines.py`).

**Historical prop lines** (`nba/props_lines.py`): Odds API history (props from 2023-05-03), 40
credits per game for 4 markets + 1 per date. Runs on Railway when `PROPS_HISTORY_CREDITS` > 0 (a
TOTAL budget across restarts, never below 6,000 credits left), resumes from
`props_lines_done.json`, logs `PROPSBT` summary lines and the priced rows as `PROPSDUMP` gzip+base64
chunks (the volume isn't reachable from outside). The full refresh re-grades it daily. Selecting
the floor on the same sample is tuning: the both-halves rule is the guard; quote the live ledger.
**Result (2026-12-02, 11,992 credits, 297 games 2023-10-24..2026-11-23, 17,592 lines at the
close, graded at the median price)**: the closing line beats the projection (MAE pts 5.00 vs line
4.84, reb 2.03 vs 1.98, ast 1.51 vs 1.49; threes 1.115 vs 1.138) even though the backtest knows who
played. Every model side: ROI -4.3%. Overs lose at every edge (pts >= 0.10: 42%, -20%); unders are
~break-even (all unders at >= 0.10: -1.0% ROI, n=2,294). The best band (threes UNDER >= 0.10,
+1.9% ROI, SE 4.2) is noise. Gate rule (both halves > 0 AND ROI > 1.28 SE) passes nothing, so there
are NO best props. Blend fit: logit P(over) = 0.97 x book + 0.14 x model, so the model adds a
little information, not a bettable edge. To earn best props the projection has to beat the close
(minutes/usage when teammates sit, opponent defense), and be re-tested on these lines (free: they
are stored on the volume).
**Props v2 (2026-12-03)**: `nba/props_model.py`, a learned projection (gradient-boosted median +
mean per stat, walk-forward by season) on point-in-time features: minutes as starter / bench,
starter tonight, minutes / usage / points / assists / rebounds / 3PA of missing rotation players,
decayed / season / last-5 per-minute rates, opponent defense by position, pace, rest, market team
total and spread. P(over) = sd = a*mu^k + logistic calibration on 2019-20..2022-23 walk-forward
seasons (`props_v3_cal.json`); walk-forward predictions 2023-24 on in `props_v3_wf.parquet`. The
full refresh (and boot, if missing) fits the live models on Railway; `predict_board` builds the
same frame with tonight's rows (~25 s). Real-line test (same 297 games, 17,575 lines): MAE median
vs line pts 4.885 vs 4.833, reb 1.952 vs 1.978, ast 1.479 vs 1.495, threes 1.075 vs 1.139; blend
logit P(over) = 0.79 book + 0.29 model. Overs lose or are flat at every edge. Unders win in both
halves: reb >= .10 +6.4% (n=857), ast >= .10 +8.4% (686), threes >= .10 +7.7% (675), pts >= .15
+6.1% (286), at the median closing price. All unders blindly lose (-1.4 to -4.4%), so it is the
selection. Caveats: the test knows who actually played and started (the close does too), so best
props need the team's posted active list; floor choice saw these lines (both-halves rule is the
guard). Best = `BEST_FLOORS` (unders only) AND the daily gate still passes AND the side's median price is
inside `BEST_PRICE` (-150..+150), the top `MAX_PER_GAME` (5) edges per game (Uvi 2026-12-03: "3-5 per
game, odds +150 to -150"; replaced top 10 a day). `props_lines.best_rule` replays it on the real lines
(`best_rule` in `/api/props/lines`, `PROPSBT rule` log lines).
`GET /api/props/lines` serves the report. The live ledger is the real test.
**Presence leak fix (2026-12-07, files renamed v3)**: live best props went 86-99 (-22 u) in the first
week; every graded line showed the projection LOW on starters (20-25 pt scorers 2.1 pts under the
actual). Cause: `n_present` / `pres_min` counted everyone who PLAYED. In history a 13-man night is a
blowout (starters 27.5 min vs 31.5 on a 10-man night), and live every dressed player (13-14) was
"present", so every game looked like garbage time. Now both count rotation players only (same
definition live and in history). Walk-forward MAE pts 4.364 -> 4.382 (the leak had flattered it);
replaying the week's 1,345 live lines: pts MAE 4.84 -> 4.70, bias on 20-25 pt projections 2.1 -> 0.4.
The real-lines unders result above came from the leaky model; the re-graded gate decides best props.
Rule: any history feature built from who played in THAT game is a leak unless the live frame builds
it the same way from tonight's known list.
**Best props = value at the best price (2026-12-23, `props.bet_value` / `qualifies`)**: the edge-floor rule went
204-172 for -14.8 u (376 picks, -3.9%), because an "edge" is a disagreement with a book that is usually right
(live log loss: book .6864, model .6944) and the rule ignored the price it laid. Now P(win) = the book + model blend
fit on the real closing lines (logit: -0.058 + 0.872 book + 0.200 model, refit daily), moved to the best line on
offer (`move_line`), and best = expected value >= `MIN_EV` (.04) at the best price, that price inside
`BEST_PRICE`, lineups posted, P(plays) >= .95, >= 3 books, top 5 a game. Fit on 2023-10..2026-11 lines, tested on
the live ledger 12-01..12-22 it never saw (price window only): EV >= .02 +4.7% (n=1,471), >= .04 +7.6% (n=725, SE
3.6), >= .04 top 5 a game on half-point lines (the live rule) +2.2% (n=465, SE 4.5). Caveats: at the MEDIAN closing price the rule does not win on the
old lines (`ev_rule` in `/api/props/lines`: >= .04 -4.4%, SE 5.5), so the gain is line shopping plus the model, and
the floor was chosen with the live numbers in view. Judge it on `best_rule` in `/api/props/record` (picks since
`RULE_SINCE`). Also tested on the historical lines, no better than the two-term blend: per-stat weights, season
average vs line, starter, minutes, hold, a small GBM. `BEST_FLOORS` / the gate are kept only for the old rule's replay.
**Fresh prices**: picks wait for lineups (~60 min pre-tip) but lines were pulled every 4 h, so picks could be flagged
at prices long gone. `pipeline._props_pretip` re-pulls a game's lines inside `PROPS_PRETIP_MIN` (40) of tip (4 credits a
game, once or twice), and a best prop needs a price under `MAX_LINE_AGE_MIN` (60) old.
**Record = the bet**: W-L is graded at the best line (`bet_win`), like the units; it used the consensus line before
(182-189 for the same picks). `win` stays on the consensus line for calibration checks.
Cost: ~4 credits per game per live pull; `PROPS_REFRESH_MIN` (default 240, 0 = off) between 10:00
and 22:00 ET.

## Matchup page, lineups, projected box score

- `#/game/<id>/<date>` reads `GET /api/game/<id>`: the board row (one game, one number) plus
  `nba/boxscore.py` history blocks (last-10 form with ATS/O-U, head-to-head, actual box of a
  stored final and of the last meeting).
- **Projected box** (`boxscore.project_team`, built inside `build_board`): expected minutes x
  P(plays) re-spread to 240 (starters-first when the rotation is over-full, `TOP_DOWN`), per-minute
  rates from the last 25 games shrunk to the league rate, points scaled to the board's team score,
  volume stats to the projected pace.
- **Learned minutes** (2026-12-08, `boxscore.apply_model_minutes`): after `build_board`, the light
  refresh swaps the re-spread minutes for the props model's `med_min` (minutes if he plays) x P(plays)
  and moves each player's stats with them (team score kept). 37 live games 2026-12-01..07, 773 players
  who played: MAE 4.68 -> 4.35 min (deep bench bias +4.1 -> +0.3, rotation bench -2.2 -> -0.4,
  starters 3.9 both). No rescale to 240 (it cost starters a minute). Fit with the other live models.
- **Bench appearance** (2026-12-11, `nba/appearance.py`): first full slate on learned minutes (12-10, 13
  games): starters MAE 4.13 (bias +0.2), bench 20+ 3.95 (was 5.34), 10-20 5.11 (5.46), deep bench 5.07 with
  +2.7 min bias: healthy deep bench at P = 1 sat ~1 game in 6. Non-starters' box minutes are now x P(gets in |
  dressed), a small GBM on share of the team's last 10 games played, games since he last played and his
  minutes when he played. Fit to 2022-23, tested 2024-25 on: Brier .168 -> .102; minutes MAE < 10 min 5.22
  -> 4.31, 10-20 7.40 -> 6.83, 20+ flat. Box only (props stay conditional on playing).
- **Average, not median, minutes** (2026-12-17): live 12-11..16 starters ran +1.0 min high (n=374, t=3.6).
  Starter minutes skew low (blowouts), so a median model sits above the average. `med_min` is now a
  squared-loss fit: walk-forward starters bias 2025-26 +0.73 -> +0.29, 2026-27 +0.42 -> +0.07, MAE no worse.
- **Dressed DNPs count as present for minutes** (2026-12-22): live boxes 12-18..21 ran -1.1 min (n=796), while
  the minutes model is unbiased on history. Cause: in history a dressed rotation player who got a DNP counted as
  MISSING (the frame keeps played rows only), live every dressed player is present, so live `pres_min` ran higher
  and minutes lower. `med_min` now trains on `frame(..., dressed_present=True)` (a box DNP row of a player who
  played the team's previous game = present). Live-style replay of every November 2026 game (4,723 players who
  played): bias -0.72 -> -0.07, MAE 4.368 -> 4.278. NOT applied to the stat models: on the 17,575 real prop lines
  it moved pts MAE 4.900 -> 4.916, threes 1.073 -> 1.080 and the gate dropped the ast / reb unders.
  Live model file renamed `props_model_v3d.pkl` so boot refits it.
- **Box = props numbers** (2026-12-23): Uvi saw the box and the props disagree (Maxey: box 1.9 threes, prop model
  2.3 vs line 2.5); on 655 lined props the box sat on the other side of the line 41% of the time. The box's
  pts / reb / ast / threes are now the props model's `mu_<stat>` x P(plays) x P(gets in) (shot attempts and
  off/def rebounds move with them), and the team-score rescale is skipped. The props model is the more accurate
  number: 17,575 real lines MAE pts 4.90 vs old box 4.99, reb 1.97 vs 2.03, ast 1.48 vs 1.51, threes 1.07 vs
  1.12; live 12-11..22 (3,831 graded props) 4.87/1.95/1.52/1.07 vs 4.91/1.97/1.54/1.09. Points are then still
  scaled so the team adds up to the board's team score: unscaled, the box summed 8-15 pts under it (box minutes
  ~230, props model ~0.4 pt low per player). So threes / rebounds / assists match the props exactly; box points
  sit a few % above the points prop projection.
  Also tested: picking only props where the old box agreed with the side. Hit rate rose (live 53.2 vs 47.7%;
  real lines 53.3 vs 49.3%) but real-lines ROI did not (agree -3.9%, disagree -3.0%: agreeing sides are the
  more juiced ones), so best props are unchanged.
- **Lineups** (`nba/lineups.py`): ESPN's per-game competitor roster becomes the ACTIVE list
  ~30-60 min before tip (entries get didNotPlay/starter flags) and flags the five starters at tip;
  before that the team depth chart's rank-1 healthy players are the projected five. `slate.availability`
  uses the active list over the injury report (not listed = 0, dressed = 1, returning starter added).
  The scheduler runs a free `lineups` refresh every `LINEUP_REFRESH_MIN` (10) inside 90 min of a tip.
  Starters change availability (which the backtest models: who actually played) and box minutes
  (`STARTER_MIN`); they do not add a new model feature.

## Minutes limits and Top Picks ranking (2026-12-02)

- `League.exp_min`: a player's first game back from an absence is cut by team games missed
  (`RETURN_MIN_FACTOR`, measured on all 2016-26 returns: 16+ missed plays 75% of his old minutes).
  Feeds squad, value, rapm and the projected box. Backtest effect is ~0 (returns are rare); it is
  there so a returning star's box and props are not priced at full minutes.
- Top Picks (`rank_picks`): only spread edges >= `MIN_EDGE_SPREAD` (4) and total edges >=
  `MIN_EDGE_TOTAL` (3 on the market-anchored total, Uvi's choice 2026-12-02); up to 3 each, biggest |edge| first, locked at tip. Days with
  no qualifying edge have no Top Picks. `band_hit` (the backtest hit rate of the edge's band) is
  shown on the cards: in the walk-forward the 3-5 pt ATS band covered ~52% and 5-7 ~46%, and the
  totals bands are all at or below 50%.

## Daily review loop (2026-12-08)

A scheduled Claude run every morning (12:23 ET, after the 9 ET refresh grades yesterday) runs
`python scripts/daily_review.py`: yesterday's and the rolling record by market, margin/total errors vs
the line, the projected box vs the real box by role (DNP = 0), P(plays) calibration, prop projection
bias and P(over) calibration by stat x side. A finding is ACTIONABLE only at n >= `MIN_N`, |t| >= 3,
same sign in both date halves and a minimum size; one night never qualifies. Each component is
measured only on slates since its last change (`CHANGES` in the script): a PR that changes a component
updates its date there, so a fixed bias isn't "found" again on pre-fix games. A fix ships only after it
improves the walk-forward / real-lines test, not the live sample that flagged it.

## Spread convention (do not get this wrong)

`spread_home` = the HOME team's own line, **negative = home favored** (ESPN and Odds API
agree). Home covers iff `margin + spread_home > 0`. Market home margin = `-spread_home`.
`edge = pred_margin - (-spread_home)`, positive = model likes home more than the market.
`tests/test_spread_convention.py` checks this on parsers, history, and grading.

## Honest results

See `data/processed/backtest.json` / the Backtest page. The standalone model is a real
predictor but has not beaten the closing line (ATS ~49%, break-even 52.4%; best MAE blend
puts ~0 weight on the model). Treat leans as research. Don't tune on the graded seasons and
then quote those seasons — any new feature must improve the walk-forward numbers.

## Gotchas

- **No leakage**: `state.build` snapshots all of a day's games before updating with any of
  them. Anything new in the snapshot must only read state, never the game row's result.
- **Data bootstrap**: the dev sandbox couldn't reach ESPN, so history was collected through a
  browser and converted with `scripts/import_browser_dump.py`. Railway fetches ESPN directly.
- **ESPN projection providers** (accuscore, betegy, numberfire) appear next to sportsbooks in
  odds lists; `MODEL_PROVIDERS` excludes them from the market median.
- **All-Star / exhibition games** are dropped (`nba.teams.is_nba`).
- **Lineup bar is home minus away**: two short-handed teams net to ~0 (DET without Cunningham vs
  MEM without Boozer/Grant/Pippen/Jackson, 2026-12-02: each side -1.8, bar ~0). `slate._absence_cost`
  puts each team's own cost on the board (`absence`), shown on the matchup page and slate cards. A
  player out longer than the 21-day rotation window (Duren, 6 weeks) is not in the rotation: his
  absence is already in the recent team ratings and is listed as "priced in".
- **Numbers lock at tip**: `build_board` copies a started game's row from the last saved board
  (`locked`) and only updates the score. The Odds API serves in-play lines and the model is refit
  on every deploy, so re-pricing started games made their edges drift. The ledger froze them already.
- **Odds API credits**: each light refresh = 1 call x 3 markets = 3 credits; props ~4 per game per pull.

## Hosting (Railway)

Nixpacks, `Procfile` / `railway.json`. Mount a **Volume at `/app/data`**; `app/seed.py`
copies the build-time `data_seed/` (committed parquet) into it on first boot. On a fresh
volume the scheduler runs a full refresh ~20 s after boot (builds state, ~1-2 min).

Env vars: `ODDS_API_KEY`, `REFRESH_TOKEN` (guards `POST /api/refresh`), optional
`REFRESH_HOUR` (ET, default 9), `ODDS_REFRESH_MIN` (default 120, 0 = off), `REFRESH_DAILY`
(default 1), `PROPS_REFRESH_MIN` (default 240, 0 = props off),
`PROPS_HISTORY_CREDITS` (default 0; total credits for the one-off historical prop lines pull), `DATA_DIR` (default `<repo>/data`).
