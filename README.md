# NBA Engine

Daily NBA spread and total projections from **squad talent**, **position-vs-position
matchups** and **playing style**, compared against live market lines (The Odds API), with a
walk-forward backtest and a live record. Flask web app, built for Railway.

## Pages

| Page | What it shows |
|------|---------------|
| Slate | Every game today: projected score, fair line, market line, edge, lean, and how edges that size did in the backtest |
| Matchup | Projected score and win probability, model vs market, starting lineups (ESPN active lists), where the margin comes from, guards/wings/bigs, four-factor style matchup, projected box score for every player, last-10 form with ATS/O-U, head-to-head, actual box scores (final / last meeting), rotations and injuries |
| Teams | Adjusted ratings, pace, squad talent by unit, style profile |
| Backtest | Out-of-sample MAE / correlation vs the market, ATS and O/U by edge size, by season |
| Record | Every board frozen at tip and graded on the final |
| Refresh | Run a full or light refresh (needs `REFRESH_TOKEN`) |

## Deploy on Railway

1. New project → Deploy from GitHub repo → `nba-engine`.
2. Add a **Volume** mounted at `/app/data`.
3. Variables: `ODDS_API_KEY`, `REFRESH_TOKEN` (any long random string). Optional:
   `REFRESH_HOUR` (ET, default 9), `ODDS_REFRESH_MIN` (default 120; each refresh = 3 credits), `LINEUP_REFRESH_MIN` (default 10; free ESPN lineup checks in the 90 min before a tip).
4. Deploy. The first boot seeds history from the repo and builds the model (1-2 minutes);
   after that it refreshes itself every morning and pulls odds through the day.

## Run locally

```bash
pip install -r requirements.txt
python -m nba.pipeline            # fetch new games, rebuild, backtest, today's board
NBA_NO_SCHEDULER=1 python -m app.server
```

See [CLAUDE.md](CLAUDE.md) for the model, the spread convention and the gotchas.

Predictions are for research. The backtest shows the market has been the better predictor;
nothing here is a guarantee of profit.
