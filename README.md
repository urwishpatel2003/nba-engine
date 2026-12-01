# NBA Engine

Daily NBA spread and total projections from **squad talent**, **position-vs-position
matchups** and **playing style**, compared against live market lines (The Odds API), with a
walk-forward backtest and a live record. Flask web app, built for Railway.

## Pages

| Page | What it shows |
|------|---------------|
| Slate | Every game today: projected score, fair line, market line, edge, lean, and how edges that size did in the backtest |
| Matchup | Where the margin comes from (talent, injuries, guards/wings/bigs, style, ratings, rest, home court), unit-vs-unit projections, four-factor style matchup, rotations with injury status |
| Teams | Adjusted ratings, pace, squad talent by unit, style profile |
| Backtest | Out-of-sample MAE / correlation vs the market, ATS and O/U by edge size, by season |
| Record | Every board frozen at tip and graded on the final |
| Refresh | Run a full or light refresh (needs `REFRESH_TOKEN`) |

## Deploy on Railway

1. New project → Deploy from GitHub repo → `nba-engine`.
2. Add a **Volume** mounted at `/app/data`.
3. Variables: `ODDS_API_KEY`, `REFRESH_TOKEN` (any long random string). Optional:
   `REFRESH_HOUR` (ET, default 9), `ODDS_REFRESH_MIN` (default 120; each refresh = 3 credits).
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
