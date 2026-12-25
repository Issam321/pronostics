# pronostics

توقّع نتائج الماتشات — Premier League, Bundesliga, La Liga.

A single offline HTML page (`index.html`) with a Dixon-Coles rating model fitted on
results from [football-data.co.uk](https://www.football-data.co.uk/). Pick two teams and
a date, and the page shows the most likely exact scores.

## How it updates

`refresh.py` downloads the season CSVs, refits the model with the same time-decay and
ridge settings the backtest selected, and rewrites `index.html`.

A GitHub Actions workflow (`.github/workflows/refresh.yml`) runs it every day at
05:17 UTC and commits the rebuilt page, so the published site keeps up with the
results. You can also run it by hand from the Actions tab.

## Run it locally

```bash
pip install -r requirements.txt
python refresh.py            # downloads, refits, writes football-app.html
python refresh.py --out index.html
```

Options: `--no-download` to refit from the CSVs already in `./data`,
`--as-of 2026-12-20` to rebuild as of a given date.

Nothing here places bets or reads odds — it only reads results.
