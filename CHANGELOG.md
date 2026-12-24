# Changelog

Newest first. Add a line here whenever you finish something worth remembering.

## 2026-12-24
- Added park factors (`sportsim.mlb.parks`) from MLB Stats API home/road splits (`scrapers.mlbstats`): per outcome, up to 3 seasons, aware of venue changes and moved fences, shrunk by measured noise. `batting_ratings` / `pitching_ratings` are now park-neutral.

## 2026-12-20
- Added outcome ratings (`sportsim.mlb.ratings`): per-plate-appearance chances of SO, BB, HBP, 1B, 2B, 3B, HR and in-play out for every batter and pitcher, regressed toward league average with per-outcome stabilization points. Writes `league_rates`, `batting_ratings`, `pitching_ratings`; runs automatically at the end of `db build`. See docs/DATABASE.md.

## 2026-11-23
- Added SQLite database (`sportsim.mlb.db`): loads scraped CSVs into `data/sportsim.db`, combines traded players into season totals with recomputed rate stats, extracts bats/throws, CLI for build / tables / query. See docs/DATABASE.md.
- Project set up: package layout, docs, tests, GitHub Actions.
- Added Baseball-Reference scraper (`sportsim.mlb.scrapers.bref`): team batting/pitching, player batting/pitching, optional 40-man rosters. Rate-limited to 15 requests/min with a local page cache.
