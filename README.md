# nfl-feature-store

[![Feature Store Data trigger](https://github.com/theedgepredictor/nfl-feature-store/actions/workflows/feature_store_data_trigger.yaml/badge.svg)](https://github.com/theedgepredictor/nfl-feature-store/actions/workflows/feature_store_data_trigger.yaml)

ETL that builds NFL feature stores (parquet) for downstream models.

## Data

Sources are fetched through [nfl-data-loader](https://github.com/theedgepredictor/nfl-data-loader), pinned by commit in `requirements.txt`.

| Path under `data/` | One row per | Seasons | Written by the runner |
| --- | --- | --- | --- |
| `feature_store/event/regular_season_game/<season>.parquet` | regular season game | 2002-2025 | yes, current season |
| `feature_store/player/fantasy/<season>.parquet` | player and week | 2019-2025 | yes, current season |
| `feature_store/player/off/regular_season_game/<season>.parquet` | offensive player and week | 2002-2025 | no |
| `pump/player/game/<season>.parquet` | player and game stats | 2002-2024 | no |

Seasons are those in the repo; the current season appears once it has a finished game.

### Key columns

| Store | Keys | Contents |
| --- | --- | --- |
| Regular season game | `season`, `week`, `home_team`, `away_team` | `actual_*` results, `spread_line`, `total_line`, moneylines, rest, Elo, rolling spread and under cover, `home_` / `away_` team features ending `_offense` / `_defense`, penalties, ranks |
| Fantasy | `season`, `week`, `espn_id` | ESPN ownership and `projected_*` stats, projection low and high scores, breakout and bust likelihoods, expert consensus rank |
| Off player | `player_id`, `season`, `week` | `season_avg_*`, `form_*`, `last_*` stats |

Column meanings: [data/data_dictionaries/](data/data_dictionaries). Some of them describe tables this repo no longer builds.

Upcoming games with a betting line are included, carrying each team's latest features and empty results.

## Run

```
pip install -r requirements.txt
python feature_store_runner.py
python -m unittest tests.test_runner
```

No environment variables are needed.

The runner loads last season and this one, and writes only this one. It stops without writing when last season's file is missing or a check fails: blank or repeated keys, columns that differ from last season, a finished game missing or with the wrong score, or fantasy missing a finished week. With no finished game yet, it writes nothing. For finished games more than 2 days old, a team feature that was complete last season fails on any blank. A feature with gaps last season fails only if blank across all those games. In newer games, blanks in previously complete features are reported but allowed.

## Schedule

[`feature_store_data_trigger.yaml`](.github/workflows/feature_store_data_trigger.yaml) runs daily at 10:00 UTC (and on demand), then commits and pushes the data to `main`.

## Related repos

[nfl-model-store](https://github.com/theedgepredictor/nfl-model-store) reads the regular season game files from this repo's `main` branch.

## Website data

The [website](https://github.com/theedgepredictor/theedgepredictor.github.io) reads these public files at runtime. The [model store](https://github.com/theedgepredictor/nfl-model-store) produces the underlying NFL page data.

| Path under `data/website/` | Contents |
| --- | --- |
| `index.json` | Latest season and week and the complete weekly snapshots available to the site |
| `games/<season>/<week>.json` | Weekly slate with matchup projections and results |
| `teams/<season>/<week>.json` | Team pages keyed by team code under `teams` |
| `edge/<season>/<week>.json` | Player lines, bets, metrics, and season simulation for the page snapshot |
| `live/<season>/<week>.json` | Current-week odds, injuries and weather with observation times |
| `reviews/index.json`, `reviews/<season>/<week>.json` | Game review index and weekly reviews |
| `saved/<season>_<week>.json` | Forecast snapshots carried forward when rebuilding website data |

The [data workflow](.github/workflows/website_data.yml) publishes the small live payload hourly in season. Each observation carries its time. A source outage keeps the last available value and its observation time.

`website_refresh.py` is the runner for a full refresh. It refreshes the model's published inputs, runs the matchup and season models, joins player props and available reviews, then validates and publishes the week. New weeks and corrected finals trigger a full refresh. The workflow also checks the forecast inputs at these Eastern time windows:

| Day | Projection checks |
| --- | --- |
| No games | 8 a.m. and 6 p.m. |
| Night games only | 8 a.m., noon and about 60 minutes before kickoff |
| Day games | 8 a.m. and about 60 minutes before each kickoff window |

Changes in matched injury reports or weather trigger a run at the regular checks. The kickoff checks also refresh the model with current roster inactives for unstarted games in their window. ESPN news can trigger a check. The model reads its dated injury, roster and weather sources to decide what goes into a prediction. Schedules and results can arrive late, and GitHub schedules may be delayed. Saved projections are kept once their game starts.

The initial full snapshots come from the former website archive for 2026 Weeks 16 and 17. Reviews for earlier weeks are available independently. Only full snapshots appear in the week picker.

To package an existing model-store website export locally, run `python website_payloads.py <export-dir> --out <target-dir>`. The export directory contains `week.json` and `teams/`. Run `python -m unittest discover -s tests` for offline tests.
