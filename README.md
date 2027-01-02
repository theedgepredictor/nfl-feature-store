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

The [dated matchup snapshot CLI](docs/matchup-snapshot.md) publishes team and observed player workload inputs alongside the scheduled feature stores. The [dated team Elo CLI](docs/elo-snapshot.md) publishes a separate pregame winner baseline. The [dated team Play Value CLI](docs/play-value-snapshot.md) publishes a team rating candidate in shadow.

## Schedule

[`feature_store_data_trigger.yaml`](.github/workflows/feature_store_data_trigger.yaml) runs daily at 10:00 UTC (and on demand), then commits and pushes the data to `main`.

## Related repos

[nfl-model-store](https://github.com/theedgepredictor/nfl-model-store) reads the regular season game files from this repo's `main` branch.
