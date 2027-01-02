# Dated team Elo

Run the standalone shadow job from this checkout with the pinned loader installed.

~~~text
python elo_snapshot.py --schedule games.csv --seed seed.json --settings settings.json --season 2026 --week 16 --as-of 2026-12-24T19:00:00-05:00 --output-root shadow
~~~

Use the nflverse schedule CSV with scores and `location`. The offset-bearing cutoff must be strictly before the slate's first kickoff. Captured mode requires a `final_available_at` column with offset-bearing timestamps for known finals. A final contributes only when its kickoff and its availability both precede the cutoff. A missing timestamp excludes the final in captured mode. When supplying a corrected score, use the time that corrected score became available.

Use `--reconstructed` to substitute next Eastern midnight for missing final timestamps. The rows and manifest identify reconstruction. This proxy cannot establish when a score or later correction actually reached the source.

Supply two JSON files pinned to source commits and with offset-bearing `available_at` timestamps. Preserve the original source revisions and files when assembling these inputs.

| File | Required fields |
| --- | --- |
| Seed | `revision`, `available_at`, `season` of the previous season, and `ratings` mapping team codes to closing ratings before offseason regression. The seed must be available before both the season opener and the requested cutoff. |
| Settings | `revision`, `available_at`, `k`, `hfa` (home-field advantage), `width`, `mean`, and `revert` (offseason regression fraction). Settings must be available before the cutoff. |

The loader applies offseason regression once, then runs current-season eligible regular-season finals in kickoff order. The Elo winner baseline uses the same margin-of-victory multiplier and neutral-site handling as the team Elo runner. If either team lacks a seed, the game contributes to neither rating and the slate probability is null. `eligible_finals` counts dated finals involving each team. `applied_finals` counts those that updated its rating. `last_final_available_at` includes contributing opponent history and is null for seed-only ratings.

The CLI prints `OUTPUT_ROOT/team_elo/SEASON/WEEK/SNAPSHOT_ID`. It contains `team_elo.parquet` with one row per permanent game ID, team and UTC cutoff, and `manifest.json` with input digests, source revisions, settings, writer identity and table checksum. A retry verifies and returns the same snapshot. Changed inputs create a sibling snapshot and preserve previous bytes. For a loader source checkout, pass its full Git SHA using `--loader-revision`. A VCS-installed loader supplies its own revision.
