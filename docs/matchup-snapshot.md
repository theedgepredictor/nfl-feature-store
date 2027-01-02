# Dated matchup snapshots

Run the shadow job from the feature-store checkout with the repository's pinned loader installed.

~~~text
python matchup_snapshot.py --schedule games.csv --plays play_by_play_2026.parquet --player-stats stats_player_week_2026.parquet --season 2026 --week 16 --as-of 2026-12-24T19:00:00-05:00 --output-root shadow_matchups
~~~

Use a raw nflverse schedule CSV, play-by-play Parquet, and weekly player-stat Parquet. The cutoff must include a UTC offset and must precede or equal the first kickoff in the requested slate. Captured mode uses offset-bearing `final_available_at`, `pbp_available_at`, and `player_stats_available_at` columns supplied with the schedule. A fact contributes only when both its game final and its source were available strictly before the cutoff.

Pass `--reconstructed` for retrospective files that lack those timestamps. This mode uses next midnight in Eastern time as a proxy where a source time is missing, and marks the outputs as reconstructed. It does not establish historical availability from a mutable extract. For a loader source checkout, provide its exact SHA via `--loader-revision`. A VCS-installed loader supplies the Git SHA through its installation metadata.

The CLI prints the immutable snapshot path under `OUTPUT_ROOT/SEASON/WEEK/SNAPSHOT_ID`.

| File | Grain and contents |
| --- | --- |
| `team_matchup.parquet` | One row per permanent game ID, team, and cutoff. The schedule supplies both sides, opponent, kickoff, and the nflverse game ID. The dated features include pass and rush EPA for offense and defense, the opponent's defensive EPA, history sample counts, and the most recent contributing fact time. |
| `player_workload.parquet` | At most one row per permanent game ID, player, and cutoff. Rows follow each player's most recently observed eligible team. Attempts, carries, targets, and game counts describe prior games. They do not establish roster availability or a starting role. |
| `manifest.json` | Schema version, cutoff, availability mode, loader commit, writer hash, input file hashes, and row counts and hashes for both Parquet files. |

Rates with no eligible supporting plays are null. Both Parquet files and their manifest become visible together after validation. A retry with identical inputs checks the existing files and returns the same path. Corrected input files create a separate snapshot and preserve the earlier one. The daily feature-store jobs and existing model consumers run independently of this command.
