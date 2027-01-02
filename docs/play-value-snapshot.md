# Dated team Play Value

Install the pinned loader from `requirements.txt` and install `lightgbm==4.6.0` for the shadow job.

~~~text
python play_value_snapshot.py --schedule games.csv --plays plays.parquet --settings settings.json --baseline baseline.json --season 2026 --week 17 --as-of 2027-01-01T01:14:59Z --output-root shadow
~~~

Supply the nflverse schedule and one PBP parquet with the fields in the loader's `PLAY_FIELDS` plus `season`, `week` and `home_team`. Include the target season and the previous three seasons. The last two seasons and the target season supply ratings. The third prior season supplies the kick reference for the oldest rated season. Historical playoffs can contribute. The target slate contains the same regular-season sides and permanent IDs as the Elo snapshot. Its earliest kickoff must follow the requested offset-bearing cutoff.

The rating uses eligible earlier weeks, the model store's situational play scoring, opponent and home-field adjustment, and kick value relative to the usual kick from its spot. Both final scores, kickoff, `final_available_at` and `pbp_available_at` come from the dated schedule input. Only facts with kickoff and both availability timestamps before the cutoff contribute. Each timestamp must describe the exact values being supplied, including corrections. Capture timestamps carry a UTC offset. Missing timestamps exclude their facts in captured mode. Captured mode rejects a snapshot when the schedule declares PBP available for a game the play file omits. Use `--reconstructed` to proxy missing timestamps with next Eastern midnight. The reconstruction flag also permits a later settings or fit publication timestamp when its training cutoff still precedes the replay cutoff. It is a historical reconstruction and cannot verify original source availability.

Supply these versioned inputs.

| Input | Fields |
| --- | --- |
| Settings | `revision`, `available_at`, `half`, `summer`, `lam` and `lam_kick`. |
| Settings `weights` | `revision`, `available_at`, `training_cutoff` and the named `play` and `kick` coefficient maps. Use the early-fit weights and its documented decay and regularization settings from the reference model for historical comparison. If those settings are fitted, include their training cutoff in the weights provenance. |
| Settings `baseline` | `revision`, `available_at`, `training_cutoff` and the baseline JSON's `sha256`. |
| Baseline JSON | A map of scored part name to fitted LightGBM model text, such as the contents of the existing `average_<part>.txt` files. |

Revisions are full Git commit IDs or SHA-256 digests. Both fit training cutoffs must precede their recorded availability and the snapshot cutoff. Captured publication requires all three availability timestamps to precede the snapshot cutoff. Preserve the provenance of the original fits and the supplied settings.

The CLI writes `OUTPUT_ROOT/team_play_value/SEASON/WEEK/SNAPSHOT_ID`. The manifest identifies the loader, writer, LightGBM version, source hashes and settings. A retry verifies and returns the same snapshot. A changed input produces a sibling. Pass the exact `--loader-revision` for a loader source checkout.

Ratings use the model-store Play Value percent scale relative to the league average. A stored 10 means +10 percentage points on that scale. Positive offense and special teams values are better. Positive defense values mean the unit allowed more value. Total subtracts defense. The table contains offense and defense ratings for all scrimmage plays, passes and runs, a special teams rating, and the total. A component with zero directly observed plays is null, and total requires all three units. Each component carries observed play and game counts. For each history window, `eligible_finals` is the denominator: it includes every final available before the cutoff, regardless of PBP. Two subsets explain gaps in that denominator. `finals_without_dated_pbp` counts those finals whose PBP timing is missing or late for the chosen availability mode. `dated_pbp_games_without_plays` counts those finals with eligible PBP timing whose games have no play rows in the file. For example, 10 eligible finals with 2 missing or late PBP times and 1 absent dated game leave 7 finals with play rows. Counts use the `rating_` prefix for the three rating seasons and `kick_reference_` for the extra kick-reference season. `last_play_value_available_at` records the latest eligible fact used by the fit or kick reference across the league. Shared fitting and centering allow other teams' plays to affect the rating.
