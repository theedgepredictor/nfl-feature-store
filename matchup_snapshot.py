"""Build an immutable matchup snapshot beside the scheduled feature stores."""

import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import pandas as pd

from nfl_data_loader.api.sources.events.games.games import edge_game_ids, schedule_kickoff
from nfl_data_loader.utils.formatters.reformat_team_name import team_id_repl


SCHEMA_VERSION = 1
FILES = ("team_matchup.parquet", "player_workload.parquet")
GAME_COLUMNS = ["edge_game_id", "game_id", "season", "week", "kickoff", "team", "opponent"]


def file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def json_bytes(value):
    return (json.dumps(value, indent=2, sort_keys=True) + "\n").encode("utf-8")


def loader_revision(explicit):
    if explicit is None:
        direct_url = importlib.metadata.distribution("nfl-data-loader").read_text("direct_url.json")
        revision_info = json.loads(direct_url or "{}")
        explicit = revision_info.get("vcs_info", {}).get("commit_id", "")
    if not re.fullmatch(r"[0-9a-f]{40}", explicit):
        raise ValueError("provide --loader-revision with the exact 40-character loader commit")
    return explicit


def validate_schedule_sides(schedule, teams, season, week):
    slate = schedule.loc[schedule.game_type.eq("REG") & schedule.season.eq(season) & schedule.week.eq(week)]
    slate = team_id_repl(slate.copy())
    slate = slate.assign(edge_game_id=edge_game_ids(slate), kickoff=schedule_kickoff(slate))
    expected_sides = pd.concat(
        [
            slate.rename(columns={f"{side}_team": "team", f"{other}_team": "opponent"})[GAME_COLUMNS]
            .assign(is_home=side == "home")
            for side, other in (("home", "away"), ("away", "home"))
        ],
        ignore_index=True,
    )
    comparisons = [*GAME_COLUMNS, "is_home"]
    actual_sides = teams[comparisons]
    if (
        expected_sides.empty
        or expected_sides.isna().any().any()
        or actual_sides.isna().any().any()
        or teams.duplicated(["edge_game_id", "team"]).any()
        or len(actual_sides) != len(expected_sides)
        or len(expected_sides.merge(actual_sides, on=comparisons, validate="one_to_one")) != len(expected_sides)
    ):
        raise ValueError("team rows must match both schedule sides exactly")


def validate_snapshot(schedule, teams, players, season, week, cutoff, reconstructed):
    validate_schedule_sides(schedule, teams, season, week)
    if (
        players[[*GAME_COLUMNS, "player_id", "history_games"]].isna().any().any()
        or players.duplicated(["edge_game_id", "player_id"]).any()
        or players.player_id.astype("string").str.strip().eq("").any()
        or not (players.history_games.gt(0) & players.history_games.mod(1).eq(0)).all()
        or len(players[GAME_COLUMNS].merge(teams[GAME_COLUMNS], on=GAME_COLUMNS, validate="many_to_one")) != len(players)
    ):
        raise ValueError("workload rows must be unique and belong to a matchup side")
    mode = "reconstructed" if reconstructed else "captured"
    histories = (
        (teams, "last_pbp_available_at"),
        (players, "last_player_stats_available_at"),
    )
    for frame, last_fact in histories:
        if frame["as_of"].isna().any() or not frame["as_of"].eq(cutoff).all() or not frame.kickoff.ge(cutoff).all():
            raise ValueError("snapshot rows must agree on the pregame cutoff")
        if (
            not frame.availability_mode.eq(mode).fillna(False).all()
            or not frame[last_fact].dropna().lt(cutoff).all()
        ):
            raise ValueError("snapshot history must match its availability mode and precede the cutoff")
    if players.last_player_stats_available_at.isna().any():
        raise ValueError("player workload requires dated history")


def verify_existing(path, recipe, names=FILES):
    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    if manifest["recipe"] != recipe or set(manifest["tables"]) != set(names):
        raise ValueError(f"existing snapshot manifest differs: {path}")
    for name in names:
        if file_hash(path / name) != manifest["tables"][name]["sha256"]:
            raise ValueError(f"existing snapshot failed its checksum: {path / name}")


def publish_snapshot(*, schedule, plays, player_stats, season, week, as_of, output_root,
                     revision, reconstructed=False):
    """Publish both tables together or return the existing verified snapshot."""
    cutoff = pd.Timestamp(as_of)
    if pd.isna(cutoff) or cutoff.tzinfo is None:
        raise ValueError("--as-of must include a UTC offset")
    cutoff = cutoff.tz_convert("UTC")
    sources = {"schedule": schedule, "plays": plays, "player_stats": player_stats}
    hashes = {name: file_hash(path) for name, path in sources.items()}
    recipe = {
        "schema_version": SCHEMA_VERSION,
        "season": season,
        "week": week,
        "as_of": cutoff.isoformat(),
        "reconstructed": reconstructed,
        "loader_revision": loader_revision(revision),
        "feature_writer_sha256": file_hash(Path(__file__)),
        "source_sha256": hashes,
    }
    snapshot_id = hashlib.sha256(json_bytes(recipe)).hexdigest()
    target = output_root / str(season) / f"{week:02d}" / snapshot_id
    if target.exists():
        verify_existing(target, recipe)
        return target

    from nfl_data_loader.workflows.components.matchup import build_matchup

    games = pd.read_csv(schedule)
    team_rows, player_rows = build_matchup(
        games, pd.read_parquet(plays), pd.read_parquet(player_stats),
        season=season, week=week, as_of=cutoff, reconstructed=reconstructed,
    )
    if {name: file_hash(path) for name, path in sources.items()} != hashes:
        raise ValueError("source files changed during snapshot construction")
    validate_snapshot(games, team_rows, player_rows, season, week, cutoff, reconstructed)

    return write_snapshot(target, recipe, dict(zip(FILES, (team_rows, player_rows))))


def write_snapshot(target, recipe, frames):
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".snapshot-", dir=target.parent) as tmp:
        stage = Path(tmp) / target.name
        stage.mkdir()
        tables = {}
        for name, frame in frames.items():
            artifact = stage / name
            frame.to_parquet(artifact, index=False)
            tables[name] = {"rows": len(frame), "sha256": file_hash(artifact)}
        (stage / "manifest.json").write_bytes(json_bytes({"recipe": recipe, "tables": tables}))
        try:
            stage.rename(target)
        except OSError:
            if not target.exists():
                raise
            verify_existing(target, recipe, frames)
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--schedule", type=Path, required=True, help="nflverse schedule CSV")
    parser.add_argument("--plays", type=Path, required=True, help="nflverse play-by-play parquet")
    parser.add_argument("--player-stats", type=Path, required=True, help="nflverse weekly player-stat parquet")
    parser.add_argument("--season", type=int, required=True)
    parser.add_argument("--week", type=int, required=True)
    parser.add_argument("--as-of", required=True, help="ISO-8601 cutoff with UTC offset")
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--loader-revision", dest="revision", help="loader Git commit for a source checkout")
    parser.add_argument("--reconstructed", action="store_true", help="allow reconstructed fact availability")
    print(publish_snapshot(**vars(parser.parse_args())).resolve())


if __name__ == "__main__":
    main()
