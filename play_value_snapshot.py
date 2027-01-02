"""Publish a standalone shadow snapshot of dated NFL team Play Value."""

import argparse
import hashlib
from importlib.metadata import version
import json
from pathlib import Path

import pandas as pd

import matchup_snapshot as snapshot
from nfl_data_loader.workflows.components.team_play_value import PARTS, SITUATION, build_team_play_value


TABLE = "team_play_value.parquet"


def publish_play_value(*, schedule, plays, settings, baseline, season, week, as_of, output_root,
                       revision=None, reconstructed=False):
    cutoff = pd.Timestamp(as_of)
    if pd.isna(cutoff) or cutoff.tzinfo is None:
        raise ValueError("--as-of must include a UTC offset")
    cutoff = cutoff.tz_convert("UTC")
    sources = {"schedule": schedule, "plays": plays, "settings": settings, "baseline": baseline}
    hashes = {name: snapshot.file_hash(path) for name, path in sources.items()}
    parameters = json.loads(settings.read_text(encoding="utf-8"))
    if parameters["baseline"]["sha256"] != hashes["baseline"]:
        raise ValueError("Play Value baseline must match its pinned SHA-256")
    recipe = {
        "schema_version": 1,
        "season": season,
        "week": week,
        "as_of": cutoff.isoformat(),
        "reconstructed": reconstructed,
        "availability_convention": (
            "next Eastern midnight for unknown finals and PBP; trained historical settings may postdate cutoff"
            if reconstructed else "captured"
        ),
        "lightgbm_version": version("lightgbm"),
        "loader_revision": snapshot.loader_revision(revision),
        "feature_writer_sha256": hashlib.sha256(snapshot.json_bytes([
            snapshot.file_hash(Path(__file__)), snapshot.file_hash(Path(snapshot.__file__)),
        ])).hexdigest(),
        "source_sha256": hashes,
        "settings": parameters,
    }
    fingerprint = hashlib.sha256(snapshot.json_bytes(recipe)).hexdigest()
    target = output_root / "team_play_value" / str(season) / f"{week:02d}" / fingerprint
    if target.exists():
        snapshot.verify_existing(target, recipe, (TABLE,))
        return target

    from lightgbm import Booster

    model_strings = json.loads(baseline.read_text(encoding="utf-8"))
    models = {part: Booster(model_str=model_strings[part]) for part in PARTS}
    if any(model.feature_name() != SITUATION for model in models.values()):
        raise ValueError("Play Value baseline features must match the trained situation field order")
    games = pd.read_csv(schedule)
    teams = build_team_play_value(
        games, pd.read_parquet(plays), settings=parameters, models=models,
        season=season, week=week, as_of=cutoff, reconstructed=reconstructed,
    )
    if {name: snapshot.file_hash(path) for name, path in sources.items()} != hashes:
        raise ValueError("source files changed during snapshot construction")
    snapshot.validate_schedule_sides(games, teams, season, week)
    return snapshot.write_snapshot(target, recipe, {TABLE: teams})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--schedule", type=Path, required=True, help="nflverse schedule CSV")
    parser.add_argument("--plays", type=Path, required=True, help="nflverse PBP parquet for the relevant seasons")
    parser.add_argument("--settings", type=Path, required=True, help="versioned Play Value settings JSON")
    parser.add_argument("--baseline", type=Path, required=True, help="pinned situation baseline models JSON")
    parser.add_argument("--season", type=int, required=True)
    parser.add_argument("--week", type=int, required=True)
    parser.add_argument("--as-of", required=True, help="ISO-8601 cutoff with UTC offset")
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--loader-revision", dest="revision", help="exact loader Git SHA for a source checkout")
    parser.add_argument("--reconstructed", action="store_true", help="allow reconstructed source availability")
    print(publish_play_value(**vars(parser.parse_args())).resolve())


if __name__ == "__main__":
    main()
