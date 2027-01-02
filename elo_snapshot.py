"""Publish a standalone shadow snapshot of dated NFL team Elo."""

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

import matchup_snapshot as snapshot
from nfl_data_loader.workflows.components.team_elo import build_team_elo


TABLE = "team_elo.parquet"


def publish_elo(*, schedule, seed, settings, season, week, as_of, output_root, revision=None, reconstructed=False):
    cutoff = pd.Timestamp(as_of)
    if pd.isna(cutoff) or cutoff.tzinfo is None:
        raise ValueError("--as-of must include a UTC offset")
    cutoff = cutoff.tz_convert("UTC")
    sources = {"schedule": schedule, "seed": seed, "settings": settings}
    hashes = {name: snapshot.file_hash(path) for name, path in sources.items()}
    seed_info = json.loads(seed.read_text(encoding="utf-8"))
    settings_info = json.loads(settings.read_text(encoding="utf-8"))
    recipe = {
        "schema_version": 1,
        "season": season,
        "week": week,
        "as_of": cutoff.isoformat(),
        "reconstructed": reconstructed,
        "availability_convention": "next Eastern midnight for unknown finals" if reconstructed else "captured",
        "loader_revision": snapshot.loader_revision(revision),
        "feature_writer_sha256": hashlib.sha256(snapshot.json_bytes([
            snapshot.file_hash(Path(__file__)), snapshot.file_hash(Path(snapshot.__file__)),
        ])).hexdigest(),
        "source_sha256": hashes,
        "seed_revision": seed_info["revision"],
        "seed_available_at": seed_info["available_at"],
        "settings_revision": settings_info["revision"],
        "settings_available_at": settings_info["available_at"],
        "settings": {name: settings_info[name] for name in ("k", "hfa", "width", "mean", "revert")},
    }
    fingerprint = hashlib.sha256(snapshot.json_bytes(recipe)).hexdigest()
    target = output_root / "team_elo" / str(season) / f"{week:02d}" / fingerprint
    if target.exists():
        snapshot.verify_existing(target, recipe, (TABLE,))
        return target

    games = pd.read_csv(schedule)
    teams = build_team_elo(games, seed=seed_info, settings=settings_info, season=season, week=week,
                           as_of=cutoff, reconstructed=reconstructed)
    if {name: snapshot.file_hash(path) for name, path in sources.items()} != hashes:
        raise ValueError("source files changed during snapshot construction")
    snapshot.validate_schedule_sides(games, teams, season, week)
    return snapshot.write_snapshot(target, recipe, {TABLE: teams})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--schedule", type=Path, required=True, help="nflverse schedule CSV")
    parser.add_argument("--seed", type=Path, required=True, help="dated prior-season closing ratings JSON")
    parser.add_argument("--settings", type=Path, required=True, help="dated Elo parameters JSON")
    parser.add_argument("--season", type=int, required=True)
    parser.add_argument("--week", type=int, required=True)
    parser.add_argument("--as-of", required=True, help="ISO-8601 cutoff with UTC offset")
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--loader-revision", dest="revision", help="exact loader Git SHA for a source checkout")
    parser.add_argument("--reconstructed", action="store_true", help="allow reconstructed final availability")
    print(publish_elo(**vars(parser.parse_args())).resolve())


if __name__ == "__main__":
    main()
