"""Index and publish page payloads from a validated model-store website export."""

import argparse
import json
import os
import re
from pathlib import Path
from tempfile import TemporaryDirectory


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_optional(path):
    return read_json(path) if path.exists() else None


def week_key(payload):
    season, week = payload["season"], payload["week"]
    if type(season) is not int or type(week) is not int or season < 1999 or not 1 <= week <= 25:
        raise ValueError(f"Invalid NFL season/week: {season}/{week}")
    return season, week


def website_payloads(source):
    games = read_json(source / "week.json")
    season, week = week_key(games)
    game_ids = [game["id"] for game in games["games"]]
    if not game_ids or len(set(game_ids)) != len(game_ids):
        raise ValueError("The week must have unique games")
    teams = {}
    for path in sorted((source / "teams").glob("*.json")):
        team = read_json(path)
        code = team["code"]
        if path.stem != code or week_key(team) != (season, week) or code in teams:
            raise ValueError(f"Team file does not match the week: {path.name}")
        teams[code] = team
    required = {game[side]["code"] for game in games["games"] for side in ("home", "away")}
    if not required <= teams.keys():
        raise ValueError(f"Missing team payloads: {sorted(required - teams.keys())}")

    edge = {key: read_optional(source / f"{key}.json") for key in ("props", "bets", "metrics", "season")}
    if edge["props"] is not None and week_key(edge["props"]) != (season, week):
        edge["props"] = None
    for name in ("bets", "season"):
        if edge[name] is not None and edge[name].get("season") != season:
            edge[name] = None
    relative = Path(str(season), f"{week}.json")
    output = {
        Path("games") / relative: games,
        Path("teams") / relative: {"teams": teams},
        Path("edge") / relative: edge,
    }
    reviews = source / "game_reviews"
    for path in sorted(reviews.glob("*.json")):
        if path.name == "index.json":
            output[Path("reviews/index.json")] = read_json(path)
        elif re.fullmatch(r"\d{4}_\d{1,2}", path.stem):
            review = read_json(path)
            review_season, review_week = week_key(review)
            if tuple(map(int, path.stem.split("_"))) != (review_season, review_week):
                raise ValueError(f"Review file does not match the week: {path.name}")
            output[Path("reviews", str(review_season), f"{review_week}.json")] = review
    return (season, week), output


def write_payloads(target, payloads):
    target.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as staging:
        staging = Path(staging)
        changed = []
        for relative, payload in payloads.items():
            encoded = json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n"
            current = target / relative
            if current.exists() and current.read_text(encoding="utf-8") == encoded:
                continue
            path = staging / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(encoded, encoding="utf-8", newline="\n")
            changed.append(relative)
        for relative in changed:
            current = target / relative
            current.parent.mkdir(parents=True, exist_ok=True)
            os.replace(staging / relative, current)
    return changed


def publish(source, target):
    key, payloads = website_payloads(source)
    old = read_optional(target / "index.json")
    indexed = {(row["season"], row["week"]): row for row in old["weeks"]} if old else {}
    relative = Path(str(key[0]), f"{key[1]}.json")
    games = payloads[Path("games") / relative]
    indexed[key] = {"season": key[0], "week": key[1], "revision": games.get("made")}
    weeks = [indexed[entry] for entry in sorted(indexed, reverse=True)]
    payloads[Path("index.json")] = {"season": weeks[0]["season"], "week": weeks[0]["week"], "weeks": weeks}
    for path, review in payloads.items():
        if path.parts[0] != "reviews" or "games" not in review:
            continue
        previous = read_optional(target / path) or {}
        verified = {game["id"]: game for game in previous.get("games", []) if game.get("publication_verified") is True}
        for game in review["games"]:
            confirmed = verified.get(game["id"])
            if confirmed and all(game.get(field) == confirmed.get(field) for field in ("source", "made", "projected")):
                game["publication_verified"] = True
                game["publication_evidence"] = confirmed.get("publication_evidence")
    return write_payloads(target, payloads)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="flat model website export (week.json and teams/)")
    parser.add_argument("--out", type=Path, default=Path("data/website"))
    args = parser.parse_args()
    for path in publish(args.source, args.out):
        print(path.as_posix())


if __name__ == "__main__":
    main()
