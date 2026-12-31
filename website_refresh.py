"""Plan and rebuild weekly website payloads only when the slate or finals change."""

import argparse
import csv
import os
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from zoneinfo import ZoneInfo

from website_cadence import cadence
from website_payloads import publish, read_json, read_optional, write_payloads

SCHEDULE = "https://github.com/nflverse/nflverse-data/releases/download/schedules/games.csv"
EASTERN = ZoneInfo("America/New_York")


def active_season(now):
    if now.month >= 9:
        return now.year
    if now.month == 1 or (now.month == 2 and now.day <= 16):
        return now.year - 1
    return None


def schedule_rows():
    with urlopen(SCHEDULE, timeout=30) as response:
        return list(csv.DictReader(response.read().decode("utf-8").splitlines()))


def kickoff(row):
    return datetime.fromisoformat(f"{row['gameday']}T{row['gametime']}").replace(tzinfo=EASTERN)


def snapshot_plan(rows, target, now, force=False, include_cadence=False):
    season = active_season(now)
    games = sorted(
        (row for row in rows if row["season"] == str(season) and row["gametime"]),
        key=kickoff,
    )
    if not games:
        return {"season": "", "week": "", "snapshot": False}
    upcoming = next((row for row in games if kickoff(row).date() >= now.date()), games[-1])
    week = int(upcoming["week"])

    def needs_scores(number, old):
        if old is None:
            return True
        old_finals = {game["id"]: game.get("score") for game in old["games"] if game["status"] == "final"}
        return any(
            old_finals.get(row["game_id"]) != {"home": int(row["home_score"]), "away": int(row["away_score"])}
            for row in games
            if row["week"] == str(number) and row["home_score"] and row["away_score"] and kickoff(row) < now
        )

    def game_file(number):
        return read_optional(target / "games" / str(season) / f"{number}.json")

    result = {"season": season, "week": week, "snapshot": force or needs_scores(week, game_file(week))}
    if include_cadence:
        this_week = [dict(row, kickoff=kickoff(row)) for row in games if row["week"] == str(week)]
        check = cadence(target, season, week, this_week, now)
        result.update(check)
        result["snapshot"] = result["snapshot"] or check["rerun"]
        if not result["snapshot"] and week > 1:
            previous = game_file(week - 1)
            path = Path(str(season), f"{week - 1}.json")
            review = read_optional(target / "reviews" / path) or {}
            state = read_optional(target / "saved" / "refresh" / path) or {}
            repair_review = previous and now.hour == 9 and state.get("review_date") != now.date().isoformat() and (
                all(game["status"] == "final" for game in previous["games"])
                and {game["id"] for game in previous["games"]} - {game["id"] for game in review.get("games", [])}
            )
            if previous and (needs_scores(week - 1, previous) or repair_review):
                result.update(week=week - 1, snapshot=True, slot="", signal="", inactives=False)
    return result


def copy_json(source, target, pattern="*.json"):
    target.mkdir(parents=True, exist_ok=True)
    for path in source.glob(pattern):
        shutil.copyfile(path, target / path.name)


def refresh(model, target, season, week, slot='', signal='', inactives=False):
    model = model.resolve()
    target = target.resolve()
    saved_dir = model / "data/matchup_projections"
    review_dir = model / "data/game_reviews"
    copy_json(target / "saved", saved_dir, f"{season}_*.json")
    review_dir.mkdir(parents=True, exist_ok=True)
    for path in (target / "reviews" / str(season)).glob("*.json"):
        shutil.copyfile(path, review_dir / f"{season}_{path.name}")
    reviews_index = target / "reviews/index.json"
    if reviews_index.exists():
        shutil.copyfile(reviews_index, review_dir / "index.json")

    def run(*args):
        subprocess.run([sys.executable, "-m", *map(str, args)], cwd=model, check=True)

    with TemporaryDirectory() as directory:
        source = Path(directory)
        index = read_optional(target / "index.json")
        previous = read_optional(target / "edge" / str(season) / f"{week}.json") or {}
        latest = read_optional(target / "edge" / str(index["season"]) / f'{index["week"]}.json') if index and index["season"] == season else {}
        prior_state = {"props": previous.get("props"),
                       "bets": (latest or {}).get("bets") or previous.get("bets"),
                       "season": previous.get("season") or (latest or {}).get("season")}
        write_payloads(source, {Path(f"{key}.json"): value for key, value in prior_state.items() if value is not None})
        print("Refresh published schedule, roster, injury, participation and ratings inputs", flush=True)
        run("webdata", "--season", season, "--week", week, "--out", source, "--refresh", "--inputs-only")
        print("Run matchup models against the refreshed inputs", flush=True)
        options = ["--pregame-inactives"] if inactives else []
        run("webdata", "--season", season, "--week", week, "--out", source, *options)
        try:
            run("props.publish", "--site", source)
        except subprocess.CalledProcessError:
            print("Player props are unavailable. Keeping any eligible saved file.", file=sys.stderr)
        run("season.project", "--season", season, "--out", source / "season.json")

        games = read_json(source / "week.json")["games"]
        completed = bool(games) and all(game["status"] == "final" for game in games)
        if completed:
            review_path = review_dir / f"{season}_{week}.json"
            archived = read_optional(review_path)
            game_ids = {g["id"] for g in games}
            if not archived or not game_ids <= {g["id"] for g in archived.get("games", [])}:
                try:
                    run("review.tables", "--season", season)
                    run("review.run", "--season", season)
                except subprocess.CalledProcessError:
                    print("Game review refresh is unavailable. Keeping saved reviews.", file=sys.stderr)
        copy_json(review_dir, source / "game_reviews", f"{season}_*.json")
        copy_json(review_dir, source / "game_reviews", "index.json")

        saved = saved_dir / f"{season}_{week:02d}.json"
        if not saved.is_file():
            raise ValueError(f"Model did not save the projection snapshot: {saved.name}")
        print("Validate and join models and page data", flush=True)
        publish(source, target)
        copy_json(saved_dir, target / "saved", saved.name)
        if slot or completed:
            state_path = Path("saved", "refresh", str(season), f"{week}.json")
            state = read_optional(target / state_path) or {}
            if slot:
                state.update(slot=slot, signal=signal)
            if completed:
                state["review_date"] = datetime.now(EASTERN).date().isoformat()
            write_payloads(target, {state_path: state})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("data/website"))
    parser.add_argument("--force", action="store_true", help="refresh the current snapshot even if the slate is unchanged")
    parser.add_argument("--model", type=Path, help="build a snapshot using this model-store checkout")
    parser.add_argument("--season", type=int)
    parser.add_argument("--week", type=int)
    parser.add_argument("--slot", default="")
    parser.add_argument("--signal", default="")
    parser.add_argument("--pregame-inactives", action="store_true")
    parser.add_argument("--include-cadence", action="store_true")
    args = parser.parse_args()
    if args.model:
        if args.season is None or args.week is None:
            parser.error("--model needs --season and --week")
        refresh(args.model, args.out, args.season, args.week, args.slot, args.signal, args.pregame_inactives)
        return

    result = snapshot_plan(schedule_rows(), args.out, datetime.now(EASTERN), args.force, args.include_cadence)
    lines = (
        f"season={result['season']}\n"
        f"week={result['week']}\n"
        f"snapshot={str(result['snapshot']).lower()}\n"
        f"slot={result.get('slot', '')}\n"
        f"signal={result.get('signal', '')}\n"
        f"inactives={str(result.get('inactives', False)).lower()}\n"
    )
    print(lines, end="")
    if os.environ.get("GITHUB_OUTPUT"):
        with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as output:
            output.write(lines)


if __name__ == "__main__":
    main()
