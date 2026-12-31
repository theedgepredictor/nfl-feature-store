"""Refresh the current week's display-only market, weather and injury data."""

import argparse
import csv
import json
import math
import re
import sys
import unicodedata
from collections import defaultdict
from copy import deepcopy
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import urlencode, urlsplit
from urllib.request import Request, urlopen
from zoneinfo import ZoneInfo

from website_payloads import read_json, read_optional, week_key, write_payloads


SCHEDULE = "https://raw.githubusercontent.com/nflverse/nfldata/master/data/games.csv"
ESPN = "https://site.api.espn.com/apis/site/v2/sports/football/nfl/"
WEATHER = "https://api.open-meteo.com/v1/forecast"
TEAM_CODES = {"LAR": "LA", "WSH": "WAS", "JAC": "JAX"}
KNOWN_INJURIES = {"doubtful", "injured reserve", "out", "probable", "questionable", "suspension"}
WEATHER_FIELDS = {
    "temp": "temperature_2m", "wind": "wind_speed_10m", "rain": "rain", "snow": "snowfall",
}


def fetch_text(url):
    request = Request(url, headers={"User-Agent": "EdgePredictorWebData/1.0"})
    with urlopen(request, timeout=25) as response:
        return response.read().decode("utf-8")


def request_source(url, decode, fetch, clock):
    try:
        result = decode(fetch(url))
    except (OSError, ValueError) as error:
        print(f"{urlsplit(url).hostname}: {error}", file=sys.stderr)
        return None, None
    return result, clock()


def number(value):
    if isinstance(value, bool):
        return None
    try:
        value = float(value)
    except (ValueError, TypeError):
        return None
    return value if math.isfinite(value) else None


def stamp(value, eastern=False):
    try:
        date = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except (AttributeError, TypeError, ValueError):
        return None
    if date.tzinfo is None:
        if not eastern:
            return None
        date = date.replace(tzinfo=ZoneInfo("America/New_York"))
    return date.astimezone(timezone.utc)


def team_code(value):
    return TEAM_CODES.get(value, value)


def only_unique(pairs):
    values = defaultdict(list)
    for key, value in pairs:
        if value not in values[key]:
            values[key].append(value)
    return {key: group[0] for key, group in values.items() if len(group) == 1}


def game_schedule(rows, season, week):
    return only_unique(
        (row["game_id"], row)
        for row in rows or []
        if row.get("game_id") and row.get("season") == str(season) and row.get("week") == str(week)
    )


def schedule_kickoff(row):
    return stamp(f'{row.get("gameday", "")}T{row.get("gametime", "")}', eastern=True)


def scoreboard_events(payload, season):
    return only_unique(
        (str(event["id"]), event)
        for event in (payload or {}).get("events", [])
        if event.get("id") and event.get("season", {}).get("year") == season
    ) if isinstance(payload, dict) else {}


def match_scoreboard(game, row, kickoff, events):
    match = []
    for event_id, event in events.items():
        if row.get("espn") and row["espn"] != event_id:
            continue
        date = stamp(event.get("date"))
        if date is None or date != kickoff:
            continue
        for contest in event.get("competitions", []):
            teams = {
                side.get("homeAway"): team_code(side.get("team", {}).get("abbreviation"))
                for side in contest.get("competitors", [])
            }
            if all(teams.get(side) == game[side]["code"] for side in ("home", "away")):
                match.append(contest)
    return match[0] if len(match) == 1 else None


def market_fields(contest, row):
    if contest is not None:
        odds = contest.get("odds") or []
        if odds:
            best = odds[0]
            spread = number(best.get("spread"))
            moneyline = best.get("moneyline") or {}
            fields = {
                "spread_home": -spread if spread is not None else None,
                "total": number(best.get("overUnder")),
                "home_moneyline": number(((moneyline.get("home") or {}).get("close") or {}).get("odds")),
                "away_moneyline": number(((moneyline.get("away") or {}).get("close") or {}).get("odds")),
            }
            book = (best.get("provider") or {}).get("name")
            if any(value is not None for value in fields.values()):
                return fields, f"ESPN ({book})" if book else "ESPN"
    fields = {
        "spread_home": number(row.get("spread_line")), "total": number(row.get("total_line")),
        "home_moneyline": number(row.get("home_moneyline")), "away_moneyline": number(row.get("away_moneyline")),
    }
    return (fields, "nflverse") if any(value is not None for value in fields.values()) else (None, None)


def forecasts(requests, fetch, clock):
    if not requests:
        return {}, None
    locations = list(dict.fromkeys(coords for _, _, coords in requests))
    params = {
        "latitude": ",".join(str(lat) for lat, _ in locations),
        "longitude": ",".join(str(lon) for _, lon in locations),
        "hourly": ",".join(WEATHER_FIELDS.values()),
        "temperature_unit": "fahrenheit", "wind_speed_unit": "mph",
        "forecast_days": 9, "timezone": "GMT",
    }
    result, observed = request_source(f"{WEATHER}?{urlencode(params)}", json.loads, fetch, clock)
    locations_data = result if isinstance(result, list) else [result]
    if len(locations_data) != len(locations):
        return {}, None
    by_location = dict(zip(locations, locations_data))
    output = {}
    for game_id, kickoff, coords in requests:
        location = by_location[coords]
        if not isinstance(location, dict) or kickoff <= observed:
            continue
        hourly = location.get("hourly", {})
        times = hourly.get("time", [])
        hour = kickoff.replace(minute=0, second=0, microsecond=0).strftime("%Y-%m-%dT%H:%M")
        if hour in times:
            index = times.index(hour)
            values = {}
            for field, key in WEATHER_FIELDS.items():
                series = hourly.get(key) or []
                values[field] = number(series[index]) if index < len(series) else None
            if any(value is not None for value in values.values()):
                output[game_id] = {"indoor": False, **values}
    return output, observed


def tagged(fields, source, observed, previous=None):
    if fields is None or observed is None:
        return previous
    # Keep the previous record intact if the new capture drops any known field.
    if previous and any(value is None and previous.get(key) is not None for key, value in fields.items()):
        return previous
    return {**fields, "source": source, "observed_at": observed.isoformat()}


def game_overlays(base, previous, schedule, schedule_at, events, scoreboard_at, coords, fetch, clock):
    games = {}
    pending = []
    fallback_weathers = {}
    for game in base:
        game_id = game["id"]
        old = previous.get(game_id, {})
        if old:
            games[game_id] = deepcopy(old)
        row = schedule.get(game_id, {})
        if row and any(row.get(f"{side}_team") != game[side]["code"] for side in ("home", "away")):
            row = {}
        kickoff = schedule_kickoff(row) or stamp(game.get("kickoff"), eastern=True)
        if (game.get("started") or game.get("status") in {"live", "final"} or row.get("result")
                or kickoff is None or kickoff <= clock()):
            continue
        contest = match_scoreboard(game, row, kickoff, events)
        if contest is not None and contest.get("status", {}).get("type", {}).get("state") != "pre":
            continue
        fields, source = market_fields(contest, row)
        market = old.get("market")
        if source != "nflverse" or market is None or market.get("source") == "nflverse":
            market = tagged(fields, source, schedule_at if source == "nflverse" else scoreboard_at, market)
        if market is not None:
            games.setdefault(game_id, {})["market"] = market
        roof = row.get("roof")
        if roof in {"dome", "closed"}:
            fields = {"indoor": True, "temp": None, "wind": None, "rain": None, "snow": None}
            games.setdefault(game_id, {})["weather"] = tagged(fields, "nflverse", schedule_at)
        elif roof in {"outdoors", "open"}:
            if row.get("stadium_id") in coords and kickoff <= clock() + timedelta(days=8):
                pending.append((game_id, kickoff, coords[row["stadium_id"]]))
            fallback = {"indoor": False, "temp": number(row.get("temp")), "wind": number(row.get("wind")),
                        "rain": None, "snow": None}
            if old.get("weather", {}).get("indoor") or any(fallback[key] is not None for key in ("temp", "wind")):
                fallback_weathers[game_id] = tagged(fallback, "nflverse", schedule_at)
    weather, observed = forecasts(pending, fetch, clock)
    for game_id in set(fallback_weathers) | set(weather):
        overlay = games.setdefault(game_id, {})
        old = overlay.get("weather")
        if old and old.get("indoor"):
            old = None
        overlay["weather"] = tagged(weather.get(game_id), "Open-Meteo", observed, old) or fallback_weathers.get(game_id)
    return games


def name_key(name):
    normalized = unicodedata.normalize("NFKD", name or "").casefold()
    return "".join(letter for letter in normalized if letter.isalnum())


def athlete_id(athlete):
    ids = {
        match.group(1)
        for link in athlete.get("links", [])
        if "playercard" in link.get("rel", [])
        if urlsplit(link.get("href", "")).hostname in {"espn.com", "www.espn.com"}
        if (match := re.search(r"/nfl/player/_/id/(\d+)(?:/|$)", urlsplit(link["href"]).path))
    }
    if athlete.get("id") is not None:
        ids.add(str(athlete["id"]))
    return next(iter(ids)) if len(ids) == 1 and all(value.isdigit() for value in ids) else None


def roster_lookup(teams):
    names, ids, active_teams = [], [], defaultdict(set)
    for code, team in teams.items():
        players = {p["id"]: p for section in ("reserve", "lineup_players", "players")
                   for p in team.get(section, []) if p.get("id")}
        for player in players.values():
            active_teams[player["id"]].add(code)
            if player.get("name"):
                names.append(((code, name_key(player["name"])), player))
            if player.get("espn_id"):
                ids.append((str(player["espn_id"]), (code, player)))
    mapped = dict.fromkeys(provider_id for provider_id, _ in ids)
    mapped.update(only_unique(ids))
    return only_unique(names), mapped, active_teams


def injury_updates(payload, season, observed, names, ids, clubs):
    if not isinstance(payload, dict) or payload.get("season", {}).get("year") != season:
        return {}
    candidates = defaultdict(list)
    for group in payload.get("injuries", []):
        for item in group.get("injuries", []):
            athlete = item.get("athlete", {})
            team = athlete.get("team", {})
            code = team_code(team.get("abbreviation"))
            if code not in clubs or not group.get("id") or str(team.get("id")) != str(group["id"]):
                continue
            provider_id = athlete_id(athlete)
            status = item.get("status")
            name = athlete.get("displayName")
            if not provider_id or not name or not status or status.casefold() not in KNOWN_INJURIES:
                continue
            if provider_id in ids:
                mapped = ids[provider_id]
                player = mapped[1] if mapped and mapped[0] == code else {}
            else:
                player = names.get((code, name_key(name)), {})
            date = stamp(item.get("date"))
            if date is None or date > observed:
                continue
            candidates[(code, provider_id)].append({
                "id": player.get("id"), "provider_id": provider_id, "name": player.get("name", name),
                "pos": player.get("pos") or athlete.get("position", {}).get("abbreviation"),
                "rating": player.get("rating"), "status": status,
                "why": (item.get("details") or {}).get("type"),
                "reported_at": date.isoformat(), "observed_at": observed.isoformat(), "source": "ESPN",
            })
    newest = {}
    for key, rows in candidates.items():
        date = max(row["reported_at"] for row in rows)
        latest = [row for row in rows if row["reported_at"] == date]
        if all(row == latest[0] for row in latest):
            newest[key] = latest[0]
    return newest


def team_overlays(teams, previous, payload, season, observed):
    names, ids, active_teams = roster_lookup(teams)
    records = defaultdict(dict)
    for code in teams:
        for row in previous.get(code, {}).get("injuries", []):
            known_teams = active_teams.get(row.get("id"))
            if row.get("provider_id") and (not known_teams or code in known_teams):
                records[code][row["provider_id"]] = row
    updates = injury_updates(payload, season, observed, names, ids, teams)
    for (code, provider_id), row in updates.items():
        old = records[code].get(provider_id)
        if old is None or row["reported_at"] >= old["reported_at"]:
            records[code][provider_id] = row
    return {code: {"injuries": sorted(rows.values(), key=lambda row: (row["name"], row["provider_id"]))}
            for code, rows in records.items()}


def load_stadiums(path):
    try:
        with path.open(encoding="utf-8", newline="") as file:
            rows = list(csv.DictReader(file))
    except OSError as error:
        print(f"Stadium coordinates: {error}", file=sys.stderr)
        return {}
    coords = {}
    for row in rows:
        lat, lon = number(row.get("lat")), number(row.get("lon"))
        if row.get("stadium_id") and lat is not None and lon is not None and abs(lat) <= 90 and abs(lon) <= 180:
            coords[row["stadium_id"]] = (lat, lon)
    return coords


def refresh(out, stadiums, fetch=fetch_text, clock=lambda: datetime.now(timezone.utc)):
    season, week = week_key(read_json(out / "index.json"))
    relative = Path(str(season), f"{week}.json")
    games = read_json(out / "games" / relative)["games"]
    teams = read_json(out / "teams" / relative)["teams"]
    path = Path("live") / relative
    previous = read_optional(out / path) or {}
    schedule, schedule_at = request_source(SCHEDULE, lambda text: list(csv.DictReader(text.splitlines())), fetch, clock)
    schedule = game_schedule(schedule, season, week)
    period = {"dates": season, "seasontype": 2 if week <= 18 else 3, "week": week if week <= 18 else week - 18}
    scoreboard, scoreboard_at = request_source(
        f"{ESPN}scoreboard?{urlencode(period)}", json.loads, fetch, clock,
    )
    injuries, injuries_at = request_source(f"{ESPN}injuries", json.loads, fetch, clock)
    overlay = {
        "season": season, "week": week, "made": previous.get("made"),
        "games": game_overlays(games, previous.get("games", {}), schedule, schedule_at,
                               scoreboard_events(scoreboard, season), scoreboard_at, load_stadiums(stadiums), fetch, clock),
        "teams": team_overlays(teams, previous.get("teams", {}), injuries, season, injuries_at),
    }
    if overlay != previous:
        overlay["made"] = clock().isoformat()
    return write_payloads(out, {path: overlay})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("data/website"))
    parser.add_argument("--stadiums", type=Path, required=True)
    args = parser.parse_args()
    for path in refresh(args.out, args.stadiums):
        print(path.as_posix())


if __name__ == "__main__":
    main()
