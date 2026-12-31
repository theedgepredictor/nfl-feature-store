"""Select projection checks from scheduled kickoffs in Eastern time."""

from datetime import timedelta
from hashlib import sha256
from json import dumps
from pathlib import Path

from website_payloads import read_optional


def check_slot(now, kickoffs):
    today = sorted(time for time in kickoffs if time.date() == now.date())
    fixed_hours = [8]
    if not today:
        fixed_hours.append(18)
    elif today[0].hour >= 17:
        fixed_hours.append(12)
    checks = [(now.replace(hour=hour, minute=0, second=0, microsecond=0), None) for hour in fixed_hours]
    first = None
    for kickoff in today:
        # 4:05 and 4:25 are one window. Work from the first kickoff in the window.
        if first is None or kickoff - first >= timedelta(minutes=30):
            checks.append((kickoff - timedelta(hours=1), kickoff))
            first = kickoff
    due = [
        (time, kickoff)
        for time, kickoff in checks
        if (time <= now < time + timedelta(minutes=90) if kickoff is None
            else time - timedelta(minutes=15) <= now < kickoff - timedelta(minutes=20))
    ]
    return max(due, default=(None, None), key=lambda entry: entry[0])


def signal(live, games, now):
    """Compare material observations, ignoring prices and fetch timestamps."""
    teams, weather = set(), {}
    for game in games:
        game_time = game["kickoff"]
        if game_time <= now:
            continue
        teams.update((game["away_team"], game["home_team"]))
        observed = live.get("games", {}).get(game["game_id"], {}).get("weather", {})
        fields = {key: observed.get(key) for key in ("indoor", "rain", "snow")}
        for key in ("temp", "wind"):
            value = observed.get(key)
            fields[key] = round(value / 5) if isinstance(value, (int, float)) else None
        if any(value is not None for value in fields.values()):
            weather[game["game_id"]] = fields
    injuries = []
    for team in teams:
        reports = live.get("teams", {}).get(team, {}).get("injuries", [])
        injuries.extend((team, row["id"], row["status"]) for row in reports if row.get("id") and row.get("status"))
    return {"injuries": sorted(set(injuries)), "weather": weather}


def cadence(target, season, week, week_games, now):
    slot, kickoff = check_slot(now, [game["kickoff"] for game in week_games])
    if slot is None or not any(game["kickoff"] > now for game in week_games):
        return {"slot": "", "signal": "", "inactives": False, "rerun": False}

    relative = Path(str(season), f"{week}.json")
    live = read_optional(target / "live" / relative)
    if live is None and kickoff is None:
        return {"slot": "", "signal": "", "inactives": False, "rerun": False}
    relevant = signal(live or {}, week_games, now)
    body = dumps(relevant, sort_keys=True, separators=(",", ":"))
    current = sha256(body.encode()).hexdigest()
    previous = read_optional(target / "saved" / "refresh" / relative) or {}
    key = slot.isoformat()
    rerun = previous.get("slot", "") < key and (kickoff is not None or previous.get("signal") != current)
    return {"slot": key, "signal": current, "inactives": kickoff is not None, "rerun": rerun}
