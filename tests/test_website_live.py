import json
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

from website_live import refresh, team_overlays


GAME_ID = "2026_17_BAL_CIN"
NOW = datetime(2026, 12, 31, 23, tzinfo=timezone.utc)
KICKOFF = "2027-01-01T01:15Z"
REPORT = "2026-12-31T14:00Z"
SCHEDULE = (
    "game_id,season,week,gameday,gametime,away_team,home_team,espn,spread_line,total_line,"
    "home_moneyline,away_moneyline,roof,stadium_id,result\n"
    f"{GAME_ID},2026,17,2026-12-31,20:15,BAL,CIN,12,4.5,50.5,-200,170,outdoors,CIN00,\n"
)


def report(name="Test Runner", status="Questionable", date=REPORT, provider_id="119"):
    return {
        "date": date,
        "status": status,
        "details": {"type": "Ankle"},
        "athlete": {
            "displayName": name,
            "team": {"id": "33", "abbreviation": "BAL"},
            "position": {"abbreviation": "RB"},
            "links": [{"rel": ["playercard"], "href": f"https://www.espn.com/nfl/player/_/id/{provider_id}/example"}],
        },
    }


def injury_payload(*rows):
    return {"season": {"year": 2026}, "injuries": [{"id": "33", "injuries": rows}]}


def scoreboard():
    return {"events": [{
        "id": "12", "date": KICKOFF, "season": {"year": 2026},
        "competitions": [{
            "status": {"type": {"state": "pre"}},
            "competitors": [
                {"homeAway": "home", "team": {"abbreviation": "CIN"}},
                {"homeAway": "away", "team": {"abbreviation": "BAL"}},
            ],
            "odds": [{
                "provider": {"name": "DraftKings"}, "spread": -7.5, "overUnder": 51.5,
                "moneyline": {"home": {"close": {"odds": "-250"}}, "away": {"close": {"odds": "+205"}}},
            }],
        }],
    }]}


def teams():
    return {
        "BAL": {"players": [{"id": "gsis-1", "name": "Test Runner", "pos": "RB", "rating": 81}]},
        "CIN": {"players": []},
    }


class OverlayTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.out = Path(directory.name)
        self.stadiums = self.out / "stadiums.csv"
        self.stadiums.write_text("stadium_id,lat,lon\nCIN00,39.10,-84.51\n", encoding="utf-8")
        self.base = {
            "season": 2026, "week": 17, "games": [{
                "id": GAME_ID, "started": False, "status": "upcoming", "kickoff": "2026-12-31T20:15:00",
                "home": {"code": "CIN", "points": 27}, "away": {"code": "BAL", "points": 21},
                "score": None, "grade": None,
            }],
        }
        for path, payload in {
            "index.json": {"season": 2026, "week": 17},
            "games/2026/17.json": self.base,
            "teams/2026/17.json": {"teams": teams()},
        }.items():
            file = self.out / path
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_text(json.dumps(payload), encoding="utf-8")

    def run_update(self, schedule=SCHEDULE, odds=None, injury=None, weather=True, now=NOW):
        calls = []
        def fetch(url):
            calls.append(url)
            if "games.csv" in url and schedule:
                return schedule
            if "/scoreboard?" in url and odds is not None:
                return json.dumps(odds)
            if url.endswith("/injuries") and injury is not None:
                return json.dumps(injury)
            if "open-meteo" in url and weather:
                return json.dumps({"hourly": {
                    "time": ["2027-01-01T01:00"], "temperature_2m": [34.5],
                    "wind_speed_10m": [4.8], "rain": [0], "snowfall": [0.5],
                }})
            raise OSError("offline fixture")
        changed = refresh(self.out, self.stadiums, fetch=fetch, clock=lambda: now)
        overlay = json.loads((self.out / "live/2026/17.json").read_text(encoding="utf-8"))
        return changed, overlay, calls

    def test_refresh_updates_only_the_overlay(self):
        changed, overlay, calls = self.run_update(odds=scoreboard(), injury=injury_payload(report()))
        self.assertEqual(changed, [Path("live/2026/17.json")])
        self.assertEqual(json.loads((self.out / "games/2026/17.json").read_text()), self.base)
        market = overlay["games"][GAME_ID]["market"]
        self.assertEqual((market["spread_home"], market["home_moneyline"], market["source"]),
                         (7.5, -250, "ESPN (DraftKings)"))
        self.assertEqual(overlay["games"][GAME_ID]["weather"]["temp"], 34.5)
        self.assertEqual(overlay["games"][GAME_ID]["weather"]["snow"], 0.5)
        self.assertEqual(overlay["teams"]["BAL"]["injuries"][0]["id"], "gsis-1")
        self.assertEqual(len(calls), 4)

    def test_outage_and_active_omissions_preserve_observation_times(self):
        _, first, _ = self.run_update(odds=scoreboard(), injury=injury_payload(report()))
        _, second, _ = self.run_update(
            odds=None, injury=injury_payload(report(status="Active")), weather=False,
            now=datetime(2027, 1, 1, 0, tzinfo=timezone.utc),
        )
        self.assertEqual(first, second)
        changed, third, _ = self.run_update(schedule=None, weather=False)
        self.assertEqual(changed, [])
        self.assertEqual(second, third)

    def test_market_fallback_before_kickoff_and_roof_avoids_weather_fetch(self):
        _, overlay, calls = self.run_update(schedule=SCHEDULE.replace("outdoors", "dome"))
        market = overlay["games"][GAME_ID]["market"]
        self.assertEqual((market["source"], market["spread_home"]), ("nflverse", 4.5))
        self.assertTrue(overlay["games"][GAME_ID]["weather"]["indoor"])
        self.assertFalse(any("open-meteo" in url for url in calls))

    def test_kickoff_freezes_market_and_weather(self):
        _, before, _ = self.run_update(odds=scoreboard())
        after_scoreboard = scoreboard()
        after_scoreboard["events"][0]["competitions"][0]["odds"][0]["spread"] = -99
        changed, after, calls = self.run_update(
            odds=after_scoreboard, now=datetime(2027, 1, 1, 2, tzinfo=timezone.utc),
        )
        self.assertEqual(changed, [])
        self.assertEqual(before, after)
        self.assertFalse(any("open-meteo" in url for url in calls))

    def test_injury_names_and_crosswalk_do_not_assign_ambiguous_ratings(self):
        roster = teams()
        roster["BAL"]["players"].append({"id": "gsis-2", "name": "Test Runner", "rating": 59})
        mapped = team_overlays(roster, {}, injury_payload(report()), 2026, NOW)
        self.assertIsNone(mapped["BAL"]["injuries"][0]["id"])
        self.assertIsNone(mapped["BAL"]["injuries"][0]["rating"])
        roster["BAL"]["players"][1]["espn_id"] = "119"
        mapped = team_overlays(roster, {}, injury_payload(report()), 2026, NOW)
        self.assertEqual(mapped["BAL"]["injuries"][0]["id"], "gsis-2")
        inconsistent = report()
        inconsistent["athlete"]["team"]["id"] = "4"
        self.assertEqual(team_overlays(roster, {}, injury_payload(inconsistent), 2026, NOW), {})

    def test_older_injury_report_cannot_replace_newer_report(self):
        first = team_overlays(teams(), {}, injury_payload(report(status="Out")), 2026, NOW)
        older = injury_payload(report(status="Questionable", date="2026-12-30T14:00Z"))
        self.assertEqual(first, team_overlays(teams(), first, older, 2026, NOW))

    def test_espn_id_matches_backup_even_when_names_differ(self):
        roster = teams()
        roster["BAL"]["lineup_players"] = [{"id": "backup", "name": "Roster Name", "rating": 59, "espn_id": "119"}]
        mapped = team_overlays(roster, {}, injury_payload(report()), 2026, NOW)
        self.assertEqual(mapped["BAL"]["injuries"][0]["id"], "backup")
        self.assertEqual(mapped["BAL"]["injuries"][0]["rating"], 59)


if __name__ == "__main__":
    unittest.main()
