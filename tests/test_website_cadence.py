import unittest
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory

from website_cadence import cadence, check_slot
from website_payloads import write_payloads
from website_refresh import EASTERN


def when(day, hour, minute=0):
    return datetime(2026, 12, day, hour, minute, tzinfo=EASTERN)


class ProjectionCadenceTest(unittest.TestCase):
    def test_days_without_games_and_night_only_days(self):
        self.assertEqual(check_slot(when(29, 8, 20), [when(31, 20, 15)]), (when(29, 8), None))
        self.assertEqual(check_slot(when(29, 18, 20), [when(31, 20, 15)]), (when(29, 18), None))
        self.assertEqual(check_slot(when(31, 12, 10), [when(31, 20, 15)]), (when(31, 12), None))
        self.assertEqual(check_slot(when(31, 19, 15), [when(31, 20, 15)]), (when(31, 19, 15), when(31, 20, 15)))
        self.assertEqual(check_slot(when(31, 20, 1), [when(31, 20, 15)]), (None, None))

    def test_sunday_groups_nearby_kickoffs_by_the_first_start(self):
        kickoffs = [when(27, 13), when(27, 16, 5), when(27, 16, 25), when(27, 20, 20)]
        self.assertEqual(check_slot(when(27, 11, 50), kickoffs), (when(27, 12), kickoffs[0]))
        self.assertEqual(check_slot(when(27, 15, 15), kickoffs), (when(27, 15, 5), kickoffs[1]))
        self.assertEqual(check_slot(when(27, 19, 30), kickoffs), (when(27, 19, 20), kickoffs[3]))

    def test_meaningful_inputs_and_kickoff_windows_trigger_model_runs(self):
        games = [{"game_id": "one", "home_team": "BAL", "away_team": "CIN", "kickoff": when(31, 20, 15)}]
        injuries = [{"id": "starter", "status": "Questionable"}, {"id": None, "status": "Out"}]
        with TemporaryDirectory() as directory:
            target = Path(directory) / "website"
            path = Path("live/2026/17.json")
            state = Path("saved/refresh/2026/17.json")
            payload = {"teams": {"BAL": {"injuries": injuries}}}
            write_payloads(target, {path: payload})
            morning = cadence(target, 2026, 17, games, when(31, 8, 15))
            self.assertTrue(morning["rerun"])
            write_payloads(target, {state: {"slot": morning["slot"], "signal": morning["signal"]}})
            injuries[0]["observed_at"] = "new timestamp only"
            write_payloads(target, {path: payload})
            self.assertFalse(cadence(target, 2026, 17, games, when(31, 12, 10))["rerun"])
            injuries[0]["status"] = "Out"
            write_payloads(target, {path: payload})
            midday = cadence(target, 2026, 17, games, when(31, 12, 10))
            self.assertTrue(midday["rerun"])
            write_payloads(target, {state: {"slot": midday["slot"], "signal": midday["signal"]}})
            kickoff = cadence(target, 2026, 17, games, when(31, 19, 30))
            self.assertTrue(kickoff["rerun"])
            self.assertTrue(kickoff["inactives"])
            write_payloads(target, {state: {"slot": kickoff["slot"], "signal": kickoff["signal"]}})
            self.assertFalse(cadence(target, 2026, 17, games, when(31, 19, 40))["rerun"])
