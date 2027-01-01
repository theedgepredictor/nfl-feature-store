import json
import unittest
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory

from website_payloads import publish, read_json
from website_refresh import EASTERN, snapshot_plan


class WebsitePayloadTest(unittest.TestCase):
    def setUp(self):
        workspace = TemporaryDirectory()
        self.addCleanup(workspace.cleanup)
        self.root = Path(workspace.name)
        self.source = self.root / "model"
        self.target = self.root / "website"

    def put(self, relative, value):
        path = self.source / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value), encoding="utf-8")

    def source_week(self, week):
        key = {"season": 2026, "week": week}
        self.put("week.json", dict(key, games=[
            {"id": "one", "status": "upcoming", "home": {"code": "SEA"}, "away": {"code": "LA"}},
        ]))
        for code in ("SEA", "LA"):
            self.put(f"teams/{code}.json", dict(key, code=code))
        self.put("props.json", dict(key, games=[]))

    def test_multiple_weeks_keep_distinct_payloads_and_one_current_index(self):
        self.source_week(17)
        publish(self.source, self.target)
        self.source_week(16)
        publish(self.source, self.target)

        index = read_json(self.target / "index.json")
        self.assertEqual(index["week"], 17)
        self.assertEqual([row["week"] for row in index["weeks"]], [17, 16])
        self.assertEqual(read_json(self.target / "teams/2026/16.json")["teams"]["SEA"]["week"], 16)
        self.assertEqual(read_json(self.target / "edge/2026/17.json")["props"]["week"], 17)
        self.assertEqual(publish(self.source, self.target), [])

    def test_mismatched_team_export_cannot_replace_a_good_snapshot(self):
        self.source_week(17)
        publish(self.source, self.target)
        original = (self.target / "teams/2026/17.json").read_bytes()
        self.put("teams/SEA.json", {"season": 2026, "week": 16, "code": "SEA"})

        with self.assertRaisesRegex(ValueError, "does not match the week"):
            publish(self.source, self.target)
        self.assertEqual((self.target / "teams/2026/17.json").read_bytes(), original)

    def test_stale_props_are_omitted_on_week_transition(self):
        self.source_week(17)
        self.put("props.json", {"season": 2026, "week": 16, "games": []})

        publish(self.source, self.target)
        self.assertIsNone(read_json(self.target / "edge/2026/17.json")["props"])

    def test_hourly_refresh_avoids_full_rebuild_until_result_or_week_changes(self):
        self.source_week(17)
        publish(self.source, self.target)
        rows = [
            {"season": "2026", "week": "17", "game_id": "one", "gameday": "2026-12-31",
             "gametime": "20:15", "home_score": "", "away_score": ""},
            {"season": "2026", "week": "18", "game_id": "two", "gameday": "2027-01-07",
             "gametime": "20:15", "home_score": "", "away_score": ""},
        ]
        now = datetime(2026, 12, 31, 15, tzinfo=EASTERN)

        self.assertEqual(snapshot_plan(rows, self.target, now), {"season": 2026, "week": 17, "snapshot": False})
        rows[0].update(home_score="0", away_score="14")
        self.assertFalse(snapshot_plan(rows, self.target, now)["snapshot"])
        later = datetime(2026, 12, 31, 23, tzinfo=EASTERN)
        self.assertTrue(snapshot_plan(rows, self.target, later)["snapshot"])
        next_week = datetime(2027, 1, 3, 12, tzinfo=EASTERN)
        self.assertEqual(snapshot_plan(rows, self.target, next_week), {"season": 2026, "week": 18, "snapshot": True})

    def test_full_runner_refreshes_inputs_before_model_and_joins_only_after(self):
        from unittest.mock import patch
        from website_refresh import refresh

        self.source_week(17)
        self.put("season.json", {"season": 2026, "week": 17, "games": {"old": 0.6}})
        publish(self.source, self.target)
        frozen = self.target / "saved/2026_17.json"
        frozen.parent.mkdir()
        frozen.write_text('{"games":["old kickoff snapshot"]}', encoding="utf-8")
        model = self.root / "model-runner"
        model.mkdir()
        invocations = []

        def model_step(command, cwd, check):
            module = command[2]
            invocations.append((module, command[3:]))
            self.assertEqual(cwd, model)
            self.assertTrue(check)
            if module == "webdata":
                self.assertEqual((model / "data/matchup_projections/2026_17.json").read_bytes(), frozen.read_bytes())
                if "--inputs-only" not in command:
                    out = Path(command[command.index("--out") + 1])
                    import shutil
                    shutil.copytree(self.source, out, dirs_exist_ok=True, ignore=shutil.ignore_patterns("season.json"))
            if module == "season.project":
                output = Path(command[command.index("--out") + 1])
                self.assertEqual(read_json(output)["games"], {"old": 0.6})

        with patch("website_refresh.subprocess.run", side_effect=model_step):
            refresh(model, self.target, 2026, 17, "slot", "input-version", True)

        self.assertEqual([name for name, _ in invocations], ["webdata", "webdata", "props.publish", "season.project"])
        self.assertIn("--inputs-only", invocations[0][1])
        self.assertIn("--refresh", invocations[0][1])
        self.assertIn("--pregame-inactives", invocations[1][1])
        self.assertNotIn("--refresh", invocations[1][1])
        state = read_json(self.target / "saved/refresh/2026/17.json")
        self.assertEqual(state, {"slot": "slot", "signal": "input-version"})
