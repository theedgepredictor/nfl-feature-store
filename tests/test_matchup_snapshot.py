from importlib import metadata
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType
import unittest
from unittest.mock import patch

import pandas as pd

from matchup_snapshot import file_hash, publish_snapshot


class MatchupSnapshotTest(unittest.TestCase):
    cutoff = "2026-09-13T12:59:00-04:00"

    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.output = self.root / "shadow"
        self.schedule = self.root / "games.csv"
        self.plays = self.root / "plays.parquet"
        self.player_stats = self.root / "weekly.parquet"
        pd.DataFrame([{
            "game_id": "2026_01_LA_SF",
            "game_type": "REG",
            "season": 2026,
            "week": 1,
            "gameday": "2026-09-13",
            "gametime": "13:00",
            "home_team": "SF",
            "away_team": "LA",
            "espn": 42,
        }]).to_csv(self.schedule, index=False)
        pd.DataFrame({"epa": [0.4]}).to_parquet(self.plays)
        pd.DataFrame({"attempts": [7]}).to_parquet(self.player_stats)
        self.loader = ModuleType("nfl_data_loader.workflows.components.matchup")
        self.loader.build_matchup = self.build_matchup
        modules = patch.dict("sys.modules", {self.loader.__name__: self.loader})
        modules.start()
        self.addCleanup(modules.stop)
        self.calls = []

    def build_matchup(self, schedule, plays, player_stats, **args):
        self.calls.append(args)
        game = {
            "edge_game_id": "tep-nfl-espn-42",
            "game_id": schedule.iloc[0].game_id,
            "season": args["season"],
            "week": args["week"],
            "kickoff": pd.Timestamp("2026-09-13T17:00:00Z"),
            "as_of": args["as_of"],
            "availability_mode": "reconstructed" if args["reconstructed"] else "captured",
        }
        teams = pd.DataFrame([
            dict(game, team="SF", opponent="LAR", is_home=True, pass_epa_offense=plays.iloc[0].epa,
                 last_pbp_available_at=pd.Timestamp("2026-09-06T17:00:00Z")),
            dict(game, team="LAR", opponent="SF", is_home=False, pass_epa_offense=0.0),
        ])
        players = pd.DataFrame([dict(game, team="SF", opponent="LAR", player_id="gsis",
                                     attempts=player_stats.iloc[0].attempts, history_games=1,
                                     last_player_stats_available_at=pd.Timestamp("2026-09-06T17:00:00Z"))])
        return teams, players

    def publish(self, **changes):
        args = {
            "schedule": self.schedule,
            "plays": self.plays,
            "player_stats": self.player_stats,
            "season": 2026,
            "week": 1,
            "as_of": self.cutoff,
            "output_root": self.output,
            "revision": "a" * 40,
        }
        return publish_snapshot(**{**args, **changes})

    def test_retry_checks_immutable_receipt_and_correction_creates_sibling(self):
        first = self.publish()
        manifest_path = first / "manifest.json"
        receipt = manifest_path.read_bytes()
        self.assertEqual(first, self.publish(as_of="2026-09-13T16:59:00Z"))
        self.assertEqual(len(self.calls), 1)
        manifest = json.loads(receipt)
        self.assertEqual(manifest["recipe"]["source_sha256"]["plays"], file_hash(self.plays))
        self.assertEqual(manifest["recipe"]["loader_revision"], "a" * 40)
        self.assertFalse(manifest["recipe"]["reconstructed"])
        for name, count in (("team_matchup.parquet", 2), ("player_workload.parquet", 1)):
            self.assertEqual(manifest["tables"][name], {"rows": count, "sha256": file_hash(first / name)})
            self.assertEqual(len(pd.read_parquet(first / name)), count)

        pd.DataFrame({"epa": [0.8]}).to_parquet(self.plays)
        correction = self.publish()
        self.assertNotEqual(first, correction)
        self.assertEqual(first.parent, correction.parent)
        self.assertEqual(manifest_path.read_bytes(), receipt)
        self.assertEqual(pd.read_parquet(first / "team_matchup.parquet").iloc[0].pass_epa_offense, 0.4)
        self.assertEqual(pd.read_parquet(correction / "team_matchup.parquet").iloc[0].pass_epa_offense, 0.8)

        (correction / "team_matchup.parquet").write_bytes(b"broken")
        with self.assertRaisesRegex(ValueError, "failed its checksum"):
            self.publish()

    def test_reconstruction_is_opt_in_and_separate_from_strict(self):
        strict = self.publish()
        reconstructed = self.publish(reconstructed=True)
        self.assertNotEqual(reconstructed, strict)
        self.assertEqual([call["reconstructed"] for call in self.calls], [False, True])
        self.assertTrue(json.loads((reconstructed / "manifest.json").read_bytes())["recipe"]["reconstructed"])
        self.assertEqual(self.calls[0]["as_of"], pd.Timestamp("2026-09-13T16:59:00Z"))

    def test_invalid_side_or_late_cutoff_leaves_no_snapshot(self):
        with self.assertRaisesRegex(ValueError, "UTC offset"):
            self.publish(as_of="2026-09-13T12:59:00")
        with self.assertRaisesRegex(ValueError, "pregame cutoff"):
            self.publish(as_of="2026-09-13T17:01:00Z")
        def missing_side(*args, **kwargs):
            teams, players = self.build_matchup(*args, **kwargs)
            return teams.iloc[:1], players

        with patch.object(self.loader, "build_matchup", side_effect=missing_side):
            with self.assertRaisesRegex(ValueError, "both schedule sides"):
                self.publish()
        self.assertFalse(self.output.exists())

    def test_rejects_workload_outside_its_side(self):
        def incorrect_workload(*args, **kwargs):
            teams, players = self.build_matchup(*args, **kwargs)
            return teams, players.assign(opponent="NYJ")

        with patch.object(self.loader, "build_matchup", side_effect=incorrect_workload):
            with self.assertRaisesRegex(ValueError, "belong to a matchup side"):
                self.publish()
        self.assertFalse(self.output.exists())

    def test_rejects_workload_availability_at_the_cutoff(self):
        def late_history(*args, **kwargs):
            teams, players = self.build_matchup(*args, **kwargs)
            return teams, players.assign(last_player_stats_available_at=kwargs["as_of"])

        with patch.object(self.loader, "build_matchup", side_effect=late_history):
            with self.assertRaisesRegex(ValueError, "precede the cutoff"):
                self.publish()
        self.assertFalse(self.output.exists())

    def test_partial_parquet_write_does_not_replace_a_previous_snapshot(self):
        first = self.publish()
        before = {path.name: path.read_bytes() for path in first.iterdir()}
        pd.DataFrame({"epa": [0.8]}).to_parquet(self.plays)
        write = pd.DataFrame.to_parquet

        def fail_on_second_file(frame, path, *args, **kwargs):
            if path.name == "player_workload.parquet":
                raise OSError("injected write failure")
            return write(frame, path, *args, **kwargs)

        with patch.object(pd.DataFrame, "to_parquet", new=fail_on_second_file):
            with self.assertRaisesRegex(OSError, "injected write failure"):
                self.publish()
        self.assertEqual(list(first.parent.iterdir()), [first])
        self.assertEqual({path.name: path.read_bytes() for path in first.iterdir()}, before)

    def test_uses_the_vcs_install_commit_when_no_revision_was_supplied(self):
        with patch.object(metadata, "distribution") as distribution:
            distribution.return_value.read_text.return_value = json.dumps({"vcs_info": {"commit_id": "b" * 40}})
            snapshot = self.publish(revision=None)
            receipt = json.loads((snapshot / "manifest.json").read_bytes())
            self.assertEqual(receipt["recipe"]["loader_revision"], "b" * 40)
            distribution.return_value.read_text.return_value = None
            with self.assertRaisesRegex(ValueError, "loader-revision"):
                self.publish(revision=None)


if __name__ == "__main__":
    unittest.main()
