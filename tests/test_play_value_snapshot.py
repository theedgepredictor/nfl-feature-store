import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import pandas as pd

from play_value_snapshot import PARTS, TABLE, publish_play_value


class PlayValueSnapshotTest(unittest.TestCase):
    def test_immutable_publication_and_baseline_pin(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            schedule, plays, settings, baseline = [root / name for name in
                                                  ("games.csv", "plays.parquet", "settings.json", "baseline.json")]
            date = pd.Timestamp("2026-09-13T17:00:00Z")
            pd.DataFrame([dict(game_id="target", espn=42, season=2026, week=2, game_type="REG",
                               gameday="2026-09-13", gametime="13:00", home_team="SF", away_team="LA")]).to_csv(
                schedule, index=False
            )
            baseline.write_text(json.dumps(dict.fromkeys(PARTS, "pinned model")), encoding="utf-8")
            settings.write_text(json.dumps(dict(baseline=dict(sha256=hashlib.sha256(baseline.read_bytes()).hexdigest()))),
                                encoding="utf-8")
            sides = pd.DataFrame([
                dict(edge_game_id="tep-nfl-espn-42", game_id="target", season=2026, week=2, kickoff=date,
                     team=team, opponent=opponent, is_home=home)
                for team, opponent, home in (("SF", "LAR", True), ("LAR", "SF", False))
            ])
            pd.DataFrame({"played": [1]}).to_parquet(plays, index=False)
            args = dict(schedule=schedule, plays=plays, settings=settings, baseline=baseline,
                        season=2026, week=2, as_of="2026-09-13T16:00:00Z", output_root=root, revision="a" * 40)
            fake_lightgbm = SimpleNamespace(Booster=lambda model_str: model_str)
            with patch.dict(sys.modules, lightgbm=fake_lightgbm), patch("play_value_snapshot.version", return_value="4.6.0"):
                with patch("play_value_snapshot.build_team_play_value", return_value=sides) as build:
                    first = publish_play_value(**args)
                    digest = (first / TABLE).read_bytes()
                    self.assertEqual(first, publish_play_value(**args))
                    build.assert_called_once()
                    pd.DataFrame({"played": [2]}).to_parquet(plays, index=False)
                    second = publish_play_value(**args)
                    self.assertNotEqual(first, second)
                    self.assertEqual(first.parent, second.parent)
                    self.assertEqual((first / TABLE).read_bytes(), digest)
                    baseline.write_text("modified model", encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, "pinned SHA-256"):
                        publish_play_value(**args)
