import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from nfl_data_loader.workflows.components.team_play_value import FEATURES, KICK_WEIGHTS, PLAY_FIELDS
from play_value_snapshot import PARTS, SITUATION, TABLE, publish_play_value


class PlayValueSnapshotTest(unittest.TestCase):
    def test_real_build_and_immutable_publication_with_stub_baseline(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            schedule, plays, settings, baseline = [root / name for name in
                                                  ("games.csv", "plays.parquet", "settings.json", "baseline.json")]
            common = dict(season=2026, game_type="REG", gametime="13:00", home_team="SF", away_team="LA",
                          location="Home")
            pd.DataFrame([
                dict(common, game_id="first", week=1, gameday="2026-09-06", espn=41, home_score=24,
                     away_score=17, final_available_at="2026-09-06T21:00:00Z", pbp_available_at="2026-09-06T22:00:00Z"),
                dict(common, game_id="target", week=2, gameday="2026-09-13", espn=42),
            ]).to_csv(schedule, index=False)
            baseline.write_text(json.dumps(dict.fromkeys(PARTS, "pinned model")), encoding="utf-8")
            dated = dict(revision="a" * 40, available_at="2026-08-01T00:00:00Z")
            fit = dict(dated, training_cutoff="2012-01-01T00:00:00Z")
            settings.write_text(json.dumps(dict(
                dated, half=10, summer=.5, lam=250, lam_kick=12,
                baseline=dict(fit, sha256=hashlib.sha256(baseline.read_bytes()).hexdigest()),
                weights=dict(fit, play=dict.fromkeys(FEATURES, 1), kick=dict.fromkeys(KICK_WEIGHTS, 1)),
            )), encoding="utf-8")
            play = dict(dict.fromkeys(PLAY_FIELDS, np.nan), game_id="first", play_id=1, season=2026, week=1,
                        home_team="SF", posteam="SF", defteam="LA", play_type="pass", down=1, ydstogo=10,
                        yardline_100=20, yards_gained=12)
            pd.DataFrame([play]).to_parquet(plays, index=False)
            args = dict(schedule=schedule, plays=plays, settings=settings, baseline=baseline,
                        season=2026, week=2, as_of="2026-09-13T16:00:00Z", output_root=root, revision="a" * 40)
            model = SimpleNamespace(feature_name=lambda: SITUATION, predict=lambda x, **_: np.zeros(len(x)))
            fake_lightgbm = SimpleNamespace(Booster=lambda model_str: model)
            with patch.dict(sys.modules, lightgbm=fake_lightgbm), patch("play_value_snapshot.version", return_value="4.6.0"):
                first = publish_play_value(**args)
                digest = (first / TABLE).read_bytes()
                self.assertEqual(first, publish_play_value(**args))
                self.assertEqual(digest, (first / TABLE).read_bytes())
                rows = pd.read_parquet(first / TABLE).set_index("team")
                self.assertEqual(set(rows.index), {"SF", "LAR"})
                self.assertEqual(rows.loc["SF", "plays_off_pass"], 1)
                self.assertTrue(rows.pv_total.isna().all())
                pd.DataFrame([dict(play, yards_gained=-2)]).to_parquet(plays, index=False)
                second = publish_play_value(**args)
                self.assertNotEqual(first, second)
                self.assertEqual(first.parent, second.parent)
                self.assertNotEqual((second / TABLE).read_bytes(), digest)
                self.assertEqual((first / TABLE).read_bytes(), digest)
                baseline.write_text("modified model", encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "pinned SHA-256"):
                    publish_play_value(**args)
