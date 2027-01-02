import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import pandas as pd

from elo_snapshot import publish_elo, TABLE


class TeamEloSnapshotTest(unittest.TestCase):
    def test_immutable_publication_and_eligible_correction(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            schedule, seed, settings = [root / name for name in ("games.csv", "seed.json", "settings.json")]
            common = dict(season=2026, game_type="REG", gametime="13:00", home_team="SF", away_team="LA",
                          location="Home")
            games = pd.DataFrame([
                dict(common, game_id="first", week=1, gameday="2026-09-06", espn=41, home_score=24,
                     away_score=17, final_available_at="2026-09-06T21:00:00Z"),
                dict(common, game_id="slate", week=2, gameday="2026-09-13", espn=42),
            ])
            games.to_csv(schedule, index=False)
            dated = dict(revision="a" * 40, available_at="2026-06-01T00:00:00Z")
            seed.write_text(json.dumps(dict(dated, season=2025, ratings={"SF": 1505, "LA": 1505})), encoding="utf-8")
            settings.write_text(json.dumps(dict(dated, k=25, hfa=75, width=800, mean=1505, revert=1/3)), encoding="utf-8")
            args = dict(schedule=schedule, seed=seed, settings=settings, season=2026, week=2, output_root=root,
                        as_of="2026-09-13T16:00:00Z", revision="b" * 40)

            first = publish_elo(**args)
            before = {file.name: file.read_bytes() for file in first.iterdir()}
            self.assertEqual(first, publish_elo(**args))
            self.assertEqual(before, {file.name: file.read_bytes() for file in first.iterdir()})
            games.loc[1, ["home_score", "away_score"]] = [21, 17]
            games.to_csv(schedule, index=False)
            late = publish_elo(**args)
            self.assertEqual(before[TABLE], (late / TABLE).read_bytes())
            games.loc[0, ["home_score", "away_score"]] = [17, 24]
            games.to_csv(schedule, index=False)
            corrected = publish_elo(**args)
            self.assertNotEqual(corrected, first)
            self.assertEqual(corrected.parent, first.parent)
            self.assertNotEqual(before[TABLE], (corrected / TABLE).read_bytes())
            self.assertEqual(before, {file.name: file.read_bytes() for file in first.iterdir()})
            rows = pd.read_parquet(corrected / TABLE)
            self.assertEqual(set(rows.team), {"SF", "LAR"})
            self.assertTrue(rows.edge_game_id.eq("tep-nfl-espn-42").all())
            self.assertEqual(len(rows), 2)
