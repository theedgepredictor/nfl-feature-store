"""Offline tests for the runner: which season is written, and what stops a save."""
import datetime
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

import pandas as pd

import feature_store_runner as runner
from src.pipelines.fantasy import fantasy_football

GAMES = 'event/regular_season_game'
FANTASY = 'player/fantasy'


def days_ago(days):
    today = pd.Timestamp.now(tz='America/New_York').tz_localize(None).normalize()
    return (today - pd.Timedelta(days=days)).strftime('%Y-%m-%d')


def schedule(season=2026, **overrides):
    """One finished game with a line, one finished without a line, one upcoming."""
    df = pd.DataFrame({
        'season': season,
        'week': [1, 1, 2],
        'gameday': days_ago(10),
        'home_team': ['KC', 'BUF', 'SF'],
        'away_team': ['DEN', 'NYJ', 'SEA'],
        'home_score': [20.0, 17.0, None],
        'away_score': [10.0, 3.0, None],
        'spread_line': [3.0, None, 1.0],
        'total_line': [44.0, None, 45.0],
    })
    return df.assign(**overrides)


def games(season):
    return pd.DataFrame({
        'season': season,
        'week': [1, 2],
        'home_team': ['KC', 'SF'],
        'away_team': ['DEN', 'SEA'],
        'actual_home_score': [20.0, None],
        'actual_away_score': [10.0, None],
        'home_avg_points_offense': [21.0, 22.0],
        'away_avg_points_defense': [18.0, 19.0],
        'home_net_rank': [1.0, 2.0],
    })


def fantasy(season):
    return pd.DataFrame({'season': season, 'week': [1, 1], 'espn_id': [1, 2], 'projected_points': [9.0, 8.0]})


class RunnerTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = tmp.name
        self.loads = []
        self.built = {GAMES: games, FANTASY: fantasy}
        self.schedule = schedule()
        metas = [dict(meta, obj=self.builder(meta['name'])) for meta in runner.FEATURE_STORE_METAS]
        for target, value in [
            ('FEATURE_STORE_METAS', metas),
            ('find_year_for_season', mock.Mock(return_value=2026, __wrapped__=runner.find_year_for_season)),
            ('get_schedules', lambda seasons, season_type: self.schedule),
        ]:
            patcher = mock.patch.object(runner, target, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def builder(self, name):
        def build(load_seasons):
            self.loads.append(load_seasons)
            return pd.concat([self.built[name](s) for s in load_seasons], ignore_index=True)
        return build

    def path(self, name, season):
        return f'{self.root}/{name}/{season}.parquet'

    def seed(self):
        for name, make in [(GAMES, games), (FANTASY, fantasy)]:
            os.makedirs(f'{self.root}/{name}')
            make(2025).to_parquet(self.path(name, 2025))

    def read_bytes(self, name, season):
        with open(self.path(name, season), 'rb') as f:
            return f.read()

    def files(self):
        return sorted(f for _, _, names in os.walk(self.root) for f in names)

    def assert_stops(self, name, message):
        with self.assertRaisesRegex(Exception, message):
            runner.main(self.root)
        self.assertFalse(os.path.exists(self.path(name, 2026)))

    def test_first_and_repeat_run_write_only_the_current_season(self):
        self.seed()
        before = [self.read_bytes(n, 2025) for n in (GAMES, FANTASY)]
        for _ in range(2):
            runner.main(self.root)
            self.assertEqual(self.files(), ['2025.parquet', '2025.parquet', '2026.parquet', '2026.parquet'])
            self.assertEqual(before, [self.read_bytes(n, 2025) for n in (GAMES, FANTASY)])
        self.assertEqual(self.loads, [[2025, 2026]] * 4)
        self.assertEqual(set(pd.read_parquet(self.path(GAMES, 2026)).season), {2026})

    def test_empty_folder_stops_without_rebuilding_history(self):
        with self.assertRaisesRegex(Exception, '2025.parquet'):
            runner.main(self.root)
        self.assertEqual((self.files(), self.loads), ([], []))

    def test_no_finished_game_writes_nothing(self):
        self.seed()
        self.schedule = schedule(home_score=None, away_score=None)
        runner.main(self.root)
        self.assertEqual((self.files(), self.loads), (['2025.parquet'] * 2, []))

    def test_spring_change_of_season(self):
        rollover = [runner.find_year_for_season.__wrapped__(datetime.datetime(2027, m, d)) for m, d in [(4, 30), (5, 1)]]
        self.assertEqual(rollover, [2026, 2027])
        self.seed()
        runner.main(self.root)
        self.schedule = schedule(2027, home_score=None, away_score=None)
        with mock.patch.object(runner, 'find_year_for_season', lambda: 2027):
            runner.main(self.root)
        self.assertEqual(self.files(), ['2025.parquet'] * 2 + ['2026.parquet'] * 2)

    def test_empty_projection_fetch_keeps_the_old_file(self):
        self.seed()
        self.built[FANTASY] = lambda s: fantasy(s).iloc[:0] if s == 2026 else fantasy(s)
        self.assert_stops(FANTASY, 'no rows for finished weeks')

    def test_failed_fantasy_check_writes_no_store(self):
        self.seed()
        self.built[FANTASY] = lambda s: fantasy(s).assign(espn_id=[1, 1])
        self.assert_stops(GAMES, 'repeated')

    def test_blank_text_key(self):
        self.seed()
        self.built[GAMES] = lambda s: games(s).assign(home_team=[' ', 'SF'])
        self.assert_stops(GAMES, 'blank')

    def test_blank_rank(self):
        self.seed()
        self.built[GAMES] = lambda s: games(s).assign(home_net_rank=[None if s == 2026 else 1.0, 2.0])
        self.assert_stops(GAMES, 'home_net_rank')

    def test_sparse_feature_may_be_blank_in_some_games_but_not_all(self):
        self.seed()
        sparse = lambda s: games(s).assign(home_avg_offensive_penalty=[None, 1.0])
        sparse(2025).to_parquet(self.path(GAMES, 2025))
        self.built[GAMES] = sparse
        self.assert_stops(GAMES, 'home_avg_offensive_penalty')

    def test_fresh_game_waiting_for_stats_is_saved_and_listed(self):
        self.seed()
        self.schedule = schedule(gameday=days_ago(2))
        self.built[GAMES] = lambda s: games(s).assign(home_avg_points_offense=[None, 22.0], home_net_rank=[None, 2.0])
        with mock.patch('builtins.print') as printed:
            runner.main(self.root)
        self.assertIn('Waiting for stats: week 1 DEN at KC', ' '.join(str(c) for c in printed.call_args_list))
        self.assertTrue(os.path.exists(self.path(GAMES, 2026)))

    def test_three_day_old_game_with_blanks_stops(self):
        self.seed()
        self.schedule = schedule(gameday=days_ago(3))
        self.built[GAMES] = lambda s: games(s).assign(home_avg_points_offense=[None, 22.0])
        self.assert_stops(GAMES, 'home_avg_points_offense')

    def test_fresh_game_with_a_wrong_score_still_stops(self):
        self.seed()
        self.schedule = schedule(gameday=days_ago(0))
        self.built[GAMES] = lambda s: games(s).assign(actual_home_score=[21.0, None])
        self.assert_stops(GAMES, 'wrong score')

    def test_repeated_key(self):
        self.seed()
        self.built[GAMES] = lambda s: pd.concat([games(s), games(s).head(1)])
        self.assert_stops(GAMES, 'repeated')

    def test_blank_key(self):
        self.seed()
        self.built[FANTASY] = lambda s: fantasy(s).assign(espn_id=[1, None])
        self.assert_stops(FANTASY, 'blank')

    def test_missing_column(self):
        self.seed()
        self.built[FANTASY] = lambda s: fantasy(s).drop(columns='projected_points')
        self.assert_stops(FANTASY, 'projected_points')

    def test_finished_game_missing(self):
        self.seed()
        self.built[GAMES] = lambda s: games(s).iloc[1:]
        self.assert_stops(GAMES, 'missing or has the wrong score')

    def test_wrong_score(self):
        self.seed()
        self.built[GAMES] = lambda s: games(s).assign(actual_home_score=[21.0, None])
        self.assert_stops(GAMES, 'missing or has the wrong score')

    def test_blank_team_feature(self):
        self.seed()
        self.built[GAMES] = lambda s: games(s).assign(home_avg_points_offense=[None, 22.0])
        self.assert_stops(GAMES, 'home_avg_points_offense')

    def test_failed_check_keeps_the_old_file(self):
        self.seed()
        runner.main(self.root)
        old = self.read_bytes(GAMES, 2026)
        self.built[GAMES] = lambda s: games(s).iloc[1:]
        with self.assertRaises(Exception):
            runner.main(self.root)
        self.assertEqual(old, self.read_bytes(GAMES, 2026))

    def test_finished_game_without_a_line_is_listed(self):
        self.seed()
        with mock.patch('builtins.print') as printed:
            runner.main(self.root)
        self.assertIn('NYJ at BUF', ' '.join(str(c) for c in printed.call_args_list))


class FantasyRowsTest(unittest.TestCase):
    def build(self, merged):
        component = SimpleNamespace(df=merged, db={'projections': fantasy(2026)})
        with mock.patch.object(fantasy_football, 'PlayerFantasyComponent', lambda seasons: component):
            return fantasy_football.make_fantasy_feature_store([2025, 2026])

    def test_one_row_per_projection(self):
        self.assertEqual(len(self.build(fantasy(2026))), 2)

    def test_extra_or_lost_rows_stop_the_run(self):
        for merged in (pd.concat([fantasy(2026), fantasy(2026).head(1)]), fantasy(2026).head(1)):
            with self.assertRaisesRegex(ValueError, 'projection'):
                self.build(merged)


if __name__ == '__main__':
    unittest.main()
