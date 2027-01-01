"""Offline tests for the runner: which season is written, and what stops a save."""
import datetime
import os
import tempfile
import unittest
from unittest import mock

import pandas as pd

import feature_store_runner as runner
from nfl_data_loader.api.sources.events.games.games import schedule_kickoff
from src.checks import check_fantasy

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
        'gametime': '13:00',
        'espn': [11, 12, 13],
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
        'week': [1, 1, 2],
        'home_team': ['KC', 'BUF', 'SF'],
        'away_team': ['DEN', 'NYJ', 'SEA'],
        'edge_game_id': ['tep-nfl-espn-11', 'tep-nfl-espn-12', 'tep-nfl-espn-13'],
        'actual_home_score': [20.0, 17.0, None],
        'actual_away_score': [10.0, 3.0, None],
        'actual_away_team_win': [False, False, None],
        'home_avg_points_offense': [21.0, 21.0, 22.0],
        'away_avg_points_defense': [18.0, 18.0, 19.0],
        'home_net_rank': [1.0, 2.0, 3.0],
    })


def fantasy(season):
    return pd.DataFrame({
        'season': season, 'week': [1, 1], 'team': ['KC', 'BUF'], 'espn_id': [1, 2],
        'player_id': ['00-1', '00-2'], 'projected_points': [9.0, 8.0],
        'projection_score': [None, None], 'data_timestamp': [None, None],
        'ecr': [None, None], 'best': [None, None], 'scrape_date': [None, None],
    })


def with_fantasy_timing(rows, games):
    times = games.assign(kickoff=schedule_kickoff(games)).set_index('home_team').kickoff
    kickoff = rows.team.map(times)
    return rows.assign(kickoff=kickoff, projection_observed_at=kickoff - pd.Timedelta(hours=1))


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
        def build(load_seasons, *, schedule):
            self.loads.append(load_seasons)
            data = pd.concat([self.built[name](s) for s in load_seasons], ignore_index=True)
            return with_fantasy_timing(data, schedule) if name == FANTASY else data
        return build

    def path(self, name, season):
        return f'{self.root}/{name}/{season}.parquet'

    def seed(self):
        for name, make in [(GAMES, games), (FANTASY, fantasy)]:
            os.makedirs(f'{self.root}/{name}')
            make(2025).drop(columns='edge_game_id', errors='ignore').to_parquet(self.path(name, 2025))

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
        self.built[GAMES] = lambda s: games(s).assign(home_team=[' ', 'BUF', 'SF'])
        self.assert_stops(GAMES, 'blank')

    def test_blank_rank(self):
        self.seed()
        self.built[GAMES] = lambda s: games(s).assign(home_net_rank=[None if s == 2026 else 1.0, 2.0, 3.0])
        self.assert_stops(GAMES, 'home_net_rank')

    def test_sparse_feature_may_be_blank_in_some_games_but_not_all(self):
        self.seed()
        sparse = lambda s: games(s).assign(home_avg_offensive_penalty=[None, None, 1.0])
        sparse(2025).to_parquet(self.path(GAMES, 2025))
        self.built[GAMES] = sparse
        self.assert_stops(GAMES, 'home_avg_offensive_penalty')

    def test_fresh_game_waiting_for_stats_is_saved_and_listed(self):
        self.seed()
        self.schedule = schedule(gameday=days_ago(2))
        self.built[GAMES] = lambda s: games(s).assign(home_avg_points_offense=[None, 21.0, 22.0], home_net_rank=[None, 2.0, 3.0])
        with mock.patch('builtins.print') as printed:
            runner.main(self.root)
        self.assertIn('Waiting for stats: week 1 DEN at KC', ' '.join(str(c) for c in printed.call_args_list))
        self.assertTrue(os.path.exists(self.path(GAMES, 2026)))

    def test_three_day_old_game_with_blanks_stops(self):
        self.seed()
        self.schedule = schedule(gameday=days_ago(3))
        self.built[GAMES] = lambda s: games(s).assign(home_avg_points_offense=[None, 21.0, 22.0])
        self.assert_stops(GAMES, 'home_avg_points_offense')

    def test_fresh_game_with_a_wrong_score_still_stops(self):
        self.seed()
        self.schedule = schedule(gameday=days_ago(0))
        self.built[GAMES] = lambda s: games(s).assign(actual_home_score=[21.0, 17.0, None])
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
        self.assert_stops(GAMES, 'coverage differs from schedule')

    def test_wrong_score(self):
        self.seed()
        self.built[GAMES] = lambda s: games(s).assign(actual_home_score=[21.0, 17.0, None])
        self.assert_stops(GAMES, 'missing or has the wrong score')

    def test_blank_team_feature(self):
        self.seed()
        self.built[GAMES] = lambda s: games(s).assign(home_avg_points_offense=[None, 21.0, 22.0])
        self.assert_stops(GAMES, 'home_avg_points_offense')

    def test_failed_check_keeps_the_old_file(self):
        self.seed()
        runner.main(self.root)
        old = self.read_bytes(GAMES, 2026)
        self.built[GAMES] = lambda s: games(s).iloc[1:]
        with self.assertRaises(Exception):
            runner.main(self.root)
        self.assertEqual(old, self.read_bytes(GAMES, 2026))

    def test_repeat_run_recovers_whole_observations_and_missing_player_row(self):
        self.seed()
        self.built[FANTASY] = lambda s: fantasy(s).assign(ecr=[4, None], best=[3, None], scrape_date=[days_ago(11), None])
        runner.main(self.root)
        original = pd.read_parquet(self.path(FANTASY, 2026)).set_index('espn_id')

        self.built[FANTASY] = lambda s: fantasy(s).assign(
            projected_points=[10.0, 11.0], ecr=[7, None], scrape_date=[days_ago(12), None]
        ).head(1)
        runner.main(self.root)
        refreshed = pd.read_parquet(self.path(FANTASY, 2026)).set_index('espn_id')
        self.assertEqual(refreshed.loc[1, 'projected_points'], 10.0)
        self.assertEqual(refreshed.loc[1, ['ecr', 'best', 'scrape_date']].tolist(), [4, 3, days_ago(11)])
        pd.testing.assert_series_equal(refreshed.loc[2], original.loc[2], check_dtype=False)

    def test_newer_eligible_ecr_keeps_its_optional_blank(self):
        self.seed()
        self.built[FANTASY] = lambda s: fantasy(s).assign(
            ecr=[4, None], best=[3, None], scrape_date=[days_ago(12), None]
        )
        runner.main(self.root)
        self.built[FANTASY] = lambda s: fantasy(s).assign(ecr=[7, None], scrape_date=[days_ago(11), None])
        runner.main(self.root)
        refreshed = pd.read_parquet(self.path(FANTASY, 2026)).set_index('espn_id')
        self.assertEqual(refreshed.loc[1, 'ecr'], 7)
        self.assertTrue(pd.isna(refreshed.loc[1, 'best']))
        self.assertEqual(refreshed.loc[1, 'scrape_date'], days_ago(11))

    def test_fantasy_recovery_respects_both_kickoffs(self):
        self.seed()
        runner.main(self.root)
        previous = pd.read_parquet(self.path(FANTASY, 2026)).set_index('espn_id')
        self.schedule = self.schedule.assign(gametime=['14:00', '11:00', '13:00'])
        self.built[FANTASY] = lambda s: fantasy(s).assign(projected_points=[None, None])
        runner.main(self.root)
        refreshed = pd.read_parquet(self.path(FANTASY, 2026)).set_index('espn_id')
        self.assertEqual(refreshed.loc[1, 'kickoff'], previous.loc[1, 'kickoff'] + pd.Timedelta(hours=1))
        self.assertEqual(refreshed.loc[1, 'projection_observed_at'], previous.loc[1, 'projection_observed_at'])
        self.assertEqual(refreshed.loc[1, 'projected_points'], 9.0)
        self.assertTrue(pd.isna(refreshed.loc[2, 'projected_points']))

    def test_fantasy_recovery_does_not_overwrite_a_changed_team(self):
        self.seed()
        runner.main(self.root)
        self.built[FANTASY] = lambda s: fantasy(s).assign(team=['BUF', 'BUF'], projected_points=[None, 8.0])
        runner.main(self.root)
        refreshed = pd.read_parquet(self.path(FANTASY, 2026)).set_index('espn_id')
        self.assertEqual(refreshed.loc[1, 'team'], 'BUF')
        self.assertTrue(pd.isna(refreshed.loc[1, 'projected_points']))

    def test_fantasy_recovery_does_not_duplicate_a_remapped_player(self):
        self.seed()
        runner.main(self.root)
        self.built[FANTASY] = lambda s: fantasy(s).assign(espn_id=[3, 2], projected_points=[10.0, 8.0])
        runner.main(self.root)
        refreshed = pd.read_parquet(self.path(FANTASY, 2026)).set_index('espn_id')
        self.assertEqual(set(refreshed.index), {2, 3})
        self.assertEqual(refreshed.loc[3, 'projected_points'], 10.0)

    def test_fantasy_recovery_carries_a_missing_projection_to_the_new_alias(self):
        self.seed()
        runner.main(self.root)
        previous = pd.read_parquet(self.path(FANTASY, 2026)).set_index('espn_id')
        self.built[FANTASY] = lambda s: fantasy(s).assign(espn_id=[3, 2], projected_points=[None, 8.0])
        runner.main(self.root)
        refreshed = pd.read_parquet(self.path(FANTASY, 2026)).set_index('espn_id')
        self.assertEqual(set(refreshed.index), {2, 3})
        self.assertEqual(refreshed.loc[3, 'projected_points'], 9.0)
        self.assertEqual(refreshed.loc[3, 'projection_observed_at'], previous.loc[1, 'projection_observed_at'])

    def test_fantasy_recovery_does_not_require_a_legacy_snapshot(self):
        self.seed()
        fantasy(2026).to_parquet(self.path(FANTASY, 2026))
        self.built[FANTASY] = lambda s: fantasy(s).iloc[1:]
        runner.main(self.root)
        self.assertEqual(pd.read_parquet(self.path(FANTASY, 2026)).espn_id.tolist(), [2])

    def test_finished_game_without_a_line_remains_on_schedule(self):
        self.seed()
        runner.main(self.root)
        saved = pd.read_parquet(self.path(GAMES, 2026))
        self.assertEqual(saved.home_team.tolist(), ['KC', 'BUF', 'SF'])

    def test_pending_outcome_blocks_publication(self):
        self.seed()
        self.built[GAMES] = lambda s: games(s).assign(actual_away_team_win=[False, False, False])
        self.assert_stops(GAMES, 'unplayed game has an outcome')

    def test_wrong_permanent_game_id_blocks_publication(self):
        self.seed()
        self.built[GAMES] = lambda s: games(s).assign(edge_game_id=['other', 'tep-nfl-espn-12', 'tep-nfl-espn-13'])
        self.assert_stops(GAMES, 'IDs differ from the schedule')


class FantasyRowsTest(unittest.TestCase):
    def setUp(self):
        # nflverse expresses an overseas kickoff in Eastern time.
        self.schedule = schedule(gameday='2026-10-08', gametime=['20:15', '09:30', '13:00'])
        self.reference = fantasy(2025)
        self.rows = with_fantasy_timing(fantasy(2026), self.schedule)

    def test_eligible_observations_are_published(self):
        rows = self.rows.assign(ecr=[3, 7], scrape_date='2026-10-07')
        check_fantasy(rows, self.reference, self.schedule)

    def test_reject_unproven_pregame_values(self):
        cases = {
            'ESPN': self.rows.assign(projection_observed_at=self.rows.kickoff),
            'Watson': self.rows.assign(projection_score=6.0, data_timestamp='2026-10-08T09:00:00+01:00'),
            'ECR': self.rows.assign(ecr=1, scrape_date='2026-10-08'),
        }
        for source, rows in cases.items():
            with self.subTest(source=source), self.assertRaisesRegex(ValueError, source):
                check_fantasy(rows, self.reference, self.schedule)

    def test_reject_kickoff_for_wrong_team(self):
        with self.assertRaisesRegex(ValueError, 'scheduled team game'):
            check_fantasy(self.rows.assign(team=['BUF', 'KC']), self.reference, self.schedule)

    def test_reject_duplicate_gsis_for_different_provider_ids(self):
        with self.assertRaisesRegex(ValueError, 'repeated GSIS'):
            check_fantasy(self.rows.assign(player_id='00-1'), self.reference, self.schedule)


if __name__ == '__main__':
    unittest.main()
