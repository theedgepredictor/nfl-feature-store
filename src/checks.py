"""Checks a season's feature store before it replaces the saved file. Any failure raises."""
import pandas as pd

GAME_KEYS = ['season', 'week', 'home_team', 'away_team']
FANTASY_KEYS = ['season', 'week', 'espn_id']
STATS_WAIT_DAYS = 2
TEAM_FEATURES = ('_offense', '_defense', '_rank', '_penalty', '_penalty_yards')


def finished_games(schedule):
    return schedule[schedule.home_score.notna() & schedule.away_score.notna()]


def check_shape(df, reference, keys):
    if df[keys].isna().any().any() or df[keys].astype(str).apply(lambda col: col.str.strip() == '').any().any():
        raise ValueError(f'blank values in keys {keys}')
    if df.duplicated(keys).any():
        raise ValueError(f'repeated keys {keys}')
    if set(df.columns) != set(reference.columns):
        raise ValueError(f'columns differ from last season: missing {sorted(set(reference.columns) - set(df.columns))}, '
                         f'new {sorted(set(df.columns) - set(reference.columns))}')


def check_games(df, reference, schedule):
    check_shape(df.drop(columns='edge_game_id', errors='ignore'),
                reference.drop(columns='edge_game_id', errors='ignore'), GAME_KEYS)
    if 'espn' in schedule:
        check_shape(df, df, ['edge_game_id'])
    coverage = schedule[GAME_KEYS].merge(df[GAME_KEYS], on=GAME_KEYS, how='outer', indicator=True)
    missing = coverage[coverage['_merge'].ne('both')]
    if not missing.empty:
        raise ValueError(f'game coverage differs from schedule:\n{missing}')

    pending = schedule.loc[schedule[['home_score', 'away_score']].isna().any(axis=1), GAME_KEYS]
    outcomes = [column for column in df if column.startswith('actual_')]
    if pending.merge(df, on=GAME_KEYS)[outcomes].notna().any().any():
        raise ValueError('an unplayed game has an outcome')

    finished = finished_games(schedule)
    saved = finished.merge(df, on=GAME_KEYS, how='left')
    wrong = saved[~((saved.actual_home_score == saved.home_score).fillna(False).astype(bool)
                    & (saved.actual_away_score == saved.away_score).fillna(False).astype(bool))]
    if len(wrong):
        raise ValueError(f'a finished game is missing or has the wrong score ({len(wrong)}):\n{wrong[GAME_KEYS]}')

    # A feature last season had in every game must be in every game now. A sparse one must not vanish entirely.
    # Scores are published before play stats, so a game this recent may still be waiting for them.
    today = pd.Timestamp.now(tz='America/New_York').tz_localize(None).normalize()
    recent = (today - pd.to_datetime(saved.gameday)).dt.days <= STATS_WAIT_DAYS
    features = [c for c in df.columns if c.endswith(TEAM_FEATURES)]
    empty = saved[features].isna()
    filled_last_season = [c for c in features if reference[c].notna().all()]
    for game in saved[recent & empty[filled_last_season].any(axis=1)].itertuples():
        print(f'    Waiting for stats: week {game.week} {game.away_team} at {game.home_team}')

    empty = empty[~recent]
    lost = [c for c in features if (empty[c].any() if c in filled_last_season else len(empty) and empty[c].all())]
    if lost:
        raise ValueError(f'blank team features {lost[:5]} in finished games:\n'
                         f'{saved.loc[empty.index[empty[lost].any(axis=1)], GAME_KEYS]}')


def check_fantasy(df, reference, schedule):
    check_shape(df, reference, FANTASY_KEYS)
    # The loader returns an empty table when a fetch fails.
    missing = sorted(set(finished_games(schedule).week) - set(df.week))
    if missing:
        raise ValueError(f'fantasy has no rows for finished weeks {missing}')
