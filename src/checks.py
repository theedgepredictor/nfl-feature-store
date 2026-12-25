"""Checks a season's feature store before it replaces the saved file. Any failure raises."""

GAME_KEYS = ['season', 'week', 'home_team', 'away_team']
FANTASY_KEYS = ['season', 'week', 'espn_id']


def finished_games(schedule):
    return schedule[schedule.home_score.notna() & schedule.away_score.notna()]


def check_shape(df, reference, keys):
    if df[keys].isna().any().any():
        raise ValueError(f'blank values in keys {keys}')
    if df.duplicated(keys).any():
        raise ValueError(f'repeated keys {keys}')
    if set(df.columns) != set(reference.columns):
        raise ValueError(f'columns differ from last season: missing {sorted(set(reference.columns) - set(df.columns))}, '
                         f'new {sorted(set(df.columns) - set(reference.columns))}')


def check_games(df, reference, schedule):
    check_shape(df, reference, GAME_KEYS)

    finished = finished_games(schedule)
    no_line = finished.spread_line.isna() | finished.total_line.isna()
    for game in finished[no_line].itertuples():
        print(f'    Left out, no betting line: week {game.week} {game.away_team} at {game.home_team}')

    saved = finished[~no_line].merge(df, on=GAME_KEYS, how='left')
    wrong = saved[~((saved.actual_home_score == saved.home_score).fillna(False).astype(bool)
                    & (saved.actual_away_score == saved.away_score).fillna(False).astype(bool))]
    if len(wrong):
        raise ValueError(f'a finished game is missing or has the wrong score ({len(wrong)}):\n{wrong[GAME_KEYS]}')

    # Team features are the offense/defense columns that last season had filled in every game.
    features = [c for c in df.columns if c.endswith(('_offense', '_defense')) and reference[c].notna().all()]
    blank = [c for c in features if saved[c].isna().any()]
    if blank:
        raise ValueError(f'blank team features in finished games: {blank[:10]}')


def check_fantasy(df, reference, schedule):
    check_shape(df, reference, FANTASY_KEYS)
