"""Checks a season's feature store before it replaces the saved file. Any failure raises."""
import pandas as pd

from nfl_data_loader.api.sources.events.games.games import edge_game_ids, schedule_kickoff
from nfl_data_loader.api.sources.players.adv.fantasy.watson import WATSON_SCHEMA
from nfl_data_loader.workflows.transforms.players.fantasy import PROJECTION_METADATA, provider_timestamp

GAME_KEYS = ['season', 'week', 'home_team', 'away_team']
FANTASY_KEYS = ['season', 'week', 'espn_id']
FANTASY_TEAM_KEYS = ['season', 'week', 'team']
FANTASY_TIMING = {'kickoff', 'projection_observed_at'}
ECR_COLUMNS = {'mergename', 'fp_page', 'ecr', 'sd', 'best', 'worst', 'player_owned_avg',
               'player_owned_espn', 'player_owned_yahoo', 'rank_delta', 'scrape_date'}
STATS_WAIT_DAYS = 2
TEAM_FEATURES = ('_offense', '_defense', '_rank', '_penalty', '_penalty_yards')


def finished_games(schedule):
    return schedule[schedule.home_score.notna() & schedule.away_score.notna()]


def check_shape(df, reference, keys, *, additions=()):
    if df[keys].isna().any().any() or df[keys].astype(str).apply(lambda col: col.str.strip() == '').any().any():
        raise ValueError(f'blank values in keys {keys}')
    if df.duplicated(keys).any():
        raise ValueError(f'repeated keys {keys}')
    expected = set(reference.columns).union(additions)
    if set(df.columns) != expected:
        raise ValueError(f'columns differ from expected schema: missing {sorted(expected - set(df.columns))}, '
                         f'new {sorted(set(df.columns) - expected)}')


def check_games(df, reference, schedule):
    check_shape(df, reference, GAME_KEYS, additions=('edge_game_id',))
    check_shape(df, df, ['edge_game_id'])
    expected = schedule[GAME_KEYS].assign(expected_id=edge_game_ids(schedule))
    coverage = expected.merge(df[[*GAME_KEYS, 'edge_game_id']], on=GAME_KEYS, how='outer',
                              indicator=True, validate='one_to_one')
    missing = coverage[coverage['_merge'].ne('both')]
    if not missing.empty:
        raise ValueError(f'game coverage differs from schedule:\n{missing}')
    if not coverage.edge_game_id.eq(coverage.expected_id).fillna(False).all():
        raise ValueError('permanent game IDs differ from the schedule')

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


def fantasy_observations(rows, kickoff):
    metadata = PROJECTION_METADATA | {'kickoff', 'projection_observed_at'}
    espn = set(rows).difference(metadata, WATSON_SCHEMA, ECR_COLUMNS, {'expected_kickoff'})
    ecr_day = pd.to_datetime(rows.scrape_date, format='%Y-%m-%d', errors='coerce')
    ecr_upper = (ecr_day + pd.Timedelta(days=1)).dt.tz_localize('America/New_York').dt.tz_convert('UTC')
    projected_at = provider_timestamp(rows.projection_observed_at)
    return (
        ('ESPN', sorted(espn | {'projection_observed_at'}), projected_at, projected_at.lt(kickoff)),
        ('ECR', sorted(ECR_COLUMNS.intersection(rows)), ecr_upper, ecr_upper.le(kickoff)),
    )


def check_fantasy(df, reference, schedule):
    check_shape(df, reference, FANTASY_KEYS, additions=FANTASY_TIMING)
    known_player = df.player_id.notna()
    if df[known_player].duplicated(['season', 'week', 'player_id']).any():
        raise ValueError('repeated GSIS player-week')

    missing = sorted(set(finished_games(schedule).week) - set(df.week))
    if missing:
        raise ValueError(f'fantasy has no rows for finished weeks {missing}')

    rows = df.merge(fantasy_sides(schedule), on=FANTASY_TEAM_KEYS, how='left', validate='many_to_one')
    kickoff = provider_timestamp(rows.kickoff)
    if not kickoff.eq(rows.expected_kickoff).all():
        raise ValueError('fantasy kickoff differs from the scheduled team game')

    watson_columns = set(WATSON_SCHEMA).intersection(df).difference(PROJECTION_METADATA)
    if rows[sorted(watson_columns)].notna().any().any():
        raise ValueError('Watson fantasy values have no proven pregame observation')
    for source, columns, _, eligible in fantasy_observations(rows, kickoff):
        if (rows[columns].notna().any(axis=1) & ~eligible).any():
            raise ValueError(f'{source} fantasy values have no proven pregame observation')


def fantasy_sides(schedule):
    scheduled = schedule.assign(expected_kickoff=schedule_kickoff(schedule))
    sides = pd.concat([
        scheduled[['season', 'week', f'{side}_team', 'expected_kickoff']].rename(columns={f'{side}_team': 'team'})
        for side in ('home', 'away')
    ], ignore_index=True)
    # Any ambiguous team-week cannot be published, even if the kickoffs agree.
    return sides.drop_duplicates(FANTASY_TEAM_KEYS, keep=False)


def carry_fantasy_observations(df, previous, previous_games, schedule):
    if not FANTASY_TIMING.issubset(previous) or 'edge_game_id' not in previous_games:
        return df

    # Require the same game and matchup even when kickoff changes.
    game_keys = [*GAME_KEYS, 'edge_game_id']
    same_games = schedule.assign(edge_game_id=edge_game_ids(schedule)).merge(
        previous_games[game_keys], on=game_keys, validate='one_to_one'
    )
    same_sides = fantasy_sides(same_games)
    sides = fantasy_sides(schedule).merge(same_sides, on=[*FANTASY_TEAM_KEYS, 'expected_kickoff'])
    prior = previous.merge(sides, on=FANTASY_TEAM_KEYS, validate='many_to_one')
    current = df.set_index(FANTASY_KEYS, verify_integrity=True)
    prior_keys = pd.MultiIndex.from_frame(prior[FANTASY_KEYS])
    alias_keys = [*FANTASY_TEAM_KEYS, 'player_id']
    aliases = df.loc[~current.index.isin(prior_keys) & df.player_id.notna(), [*alias_keys, 'espn_id']]
    aliases = aliases[~aliases.duplicated(alias_keys, keep=False)]
    alias_ids = prior[alias_keys].merge(aliases, on=alias_keys, how='left', validate='many_to_one').espn_id
    # Exact provider matches claim their rows first. A unique same-team GSIS match can claim a new ID.
    remap = ~prior_keys.isin(current.index) & ~prior.duplicated(alias_keys, keep=False) & alias_ids.notna()
    prior['espn_id'] = prior.espn_id.where(~remap, alias_ids)
    prior = prior.set_index(FANTASY_KEYS, verify_integrity=True)
    old_kickoff = provider_timestamp(prior.kickoff)
    prior = prior[old_kickoff.notna() & prior.expected_kickoff.notna()]
    old_kickoff = old_kickoff.loc[prior.index]

    present = prior.index.isin(current.index)
    refreshed = current.reindex(prior.index)
    both_mapped = refreshed.player_id.notna() & prior.player_id.notna()
    same_player = refreshed.player_id.eq(prior.player_id).fillna(False)
    same_team = refreshed.team.eq(prior.team).fillna(False)
    safe = ~present | (same_team & (~both_mapped | same_player))

    # An archived provider ID can have a new alias for the same GSIS player.
    gsis_keys = ['season', 'week', 'player_id']
    mapped = current.reset_index().dropna(subset=['player_id'])
    duplicate_gsis = prior.player_id.notna() & pd.MultiIndex.from_frame(
        prior.reset_index()[gsis_keys]
    ).isin(pd.MultiIndex.from_frame(mapped[gsis_keys]))
    safe &= ~duplicate_gsis | (present & same_player)

    earlier_cutoff = old_kickoff.where(old_kickoff.le(prior.expected_kickoff), prior.expected_kickoff)
    restored = current.copy()
    missing = prior.loc[~present].reindex(columns=current.columns).copy()
    missing['kickoff'] = prior.loc[missing.index, 'expected_kickoff']
    missing.loc[:, list(set(WATSON_SCHEMA).intersection(missing).difference(PROJECTION_METADATA))] = pd.NA
    recovered = pd.Series(False, index=missing.index)
    current_observations = fantasy_observations(refreshed, provider_timestamp(refreshed.kickoff))
    for original, latest in zip(fantasy_observations(prior, earlier_cutoff), current_observations):
        source, columns, observed, eligible = original
        _, _, refreshed_at, refreshed_eligible = latest
        columns = [column for column in columns if column in current]
        # A newer complete observation keeps its own values, including optional blanks.
        metric = 'projected_points' if source == 'ESPN' else 'ecr'
        newer = refreshed_eligible & refreshed[metric].notna() & refreshed_at.gt(observed)
        # Carry the original values and timestamp as one observation.
        lost = prior[columns].notna() & refreshed.reindex(columns=columns).isna()
        recover = safe & eligible & lost.any(axis=1) & ~newer
        existing_keys = prior.index[recover & present]
        missing_keys = prior.index[recover & ~present]
        if not existing_keys.empty:
            restored.loc[existing_keys, columns] = prior.loc[existing_keys, columns]
        missing.loc[~missing.index.isin(missing_keys), columns] = pd.NA
        recovered.loc[missing_keys] = True
        if recover.any():
            print(f'    Fantasy {source} carried forward {recover.sum()} proven player-game observations')

    return pd.concat([restored, missing[recovered]]).reset_index() if recovered.any() else restored.reset_index()
