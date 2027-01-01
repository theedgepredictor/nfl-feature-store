from nfl_data_loader.api.sources.events.games.games import get_schedules
from nfl_data_loader.workflows.components.events.game import GameComponent
from nfl_data_loader.workflows.components.teams.team import TeamComponent
from nfl_data_loader.workflows.transforms.events.ranks import make_rank_cols


GAME_KEYS = ['season', 'week', 'away_team', 'home_team']


def make_event_regular_season_feature_store(load_seasons, *, schedule=None):
    if schedule is None:
        schedule = get_schedules(load_seasons, 'REG')
    games = GameComponent(load_seasons, season_type='REG', schedule=schedule).df
    teams = TeamComponent(load_seasons, season_type='REG', schedule=schedule).df

    for side in ('home', 'away'):
        keys = [f'{side}_team', 'season', 'week']
        features = teams.rename(columns={
            column: f'{side}_{column}' for column in teams if column not in ('team', 'season', 'week')
        }).rename(columns={'team': f'{side}_team'})
        games = games.merge(features, on=keys, how='left', validate='one_to_one')

    ranks = make_rank_cols(games.copy())
    return games.merge(ranks, on=GAME_KEYS, how='left', validate='one_to_one')
