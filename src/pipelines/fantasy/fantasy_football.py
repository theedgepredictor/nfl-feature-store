from nfl_data_loader.api.sources.events.games.games import get_schedules
from nfl_data_loader.workflows.components.players.fantasy import PlayerFantasyComponent


def make_fantasy_feature_store(load_seasons, *, schedule=None):
    if schedule is None:
        schedule = get_schedules(load_seasons, 'REG')
    return PlayerFantasyComponent(load_seasons, schedule=schedule).df
