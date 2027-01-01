import os
import tempfile

from nfl_data_loader.api.sources.events.games.games import get_schedules
from nfl_data_loader.utils.utils import find_year_for_season, get_dataframe, put_dataframe

from src.checks import check_fantasy, check_games, finished_games
from src.pipelines.events.event_regular_season_game import make_event_regular_season_feature_store
from src.pipelines.fantasy.fantasy_football import make_fantasy_feature_store
#from src.pipelines.players.player_regular_season_game import make_off_player_regular_season_feature_store

event_meta = {
    "name":'event/regular_season_game',
    "obj": make_event_regular_season_feature_store,
    "check": check_games
    }
"""
player_off = {
    "name":'player/off/regular_season_game',
    "start_season": 2002,
    "obj": make_off_player_regular_season_feature_store
    }
"""
fantasy = {
    "name":'player/fantasy',
    "obj": make_fantasy_feature_store,
    "check": check_fantasy
    }
FEATURE_STORE_METAS = [
    event_meta,
    #player_off,
    fantasy
]



def main(root_path='./data/feature_store'):
    """Write the current season only. Last season is loaded for averages and is never rewritten."""
    season = find_year_for_season()

    # History is not rebuilt here, so last season's file has to exist.
    references = {}
    for meta in FEATURE_STORE_METAS:
        path = f"{root_path}/{meta['name']}/{season - 1}.parquet"
        if not os.path.exists(path):
            raise FileNotFoundError(f"{path} is missing; not rebuilding history")
        references[meta['name']] = get_dataframe(path)

    seasons = [season - 1, season]
    all_games = get_schedules(seasons, 'REG')
    schedule = all_games[all_games.season.eq(season)]
    if finished_games(schedule).empty:
        print(f"No finished {season} games yet; nothing written")
        return

    # Check every store before writing any, so a failed run changes nothing.
    checked = {}
    for meta in FEATURE_STORE_METAS:
        name = meta['name']
        print(f"Running Feature Store: {name} for {season} (loads: {season - 1}-{season})")
        fs_df = meta['obj'](seasons, schedule=all_games)
        fs_df = fs_df[fs_df.season == season].copy()
        previous_path = f"{root_path}/{name}/{season}.parquet"
        previous = {}
        if name == fantasy['name'] and os.path.exists(previous_path):
            previous['previous'] = get_dataframe(previous_path)
        meta['check'](fs_df, references[name], schedule, **previous)
        print(f"Adds: {round(fs_df.memory_usage(deep=True).sum() / (1024 ** 2), 2)} MB to the Feature Store")
        checked[name] = fs_df

    # Write beside the old files first, so an interrupted write cannot damage them.
    with tempfile.TemporaryDirectory(dir=root_path) as tmp:
        for name, fs_df in checked.items():
            put_dataframe(fs_df, f"{tmp}/{name}/{season}.parquet")
        for name in checked:
            os.replace(f"{tmp}/{name}/{season}.parquet", f"{root_path}/{name}/{season}.parquet")

if __name__ == '__main__':
    main()
