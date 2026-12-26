from calibration import PixelBox
from vision import Obstacle


def make_obstacle(
    distance_game_units: float, width_game_units: float = 15, height_game_units: float = 27, bottom_above_ground_game_units: float = 0
) -> Obstacle:
    return Obstacle(
        box=PixelBox(left=0, top=0, width=1, height=1),
        distance_game_units=distance_game_units,
        width_game_units=width_game_units,
        height_game_units=height_game_units,
        bottom_above_ground_game_units=bottom_above_ground_game_units,
        is_cut_off_by_scan_edge=False,
    )
