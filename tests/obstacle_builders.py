from dataclasses import replace

from calibration import PixelBox
from vision import Obstacle, ObstacleKind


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


def make_bird(kind: ObstacleKind, distance_game_units: float) -> Obstacle:
    bottom_by_kind = {ObstacleKind.LOW_BIRD: 4, ObstacleKind.MID_BIRD: 29, ObstacleKind.HIGH_BIRD: 55}
    bird = make_obstacle(distance_game_units, 42, 26, bottom_by_kind[kind])
    return replace(bird, kind=kind)
