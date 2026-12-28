from pathlib import Path

import cv2
import pytest

from calibration import PixelBox, convert_to_gray
from vision import ObstacleKind, StripLayout, detect_obstacles

FIXTURES_DIRECTORY = Path(__file__).parent / "fixtures"
STRIP_LAYOUT = StripLayout(
    dino_box=PixelBox(left=12, top=118, width=88, height=94),
    scan_area=PixelBox(left=12, top=12, width=1150, height=200),
    pixels_per_game_unit=2.0,
)
SMALL_PAIR_SIZE = (32, 27)
SIZE_TOLERANCE_GAME_UNITS = 2.0


@pytest.mark.parametrize("moon_level", [239, 214, 182])
def test_cactus_is_seen_while_the_moon_is_above_the_dino(moon_level: int) -> None:
    strip_path = FIXTURES_DIRECTORY / f"real_night_strip_moon_level_{moon_level}_above_dino_2_00_px_per_unit.png"
    [obstacle] = detect_obstacles(convert_to_gray(cv2.imread(str(strip_path))), STRIP_LAYOUT)
    assert obstacle.kind == ObstacleKind.CACTUS
    assert (obstacle.width_game_units, obstacle.height_game_units) == pytest.approx(SMALL_PAIR_SIZE, abs=SIZE_TOLERANCE_GAME_UNITS)
