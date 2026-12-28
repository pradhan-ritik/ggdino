from pathlib import Path

import cv2
import pytest

from calibration import PixelBox, convert_to_gray
from vision import Obstacle, ObstacleKind, StripLayout, detect_obstacles

FIXTURES_DIRECTORY = Path(__file__).parent / "fixtures"
STRIP_LAYOUT = StripLayout(
    dino_box=PixelBox(left=9, top=89, width=65, height=71),
    scan_area=PixelBox(left=9, top=9, width=661, height=151),
    pixels_per_game_unit=1.511,
)
NARROWEST_STRIP_LAYOUT = StripLayout(dino_box=PixelBox(left=8, top=77, width=57, height=61), scan_area=PixelBox(left=8, top=8, width=570, height=130), pixels_per_game_unit=1.298)
LARGE_CACTUS_SIZE = (23, 42)
SIZE_TOLERANCE_GAME_UNITS = 2.0


def detect_in_fixture(scene: str) -> list[Obstacle]:
    strip_path = FIXTURES_DIRECTORY / f"real_night_strip_{scene}_1_51_px_per_unit.png"
    return detect_obstacles(convert_to_gray(cv2.imread(str(strip_path))), STRIP_LAYOUT)


@pytest.mark.parametrize("scene", ["clouds_beside_large_cactus", "cloud_above_large_cactus"])
def test_only_the_cactus_is_detected(scene: str) -> None:
    [obstacle] = detect_in_fixture(scene)
    assert obstacle.kind == ObstacleKind.CACTUS
    assert (obstacle.width_game_units, obstacle.height_game_units) == pytest.approx(LARGE_CACTUS_SIZE, abs=SIZE_TOLERANCE_GAME_UNITS)


@pytest.mark.parametrize("scene", ["clouds_beside_mid_bird", "moon_and_clouds_near_mid_bird"])
def test_only_the_bird_is_detected(scene: str) -> None:
    [obstacle] = detect_in_fixture(scene)
    assert obstacle.kind == ObstacleKind.MID_BIRD


def test_cloud_does_not_merge_with_a_bird_in_the_narrowest_window() -> None:
    strip_path = FIXTURES_DIRECTORY / "real_night_strip_cloud_near_low_bird_1_30_px_per_unit.png"
    obstacles = detect_obstacles(convert_to_gray(cv2.imread(str(strip_path))), NARROWEST_STRIP_LAYOUT)
    assert [obstacle.kind for obstacle in obstacles] == [ObstacleKind.LOW_BIRD]
