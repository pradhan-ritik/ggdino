from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pytest

from calibration import CalibrationResult, PixelBox, calibrate, convert_to_gray, load_template
from vision import StripLayout, detect_obstacles

FIXTURES_DIRECTORY = Path(__file__).parent / "fixtures"
SIZE_TOLERANCE_GAME_UNITS = 2.0
SMALL_CACTUS_HEIGHT_GAME_UNITS = 26.8
LARGE_CACTUS_HEIGHT_GAME_UNITS = 41.8
LAYOUT_SOURCE_BY_SCALE = {
    "2_02": "dark_theme_cactus_small_single_2_02_px_per_unit.png",
    "1_19": "dark_theme_cactus_small_single_1_19_px_per_unit.png",
}


@dataclass(frozen=True)
class MeasuredCactus:
    left_pixels: int
    width_game_units: float
    height_game_units: float


MEASURED_CACTI_BY_FIXTURE = {
    "dark_theme_cactus_small_single_2_02_px_per_unit.png": [MeasuredCactus(705, 14.8, SMALL_CACTUS_HEIGHT_GAME_UNITS)],
    "dark_theme_cactus_small_pair_dino_jumping_2_02_px_per_unit.png": [MeasuredCactus(633, 31.7, SMALL_CACTUS_HEIGHT_GAME_UNITS)],
    "dark_theme_cactus_small_triple_2_02_px_per_unit.png": [MeasuredCactus(576, 49.0, SMALL_CACTUS_HEIGHT_GAME_UNITS)],
    "dark_theme_cactus_large_single_2_02_px_per_unit.png": [MeasuredCactus(729, 23.3, LARGE_CACTUS_HEIGHT_GAME_UNITS)],
    "dark_theme_cactus_large_pair_2_02_px_per_unit.png": [MeasuredCactus(729, 48.0, LARGE_CACTUS_HEIGHT_GAME_UNITS)],
    "dark_theme_cactus_large_triple_2_02_px_per_unit.png": [MeasuredCactus(673, 72.7, LARGE_CACTUS_HEIGHT_GAME_UNITS)],
    "dark_theme_cactus_large_then_small_2_02_px_per_unit.png": [
        MeasuredCactus(326, 23.3, LARGE_CACTUS_HEIGHT_GAME_UNITS),
        MeasuredCactus(967, 14.8, SMALL_CACTUS_HEIGHT_GAME_UNITS),
    ],
    "dark_theme_cactus_small_single_1_19_px_per_unit.png": [MeasuredCactus(540, 14.3, SMALL_CACTUS_HEIGHT_GAME_UNITS)],
    "dark_theme_cactus_small_triple_1_19_px_per_unit.png": [MeasuredCactus(283, 48.7, SMALL_CACTUS_HEIGHT_GAME_UNITS)],
    "dark_theme_cactus_large_single_1_19_px_per_unit.png": [MeasuredCactus(502, 22.7, LARGE_CACTUS_HEIGHT_GAME_UNITS)],
    "dark_theme_cactus_mixed_group_1_19_px_per_unit.png": [MeasuredCactus(411, 73.0, LARGE_CACTUS_HEIGHT_GAME_UNITS)],
    "dark_theme_cactus_small_then_small_pair_1_19_px_per_unit.png": [
        MeasuredCactus(221, 15.1, SMALL_CACTUS_HEIGHT_GAME_UNITS),
        MeasuredCactus(530, 31.9, SMALL_CACTUS_HEIGHT_GAME_UNITS),
    ],
}


@pytest.fixture(scope="module")
def layouts_by_scale() -> dict[str, StripLayout]:
    template = load_template()
    layouts = {}
    for scale_name, file_name in LAYOUT_SOURCE_BY_SCALE.items():
        calibration = calibrate(cv2.imread(str(FIXTURES_DIRECTORY / file_name)), template)
        assert calibration is not None
        layouts[scale_name] = build_layout(calibration)
    return layouts


def build_layout(calibration: CalibrationResult) -> StripLayout:
    return StripLayout(dino_box=calibration.dino_box, scan_area=calibration.scan_area, pixels_per_game_unit=calibration.pixels_per_game_unit)


def find_scale_name(file_name: str) -> str:
    return next(scale_name for scale_name in LAYOUT_SOURCE_BY_SCALE if scale_name in file_name)


def load_gray_frame(file_name: str, is_night_mode: bool) -> np.ndarray:
    gray_frame = convert_to_gray(cv2.imread(str(FIXTURES_DIRECTORY / file_name)))
    return 255 - gray_frame if is_night_mode else gray_frame


@pytest.mark.parametrize("file_name", sorted(MEASURED_CACTI_BY_FIXTURE))
@pytest.mark.parametrize("is_night_mode", [False, True])
def test_cacti_match_hand_measurements(layouts_by_scale: dict[str, StripLayout], file_name: str, is_night_mode: bool) -> None:
    layout = layouts_by_scale[find_scale_name(file_name)]
    obstacles = detect_obstacles(load_gray_frame(file_name, is_night_mode), layout)
    measured_cacti = MEASURED_CACTI_BY_FIXTURE[file_name]
    assert len(obstacles) == len(measured_cacti)
    for obstacle, measured in zip(obstacles, measured_cacti):
        expected_distance_game_units = (measured.left_pixels - layout.dino_box.right) / layout.pixels_per_game_unit
        assert obstacle.distance_game_units == pytest.approx(expected_distance_game_units, abs=SIZE_TOLERANCE_GAME_UNITS)
        assert obstacle.width_game_units == pytest.approx(measured.width_game_units, abs=SIZE_TOLERANCE_GAME_UNITS)
        assert obstacle.height_game_units == pytest.approx(measured.height_game_units, abs=SIZE_TOLERANCE_GAME_UNITS)
        assert obstacle.bottom_above_ground_game_units == 0
        assert not obstacle.is_cut_off_by_scan_edge


def test_obstacles_are_ordered_nearest_first(layouts_by_scale: dict[str, StripLayout]) -> None:
    file_name = "dark_theme_cactus_large_then_small_2_02_px_per_unit.png"
    obstacles = detect_obstacles(load_gray_frame(file_name, False), layouts_by_scale["2_02"])
    distances = [obstacle.distance_game_units for obstacle in obstacles]
    assert distances == sorted(distances)


def test_cactus_entering_at_scan_edge_is_marked_cut_off() -> None:
    pixels_per_game_unit = 2.0
    background_level = 33
    sprite_level = 172
    strip = np.full((220, 600), background_level, dtype=np.uint8)
    dino_box = PixelBox(left=0, top=120, width=88, height=94)
    strip[dino_box.top : dino_box.bottom, dino_box.left : dino_box.right] = sprite_level
    ground_line_y_pixels = dino_box.bottom - 14
    strip[ground_line_y_pixels : ground_line_y_pixels + 2, :] = sprite_level
    strip[ground_line_y_pixels - 70 : ground_line_y_pixels, 580:600] = sprite_level
    layout = StripLayout(dino_box=dino_box, scan_area=PixelBox(left=0, top=14, width=600, height=200), pixels_per_game_unit=pixels_per_game_unit)
    obstacles = detect_obstacles(strip, layout)
    assert len(obstacles) == 1
    assert obstacles[0].is_cut_off_by_scan_edge
    assert obstacles[0].distance_game_units == pytest.approx((580 - 88) / pixels_per_game_unit)
    assert obstacles[0].height_game_units == pytest.approx(35.0)


def test_empty_strip_has_no_obstacles(layouts_by_scale: dict[str, StripLayout]) -> None:
    gray_frame = load_gray_frame("dark_theme_running_stars_clouds_1_19_px_per_unit.png", False)
    assert detect_obstacles(gray_frame, layouts_by_scale["1_19"]) == []
