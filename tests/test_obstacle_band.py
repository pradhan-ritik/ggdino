from pathlib import Path

import cv2
import numpy as np
import pytest

import config
from calibration import CalibrationResult, PixelBox, calibrate, convert_to_gray, load_template
from vision import StripLayout, build_obstacle_band_mask, compute_obstacle_band

FIXTURES_DIRECTORY = Path(__file__).parent / "fixtures"
FRAMES_WITHOUT_OBSTACLES = (
    "dark_theme_running_window_1156px_wide.png",
    "dark_theme_running_stars_clouds_1_19_px_per_unit.png",
)
LARGE_THEN_SMALL_FRAME = "dark_theme_cactus_large_then_small_2_02_px_per_unit.png"
LARGE_THEN_SMALL_CACTUS_COLUMNS_PIXELS = ((326, 372), (967, 996))
COLUMN_TOLERANCE_PIXELS = 2


@pytest.fixture(scope="module")
def template() -> np.ndarray:
    return load_template()


def load_frame(file_name: str, is_night_mode: bool = False) -> np.ndarray:
    frame = cv2.imread(str(FIXTURES_DIRECTORY / file_name))
    return 255 - frame if is_night_mode else frame


def build_layout(calibration: CalibrationResult) -> StripLayout:
    return StripLayout(dino_box=calibration.dino_box, scan_area=calibration.scan_area, pixels_per_game_unit=calibration.pixels_per_game_unit)


def build_band_mask(frame: np.ndarray, template: np.ndarray) -> tuple[np.ndarray, PixelBox]:
    calibration = calibrate(frame, template)
    assert calibration is not None
    layout = build_layout(calibration)
    obstacle_band = compute_obstacle_band(layout)
    assert obstacle_band is not None
    return build_obstacle_band_mask(convert_to_gray(frame), obstacle_band, layout), obstacle_band


@pytest.mark.parametrize("file_name", FRAMES_WITHOUT_OBSTACLES)
@pytest.mark.parametrize("is_night_mode", [False, True])
def test_stars_moon_clouds_score_and_ground_leave_band_empty(template: np.ndarray, file_name: str, is_night_mode: bool) -> None:
    band_mask, _ = build_band_mask(load_frame(file_name, is_night_mode), template)
    assert not band_mask.any()


@pytest.mark.parametrize("is_night_mode", [False, True])
def test_band_keeps_cacti_and_drops_ground_bumps(template: np.ndarray, is_night_mode: bool) -> None:
    band_mask, obstacle_band = build_band_mask(load_frame(LARGE_THEN_SMALL_FRAME, is_night_mode), template)
    occupied_columns = np.nonzero(band_mask.any(axis=0))[0] + obstacle_band.left
    for column in occupied_columns:
        assert any(
            first - COLUMN_TOLERANCE_PIXELS <= column <= last + COLUMN_TOLERANCE_PIXELS
            for first, last in LARGE_THEN_SMALL_CACTUS_COLUMNS_PIXELS
        )
    for first, last in LARGE_THEN_SMALL_CACTUS_COLUMNS_PIXELS:
        assert np.any((occupied_columns >= first) & (occupied_columns <= last))


def test_band_starts_after_dino_and_stops_above_ground_texture() -> None:
    pixels_per_game_unit = 2.0
    layout = StripLayout(
        dino_box=PixelBox(left=10, top=106, width=88, height=94),
        scan_area=PixelBox(left=10, top=0, width=1200, height=200),
        pixels_per_game_unit=pixels_per_game_unit,
    )
    obstacle_band = compute_obstacle_band(layout)
    clearance_pixels = round(config.OBSTACLE_BAND_BOTTOM_ABOVE_DINO_BOTTOM_GAME_UNITS * pixels_per_game_unit)
    assert obstacle_band == PixelBox(left=98, top=0, width=1112, height=200 - clearance_pixels)
