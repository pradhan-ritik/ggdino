from pathlib import Path

import cv2
import numpy as np
import pytest

import config
from calibration import (
    CalibrationResult,
    PixelBox,
    calibrate,
    convert_to_gray,
    is_dino_present,
    load_template,
    scale_template_to_calibration,
)
from vision import StripLayout, detect_obstacles

FIXTURES_DIRECTORY = Path(__file__).parent / "fixtures"
STANDING_DINO_BOX = PixelBox(left=48, top=282, width=88, height=94)
POSITION_TOLERANCE_PIXELS = 4
SIZE_TOLERANCE_GAME_UNITS = 2.0
OBSTACLE_BY_FIXTURE = {
    "real_night_cactus_large_group_clouds_2_00_px_per_unit.png": (73, 42, 0),
    "real_night_fade_background_65_high_bird_2_00_px_per_unit.png": (42, 26, 55),
    "real_night_fade_background_222_high_bird_2_00_px_per_unit.png": (42, 26, 55),
}


def load_frame(file_name: str) -> np.ndarray:
    return cv2.imread(str(FIXTURES_DIRECTORY / file_name))


def calibrate_or_fail(frame: np.ndarray) -> CalibrationResult:
    calibration = calibrate(frame, load_template())
    assert calibration is not None
    return calibration


@pytest.mark.parametrize("file_name", sorted(OBSTACLE_BY_FIXTURE))
def test_dino_is_calibrated_and_present_at_night(file_name: str) -> None:
    frame = load_frame(file_name)
    calibration = calibrate_or_fail(frame)
    assert calibration.dino_box.left == pytest.approx(STANDING_DINO_BOX.left, abs=POSITION_TOLERANCE_PIXELS)
    assert calibration.dino_box.top == pytest.approx(STANDING_DINO_BOX.top, abs=POSITION_TOLERANCE_PIXELS)
    scaled_template = scale_template_to_calibration(load_template(), calibration)
    assert is_dino_present(frame, calibration.dino_box, scaled_template, calibration.pixels_per_game_unit)


@pytest.mark.parametrize("file_name", sorted(OBSTACLE_BY_FIXTURE))
def test_only_the_real_obstacle_is_detected_at_night(file_name: str) -> None:
    frame = load_frame(file_name)
    calibration = calibrate_or_fail(frame)
    layout = StripLayout(calibration.dino_box, calibration.scan_area, calibration.pixels_per_game_unit)
    obstacles = [
        obstacle
        for obstacle in detect_obstacles(convert_to_gray(frame), layout)
        if obstacle.distance_game_units > config.SMALLEST_TRACKABLE_DISTANCE_GAME_UNITS
    ]
    assert len(obstacles) == 1
    measured = (obstacles[0].width_game_units, obstacles[0].height_game_units, obstacles[0].bottom_above_ground_game_units)
    assert measured == pytest.approx(OBSTACLE_BY_FIXTURE[file_name], abs=SIZE_TOLERANCE_GAME_UNITS)


def test_empty_night_background_has_no_dino() -> None:
    template = load_template()
    empty_night_frame = np.full((200, 200), 255, dtype=np.uint8)
    dino_box = PixelBox(left=50, top=50, width=template.shape[1], height=template.shape[0])
    assert not is_dino_present(empty_night_frame, dino_box, template, 1.0)
