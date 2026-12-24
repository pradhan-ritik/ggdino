from pathlib import Path

import cv2
import numpy as np
import pytest

import config
from calibration import CalibrationResult, PixelBox, calibrate, is_dino_present, load_template, scale_template_to_calibration
from main import has_dino_been_missing_too_long, track_dino_absence

FIXTURES_DIRECTORY = Path(__file__).parent / "fixtures"
MISSING_LIMIT_SECONDS = config.DINO_MISSING_RECALIBRATION_SECONDS
TINY_SECONDS = 0.01


def load_fixture(file_name: str) -> np.ndarray:
    return cv2.imread(str(FIXTURES_DIRECTORY / file_name))


@pytest.fixture(scope="module")
def template() -> np.ndarray:
    return load_template()


def calibrate_or_fail(frame: np.ndarray, template: np.ndarray) -> CalibrationResult:
    result = calibrate(frame, template)
    assert result is not None
    return result


def test_running_game_frame_calibrates_to_window_width_scale(template: np.ndarray) -> None:
    result = calibrate_or_fail(load_fixture("dark_theme_running_window_1156px_wide.png"), template)
    assert result.pixels_per_game_unit == pytest.approx(1.94, abs=0.03)
    assert abs(result.dino_box.top - 267) <= 2
    assert abs(result.dino_box.bottom - 358) <= 2


def test_dino_is_present_where_it_was_calibrated(template: np.ndarray) -> None:
    frame = load_fixture("dark_theme_intro_one_pixel_per_unit.png")
    result = calibrate_or_fail(frame, template)
    assert is_dino_present(frame, result.dino_box, scale_template_to_calibration(template, result), result.pixels_per_game_unit)


def test_dino_is_missing_after_game_start_layout_change(template: np.ndarray) -> None:
    intro_result = calibrate_or_fail(load_fixture("dark_theme_intro_one_pixel_per_unit.png"), template)
    running_frame = load_fixture("dark_theme_running_window_1156px_wide.png")
    scaled_template = scale_template_to_calibration(template, intro_result)
    assert not is_dino_present(running_frame, intro_result.dino_box, scaled_template, intro_result.pixels_per_game_unit)


def test_running_dino_is_present_after_recalibrating(template: np.ndarray) -> None:
    running_frame = load_fixture("dark_theme_running_window_1156px_wide.png")
    result = calibrate_or_fail(running_frame, template)
    assert is_dino_present(running_frame, result.dino_box, scale_template_to_calibration(template, result), result.pixels_per_game_unit)


def test_dino_box_outside_image_is_not_present(template: np.ndarray) -> None:
    frame = load_fixture("dark_theme_intro_one_pixel_per_unit.png")
    assert not is_dino_present(frame, PixelBox(5000, 5000, 44, 47), template, 1.0)


def test_absence_timer_starts_holds_and_resets() -> None:
    missing_since_seconds = track_dino_absence(None, is_dino_visible=False, now_seconds=5.0)
    assert missing_since_seconds == 5.0
    assert track_dino_absence(missing_since_seconds, is_dino_visible=False, now_seconds=5.5) == 5.0
    assert track_dino_absence(missing_since_seconds, is_dino_visible=True, now_seconds=5.6) is None


def test_short_absence_such_as_a_jump_does_not_recalibrate() -> None:
    assert not has_dino_been_missing_too_long(None, 100.0)
    assert not has_dino_been_missing_too_long(5.0, 5.0 + MISSING_LIMIT_SECONDS - TINY_SECONDS)
    assert has_dino_been_missing_too_long(5.0, 5.0 + MISSING_LIMIT_SECONDS)
