from pathlib import Path

import cv2
import numpy as np
import pytest

from calibration import PixelBox, compute_scan_area, convert_to_gray
from game_over import GameProgress, has_game_just_ended, is_game_over_text_visible, load_game_over_text_template, load_score_digit_templates, read_score
from vision import StripLayout

FIXTURES_DIRECTORY = Path(__file__).parent / "fixtures"
DINO_BOX_AND_SCALE_BY_PAGE_SIZE = {
    (390, 1200): (PixelBox(48, 284, 88, 94), 2.0),
    (566, 1156): (PixelBox(0, 267, 85, 91), 1.936),
    (522, 1112): (PixelBox(0, 258, 87, 95), 2.021),
    (330, 700): (PixelBox(36, 237, 65, 71), 1.511),
    (224, 1162): (PixelBox(12, 118, 88, 94), 2.0),
    (169, 670): (PixelBox(9, 89, 65, 71), 1.511),
    (146, 578): (PixelBox(8, 77, 57, 61), 1.298),
    (312, 600): (PixelBox(30, 211, 57, 61), 1.298),
    (522, 656): (PixelBox(0, 181, 52, 56), 1.191),
}
NIGHT_SCORE_FIXTURE = "real_night_score_02128_2_00_px_per_unit.png"
GAME_OVER_FIXTURES = sorted([NIGHT_SCORE_FIXTURE] + [path.name for path in FIXTURES_DIRECTORY.glob("*game_over*.png")])
RUNNING_FIXTURES = sorted(path.name for path in FIXTURES_DIRECTORY.glob("*.png") if path.name not in GAME_OVER_FIXTURES)
LAST_DIGIT_LOWER_HALF = PixelBox(1150, 123, 30, 20)
SCORE_BY_FIXTURE = {
    "dark_theme_game_over_1_19_px_per_unit.png": 152,
    "dark_theme_game_over_2_02_px_per_unit.png": 164,
    "dark_theme_game_over_bird_2_00_px_per_unit.png": 376,
    "dark_theme_game_over_window_1156px_wide.png": 48,
    "real_fade_game_over_background_240_2_00_px_per_unit.png": 712,
    "real_night_game_over_cactus_clouds_over_text_2_00_px_per_unit.png": 739,
    "real_night_game_over_cloud_over_text_1_51_px_per_unit.png": 743,
    "dark_theme_score_03196_2_00_px_per_unit.png": 3196,
    "dark_theme_running_with_score_window_1156px_wide.png": 38,
    "dark_theme_score_05299_1_30_px_per_unit.png": 5299,
    "real_fade_score_05600_background_222_1_30_px_per_unit.png": 5600,
    NIGHT_SCORE_FIXTURE: 2128,
}
SCALE_ERROR_RATIOS = [0.96, 0.97, 1.03, 1.04]


def make_layout(gray_frame: np.ndarray) -> StripLayout:
    dino_box, pixels_per_game_unit = DINO_BOX_AND_SCALE_BY_PAGE_SIZE[gray_frame.shape]
    return StripLayout(dino_box, compute_scan_area(dino_box, pixels_per_game_unit, gray_frame.shape), pixels_per_game_unit)


def make_layout_with_scale_error(gray_frame: np.ndarray, scale_error_ratio: float) -> StripLayout:
    dino_box, pixels_per_game_unit = DINO_BOX_AND_SCALE_BY_PAGE_SIZE[gray_frame.shape]
    wrong_height_pixels = round(dino_box.height * scale_error_ratio)
    wrong_dino_box = PixelBox(dino_box.left, dino_box.bottom - wrong_height_pixels, round(dino_box.width * scale_error_ratio), wrong_height_pixels)
    wrong_pixels_per_game_unit = pixels_per_game_unit * scale_error_ratio
    return StripLayout(wrong_dino_box, compute_scan_area(wrong_dino_box, wrong_pixels_per_game_unit, gray_frame.shape), wrong_pixels_per_game_unit)


def is_text_visible_in(gray_frame: np.ndarray, scale_error_ratio: float = 1.0) -> bool:
    return is_game_over_text_visible(gray_frame, make_layout_with_scale_error(gray_frame, scale_error_ratio), load_game_over_text_template())


def load_gray_frame(file_name: str) -> np.ndarray:
    return convert_to_gray(cv2.imread(str(FIXTURES_DIRECTORY / file_name)))


@pytest.mark.parametrize("is_inverted", [False, True])
@pytest.mark.parametrize("file_name", GAME_OVER_FIXTURES)
def test_game_over_text_is_found(file_name: str, is_inverted: bool) -> None:
    gray_frame = load_gray_frame(file_name)
    assert is_text_visible_in(255 - gray_frame if is_inverted else gray_frame)


@pytest.mark.parametrize("file_name", RUNNING_FIXTURES)
def test_running_and_start_screens_have_no_game_over_text(file_name: str) -> None:
    assert not is_text_visible_in(load_gray_frame(file_name))


@pytest.mark.parametrize("scale_error_ratio", SCALE_ERROR_RATIOS)
@pytest.mark.parametrize("file_name", GAME_OVER_FIXTURES)
def test_game_over_text_is_found_when_the_scale_is_slightly_off(file_name: str, scale_error_ratio: float) -> None:
    assert is_text_visible_in(load_gray_frame(file_name), scale_error_ratio)


@pytest.mark.parametrize("scale_error_ratio", SCALE_ERROR_RATIOS)
@pytest.mark.parametrize("file_name", RUNNING_FIXTURES)
def test_running_screens_have_no_game_over_text_when_the_scale_is_slightly_off(file_name: str, scale_error_ratio: float) -> None:
    assert not is_text_visible_in(load_gray_frame(file_name), scale_error_ratio)


def count_game_overs(frames: list[tuple[bool, bool]]) -> int:
    progress = GameProgress()
    return sum(has_game_just_ended(progress, is_moving, lambda: is_visible) for is_moving, is_visible in frames)


MOVING = (True, False)
EMPTY_SCREEN = (False, False)
STILL_WITH_TEXT = (False, True)
BUTTON_ANIMATION = (True, True)


def test_game_over_is_reported_once() -> None:
    assert count_game_overs([MOVING, MOVING, STILL_WITH_TEXT, STILL_WITH_TEXT]) == 1


def test_restart_button_animation_is_not_a_new_game() -> None:
    assert count_game_overs([MOVING, STILL_WITH_TEXT, BUTTON_ANIMATION, STILL_WITH_TEXT]) == 1


def test_each_game_is_reported() -> None:
    assert count_game_overs([MOVING, STILL_WITH_TEXT, EMPTY_SCREEN, MOVING, STILL_WITH_TEXT]) == 2


def test_gap_between_obstacles_is_not_game_over() -> None:
    assert count_game_overs([MOVING, EMPTY_SCREEN, EMPTY_SCREEN, MOVING, EMPTY_SCREEN]) == 0


def test_game_that_ended_before_the_bot_started_is_not_reported() -> None:
    assert count_game_overs([STILL_WITH_TEXT, STILL_WITH_TEXT]) == 0


@pytest.mark.parametrize("is_inverted", [False, True])
@pytest.mark.parametrize("file_name", sorted(SCORE_BY_FIXTURE))
def test_score_is_read_exactly(file_name: str, is_inverted: bool) -> None:
    gray_frame = load_gray_frame(file_name)
    shown_frame = 255 - gray_frame if is_inverted else gray_frame
    assert read_score(shown_frame, make_layout(shown_frame), load_score_digit_templates()) == SCORE_BY_FIXTURE[file_name]


@pytest.mark.parametrize("scale_error_ratio", SCALE_ERROR_RATIOS)
@pytest.mark.parametrize("file_name", sorted(SCORE_BY_FIXTURE))
def test_score_is_read_exactly_when_the_scale_is_slightly_off(file_name: str, scale_error_ratio: float) -> None:
    gray_frame = load_gray_frame(file_name)
    layout = make_layout_with_scale_error(gray_frame, scale_error_ratio)
    assert read_score(gray_frame, layout, load_score_digit_templates()) == SCORE_BY_FIXTURE[file_name]


@pytest.mark.parametrize("scale_name", ["1_30", "2_00"])
def test_high_score_is_not_read_when_the_score_has_blinked_off(scale_name: str) -> None:
    gray_frame = load_gray_frame(f"dark_theme_score_blinked_off_{scale_name}_px_per_unit.png")
    assert read_score(gray_frame, make_layout(gray_frame), load_score_digit_templates()) is None


def test_covered_digit_makes_the_score_unknown() -> None:
    gray_frame = load_gray_frame(NIGHT_SCORE_FIXTURE)
    covered_frame = gray_frame.copy()
    covered_frame[LAST_DIGIT_LOWER_HALF.top : LAST_DIGIT_LOWER_HALF.bottom, LAST_DIGIT_LOWER_HALF.left : LAST_DIGIT_LOWER_HALF.right] = 255
    assert read_score(covered_frame, make_layout(gray_frame), load_score_digit_templates()) is None
