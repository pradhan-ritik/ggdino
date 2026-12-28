from pathlib import Path

import cv2
import numpy as np
import pytest

from calibration import PixelBox, compute_scan_area, convert_to_gray
from game_over import GameProgress, has_game_just_ended, is_game_over_text_visible, load_game_over_text_template
from vision import StripLayout

FIXTURES_DIRECTORY = Path(__file__).parent / "fixtures"
DINO_BOX_AND_SCALE_BY_PAGE_SIZE = {
    (390, 1200): (PixelBox(48, 284, 88, 94), 2.0),
    (566, 1156): (PixelBox(0, 267, 85, 91), 1.936),
    (522, 1112): (PixelBox(0, 258, 87, 95), 2.021),
    (330, 700): (PixelBox(36, 237, 65, 71), 1.511),
    (522, 656): (PixelBox(0, 181, 52, 56), 1.191),
}
GAME_OVER_FIXTURES = sorted(path.name for path in FIXTURES_DIRECTORY.glob("*game_over*.png"))
RUNNING_FIXTURES = sorted(path.name for path in FIXTURES_DIRECTORY.glob("*.png") if "game_over" not in path.name)


def is_text_visible_in(gray_frame: np.ndarray) -> bool:
    dino_box, pixels_per_game_unit = DINO_BOX_AND_SCALE_BY_PAGE_SIZE[gray_frame.shape]
    layout = StripLayout(dino_box, compute_scan_area(dino_box, pixels_per_game_unit, gray_frame.shape), pixels_per_game_unit)
    return is_game_over_text_visible(gray_frame, layout, load_game_over_text_template())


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
