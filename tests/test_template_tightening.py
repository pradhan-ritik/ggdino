from pathlib import Path

import cv2
import numpy as np

import config
from calibration import PixelBox, crop, find_background_level, find_foreground_bounds, tighten_to_foreground

FIXTURES_DIRECTORY = Path(__file__).parent / "fixtures"

DAY_BACKGROUND_LEVEL = 247
DAY_SPRITE_LEVEL = 83


def make_image_with_block(background_level: int, block_level: int, block: PixelBox) -> np.ndarray:
    image = np.full((70, 90, 3), background_level, dtype=np.uint8)
    image[block.top : block.bottom, block.left : block.right] = block_level
    return image


def test_background_level_is_most_common_border_value() -> None:
    gray_image = np.full((10, 10), 247, dtype=np.uint8)
    gray_image[0, :3] = 83
    assert find_background_level(gray_image) == 247


def test_foreground_bounds_of_empty_mask_is_none() -> None:
    assert find_foreground_bounds(np.zeros((5, 5), dtype=np.uint8)) is None


def test_tightening_crops_to_sprite_in_day_mode() -> None:
    block = PixelBox(left=10, top=5, width=22, height=24)
    tightened = tighten_to_foreground(make_image_with_block(DAY_BACKGROUND_LEVEL, DAY_SPRITE_LEVEL, block))
    assert tightened is not None
    assert tightened.shape[:2] == (24, 22)


def test_tightening_crops_to_sprite_in_night_mode() -> None:
    block = PixelBox(left=3, top=7, width=30, height=31)
    night_image = make_image_with_block(255 - DAY_BACKGROUND_LEVEL, 255 - DAY_SPRITE_LEVEL, block)
    tightened = tighten_to_foreground(night_image)
    assert tightened is not None
    assert tightened.shape[:2] == (31, 30)


def test_tightening_blank_image_returns_none() -> None:
    assert tighten_to_foreground(np.full((20, 20, 3), DAY_BACKGROUND_LEVEL, dtype=np.uint8)) is None


def test_ground_line_through_feet_does_not_widen_template() -> None:
    image = make_image_with_block(DAY_BACKGROUND_LEVEL, DAY_SPRITE_LEVEL, PixelBox(left=20, top=5, width=44, height=47))
    image[48, 10:70] = DAY_SPRITE_LEVEL
    tightened = tighten_to_foreground(image)
    assert tightened is not None
    assert tightened.shape[:2] == (47, 44)


def test_real_dark_theme_dino_measures_44_by_47_pixels_at_one_pixel_per_unit() -> None:
    frame = cv2.imread(str(FIXTURES_DIRECTORY / "dark_theme_intro_one_pixel_per_unit.png"))
    dino_area = crop(frame, PixelBox(left=265, top=125, width=70, height=60))
    tightened = tighten_to_foreground(dino_area)
    assert tightened is not None
    assert tightened.shape[:2] == (config.STANDING_DINO_HEIGHT_GAME_UNITS, config.STANDING_DINO_WIDTH_GAME_UNITS)
