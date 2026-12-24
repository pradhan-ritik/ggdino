from pathlib import Path

import cv2
import numpy as np
import pytest

from calibration import convert_to_gray
from vision import build_obstacle_mask, sample_background_level

FIXTURES_DIRECTORY = Path(__file__).parent / "fixtures"
RUNNING_FRAME_FILE_NAME = "dark_theme_running_with_score_window_1156px_wide.png"
DARK_THEME_BACKGROUND_LEVEL = 33
DARK_THEME_SPRITE_LEVEL = 172
DARK_THEME_STAR_LEVELS = (68, 69, 70)
DARK_THEME_CLOUD_LEVEL = 37
FADE_FRACTIONS_AWAY_FROM_MIDPOINT = (0.2, 0.35, 0.65, 0.8)


def load_running_strip() -> np.ndarray:
    return convert_to_gray(cv2.imread(str(FIXTURES_DIRECTORY / RUNNING_FRAME_FILE_NAME)))


def invert(gray_strip: np.ndarray) -> np.ndarray:
    return 255 - gray_strip


def blend_toward_inverted(gray_strip: np.ndarray, inverted_fraction: float) -> np.ndarray:
    blended = gray_strip.astype(np.float32) * (1.0 - inverted_fraction) + invert(gray_strip).astype(np.float32) * inverted_fraction
    return np.round(blended).astype(np.uint8)


def test_background_level_is_the_dark_theme_gray() -> None:
    assert sample_background_level(load_running_strip()) == DARK_THEME_BACKGROUND_LEVEL


def test_background_level_follows_night_mode() -> None:
    assert sample_background_level(invert(load_running_strip())) == 255 - DARK_THEME_BACKGROUND_LEVEL


def test_mask_keeps_sprites_and_drops_stars_and_clouds() -> None:
    gray_strip = load_running_strip()
    mask = build_obstacle_mask(gray_strip)
    assert np.all(mask[gray_strip == DARK_THEME_SPRITE_LEVEL] == 255)
    for faint_level in (*DARK_THEME_STAR_LEVELS, DARK_THEME_CLOUD_LEVEL, DARK_THEME_BACKGROUND_LEVEL):
        assert np.all(mask[gray_strip == faint_level] == 0)


def test_night_mode_gives_the_same_mask() -> None:
    gray_strip = load_running_strip()
    assert np.array_equal(build_obstacle_mask(invert(gray_strip)), build_obstacle_mask(gray_strip))


@pytest.mark.parametrize("inverted_fraction", FADE_FRACTIONS_AWAY_FROM_MIDPOINT)
def test_fade_between_day_and_night_gives_the_same_mask(inverted_fraction: float) -> None:
    gray_strip = load_running_strip()
    faded_mask = build_obstacle_mask(blend_toward_inverted(gray_strip, inverted_fraction))
    assert np.array_equal(faded_mask, build_obstacle_mask(gray_strip))


def test_blank_strip_has_empty_mask() -> None:
    blank_strip = np.full((50, 200), DARK_THEME_BACKGROUND_LEVEL, dtype=np.uint8)
    assert not build_obstacle_mask(blank_strip).any()
