from collections.abc import Callable
from dataclasses import dataclass

import cv2
import numpy as np

import config
from calibration import PixelBox, clip_box, crop, find_best_match
from vision import StripLayout, crop_dino_column, sample_background_level, sample_sprite_level


def load_game_over_text_template(template_path: str = config.GAME_OVER_TEXT_TEMPLATE_PATH) -> np.ndarray:
    template = cv2.imread(template_path, cv2.IMREAD_GRAYSCALE)
    if template is None:
        raise FileNotFoundError(f"Game over text template not found at {template_path}.")
    return template


def compute_text_band(layout: StripLayout, strip_shape: tuple[int, ...]) -> PixelBox | None:
    highest_pixels = round(config.GAME_OVER_TEXT_HIGHEST_ABOVE_DINO_BOTTOM_GAME_UNITS * layout.pixels_per_game_unit)
    lowest_pixels = round(config.GAME_OVER_TEXT_LOWEST_ABOVE_DINO_BOTTOM_GAME_UNITS * layout.pixels_per_game_unit)
    text_band = PixelBox(
        left=layout.scan_area.left,
        top=layout.dino_box.bottom - highest_pixels,
        width=layout.scan_area.width,
        height=highest_pixels - lowest_pixels,
    )
    return clip_box(text_band, PixelBox(left=0, top=0, width=strip_shape[1], height=strip_shape[0]))


def sample_text_level(gray_strip: np.ndarray, layout: StripLayout) -> int | None:
    return sample_sprite_level(crop_dino_column(gray_strip, layout), sample_background_level(gray_strip))


def build_text_mask(gray_image: np.ndarray, text_level: int) -> np.ndarray:
    difference_from_text = cv2.absdiff(gray_image, np.full_like(gray_image, text_level))
    return np.where(difference_from_text <= config.TEXT_GRAY_LEVEL_TOLERANCE, 255, 0).astype(np.uint8)


def resize_to_one_pixel_per_game_unit(image: np.ndarray, pixels_per_game_unit: float) -> np.ndarray:
    width_pixels = max(1, round(image.shape[1] / pixels_per_game_unit))
    height_pixels = max(1, round(image.shape[0] / pixels_per_game_unit))
    return cv2.resize(image, (width_pixels, height_pixels), interpolation=cv2.INTER_AREA)


def measure_game_over_text_confidence(gray_strip: np.ndarray, layout: StripLayout, text_template: np.ndarray) -> float:
    text_band = compute_text_band(layout, gray_strip.shape)
    text_level = sample_text_level(gray_strip, layout)
    if text_band is None or text_level is None:
        return 0.0
    full_size_mask = build_text_mask(crop(gray_strip, text_band), text_level)
    text_mask = resize_to_one_pixel_per_game_unit(full_size_mask, layout.pixels_per_game_unit)
    match = find_best_match(text_mask, text_template)
    return 0.0 if match is None else match.confidence


def is_game_over_text_visible(gray_strip: np.ndarray, layout: StripLayout, text_template: np.ndarray) -> bool:
    return measure_game_over_text_confidence(gray_strip, layout, text_template) >= config.MINIMUM_GAME_OVER_TEXT_CONFIDENCE


@dataclass
class GameProgress:
    is_game_running: bool = False


def has_game_just_ended(progress: GameProgress, are_obstacles_moving: bool, is_text_visible: Callable[[], bool]) -> bool:
    if progress.is_game_running == are_obstacles_moving:
        return False
    if are_obstacles_moving:
        progress.is_game_running = not is_text_visible()
        return False
    progress.is_game_running = not is_text_visible()
    return not progress.is_game_running
