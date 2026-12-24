from dataclasses import dataclass

import numpy as np

import config
from calibration import PixelBox, crop


def sample_background_level(gray_strip: np.ndarray) -> int:
    step_pixels = config.BACKGROUND_SAMPLE_STEP_PIXELS
    sampled_pixels = gray_strip[::step_pixels, ::step_pixels].ravel()
    return int(np.argmax(np.bincount(sampled_pixels, minlength=256)))


def measure_contrast(gray_strip: np.ndarray, background_level: int) -> np.ndarray:
    return np.abs(gray_strip.astype(np.int16) - background_level).astype(np.uint8)


def choose_contrast_threshold(strongest_contrast_levels: int) -> float:
    relative_threshold = config.OBSTACLE_CONTRAST_FRACTION_OF_STRONGEST * strongest_contrast_levels
    return max(float(config.MINIMUM_OBSTACLE_CONTRAST_LEVELS), relative_threshold)


def build_obstacle_mask(gray_strip: np.ndarray) -> np.ndarray:
    contrast = measure_contrast(gray_strip, sample_background_level(gray_strip))
    threshold = choose_contrast_threshold(int(contrast.max()))
    return np.where(contrast > threshold, 255, 0).astype(np.uint8)


@dataclass(frozen=True)
class StripLayout:
    dino_box: PixelBox
    scan_area: PixelBox
    pixels_per_game_unit: float

    @property
    def ground_baseline_y_pixels(self) -> int:
        return self.dino_box.bottom


def compute_obstacle_band(layout: StripLayout) -> PixelBox | None:
    clearance_pixels = round(config.OBSTACLE_BAND_BOTTOM_ABOVE_DINO_BOTTOM_GAME_UNITS * layout.pixels_per_game_unit)
    band_bottom = layout.ground_baseline_y_pixels - clearance_pixels
    band_left = layout.dino_box.right
    if band_bottom <= layout.scan_area.top or band_left >= layout.scan_area.right:
        return None
    return PixelBox(
        left=band_left,
        top=layout.scan_area.top,
        width=layout.scan_area.right - band_left,
        height=band_bottom - layout.scan_area.top,
    )


def build_obstacle_band_mask(gray_strip: np.ndarray, obstacle_band: PixelBox) -> np.ndarray:
    return crop(build_obstacle_mask(gray_strip), obstacle_band)
