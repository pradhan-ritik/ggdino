import numpy as np

import config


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
