from collections.abc import Callable
from dataclasses import dataclass

import cv2
import numpy as np

import config
from calibration import PixelBox, clip_box, crop, find_best_match
from vision import StripLayout, sample_standing_dino_rows, sample_background_level, sample_sprite_level

DIGIT_KINDS = 10
LARGEST_CORRELATION = 1.001


def load_mask_template(template_path: str) -> np.ndarray:
    template = cv2.imread(template_path, cv2.IMREAD_GRAYSCALE)
    if template is None:
        raise FileNotFoundError(f"Template not found at {template_path}.")
    return template


def load_game_over_text_template() -> np.ndarray:
    return load_mask_template(config.GAME_OVER_TEXT_TEMPLATE_PATH)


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
    return sample_sprite_level(sample_standing_dino_rows(gray_strip, layout), sample_background_level(gray_strip))


def build_text_mask(gray_image: np.ndarray, text_level: int) -> np.ndarray:
    difference_from_text = cv2.absdiff(gray_image, np.full_like(gray_image, text_level))
    return np.where(difference_from_text <= config.TEXT_GRAY_LEVEL_TOLERANCE, 255, 0).astype(np.uint8)


def resize_to_scale(image: np.ndarray, pixels_per_game_unit: float, target_pixels_per_game_unit: float) -> np.ndarray:
    resize_factor = target_pixels_per_game_unit / pixels_per_game_unit
    width_pixels = max(1, round(image.shape[1] * resize_factor))
    height_pixels = max(1, round(image.shape[0] * resize_factor))
    return cv2.resize(image, (width_pixels, height_pixels), interpolation=cv2.INTER_AREA)


def list_possible_scales(measured_pixels_per_game_unit: float) -> list[float]:
    return [measured_pixels_per_game_unit * correction_ratio for correction_ratio in config.SCALE_CORRECTION_RATIOS]


def measure_game_over_text_confidence(gray_strip: np.ndarray, layout: StripLayout, text_template: np.ndarray) -> float:
    text_band = compute_text_band(layout, gray_strip.shape)
    text_level = sample_text_level(gray_strip, layout)
    if text_band is None or text_level is None:
        return 0.0
    full_size_mask = build_text_mask(crop(gray_strip, text_band), text_level)
    confidences = []
    for pixels_per_game_unit in list_possible_scales(layout.pixels_per_game_unit):
        text_mask = resize_to_scale(full_size_mask, pixels_per_game_unit, config.GAME_OVER_TEXT_PIXELS_PER_GAME_UNIT)
        match = find_best_match(text_mask, text_template)
        confidences.append(0.0 if match is None else match.confidence)
    return max(confidences)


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


def load_score_digit_templates() -> list[np.ndarray]:
    return np.hsplit(load_mask_template(config.SCORE_DIGITS_TEMPLATE_PATH), DIGIT_KINDS)


def measure_side_margin_pixels(layout: StripLayout) -> int:
    dino_left_in_game_pixels = round(config.DINO_LEFT_IN_GAME_GAME_UNITS * layout.pixels_per_game_unit)
    return max(0, layout.dino_box.left - dino_left_in_game_pixels)


def compute_score_band(layout: StripLayout, frame_shape: tuple[int, ...]) -> PixelBox | None:
    highest_pixels = round(config.SCORE_HIGHEST_ABOVE_DINO_BOTTOM_GAME_UNITS * layout.pixels_per_game_unit)
    lowest_pixels = round(config.SCORE_LOWEST_ABOVE_DINO_BOTTOM_GAME_UNITS * layout.pixels_per_game_unit)
    frame_height_pixels, frame_width_pixels = frame_shape[:2]
    score_width_pixels = round(config.SCORE_LEFT_FROM_GAME_RIGHT_EDGE_GAME_UNITS * layout.pixels_per_game_unit)
    score_band = PixelBox(
        left=frame_width_pixels - measure_side_margin_pixels(layout) - score_width_pixels,
        top=layout.dino_box.bottom - highest_pixels,
        width=score_width_pixels,
        height=highest_pixels - lowest_pixels,
    )
    return clip_box(score_band, PixelBox(left=0, top=0, width=frame_width_pixels, height=frame_height_pixels))


def match_every_digit(score_mask: np.ndarray, digit_templates: list[np.ndarray]) -> np.ndarray:
    confidences = np.stack([cv2.matchTemplate(score_mask, template, cv2.TM_CCOEFF_NORMED) for template in digit_templates])
    confidences = np.nan_to_num(confidences, nan=0.0, posinf=0.0, neginf=0.0)
    confidences[confidences > LARGEST_CORRELATION] = 0.0
    window_pixels = 2 * config.SCORE_DIGIT_POSITION_TOLERANCE_PIXELS + 1
    tolerance_window = np.ones((window_pixels, window_pixels), dtype=np.uint8)
    return np.stack([cv2.dilate(digit_confidences, tolerance_window) for digit_confidences in confidences])


def find_score_position(confidences: np.ndarray, digit_pitch_pixels: int) -> tuple[int, int] | None:
    best_confidences = confidences.max(axis=0)
    position_count = best_confidences.shape[1] - (config.SCORE_DIGIT_COUNT - 1) * digit_pitch_pixels
    if position_count <= 0:
        return None
    digit_offsets = [index * digit_pitch_pixels for index in range(config.SCORE_DIGIT_COUNT)]
    total_confidences = sum(best_confidences[:, offset : offset + position_count] for offset in digit_offsets)
    row, column = np.unravel_index(int(np.argmax(total_confidences)), total_confidences.shape)
    return int(row), int(column)


def weigh_text_pixels(gray_image: np.ndarray, text_level: int, background_level: int) -> np.ndarray:
    difference_from_text = np.abs(gray_image.astype(np.float32) - text_level)
    closeness_to_text = 1.0 - difference_from_text / abs(text_level - background_level)
    return (255 * np.clip(closeness_to_text, 0.0, 1.0)).astype(np.uint8)


def read_digit(digit_confidences: np.ndarray) -> int | None:
    runner_up, best = np.sort(digit_confidences)[-2:]
    if best < config.MINIMUM_SCORE_DIGIT_CONFIDENCE or best - runner_up < config.MINIMUM_SCORE_DIGIT_CONFIDENCE_LEAD:
        return None
    return int(np.argmax(digit_confidences))


def read_score_from_mask(score_mask: np.ndarray, digit_templates: list[np.ndarray]) -> int | None:
    template_height_pixels, template_width_pixels = digit_templates[0].shape
    if score_mask.shape[0] < template_height_pixels or score_mask.shape[1] < template_width_pixels:
        return None
    digit_pitch_pixels = config.SCORE_DIGIT_PITCH_GAME_UNITS * config.SCORE_DIGIT_PIXELS_PER_GAME_UNIT
    confidences = match_every_digit(score_mask, digit_templates)
    position = find_score_position(confidences, digit_pitch_pixels)
    if position is None:
        return None
    row, first_column = position
    digits = [read_digit(confidences[:, row, first_column + index * digit_pitch_pixels]) for index in range(config.SCORE_DIGIT_COUNT)]
    if None in digits:
        return None
    return int("".join(str(digit) for digit in digits))


def read_score(gray_frame: np.ndarray, layout: StripLayout, digit_templates: list[np.ndarray]) -> int | None:
    score_band = compute_score_band(layout, gray_frame.shape)
    text_level = sample_text_level(gray_frame, layout)
    if score_band is None or text_level is None:
        return None
    full_size_mask = weigh_text_pixels(crop(gray_frame, score_band), text_level, sample_background_level(gray_frame))
    for pixels_per_game_unit in list_possible_scales(layout.pixels_per_game_unit):
        score_mask = resize_to_scale(full_size_mask, pixels_per_game_unit, config.SCORE_DIGIT_PIXELS_PER_GAME_UNIT)
        score = read_score_from_mask(score_mask, digit_templates)
        if score is not None:
            return score
    return None
