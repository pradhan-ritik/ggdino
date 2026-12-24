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


@dataclass(frozen=True)
class Obstacle:
    box: PixelBox
    distance_game_units: float
    width_game_units: float
    height_game_units: float
    bottom_above_ground_game_units: float
    is_cut_off_by_scan_edge: bool


@dataclass(frozen=True)
class ColumnSpan:
    first: int
    last: int


def group_occupied_columns(occupied_columns: np.ndarray, largest_gap_pixels: int) -> list[ColumnSpan]:
    spans: list[ColumnSpan] = []
    for column in occupied_columns.tolist():
        if spans and column - spans[-1].last <= largest_gap_pixels:
            spans[-1] = ColumnSpan(first=spans[-1].first, last=column)
        else:
            spans.append(ColumnSpan(first=column, last=column))
    return spans


def find_ground_line_y_pixels(layout: StripLayout) -> int:
    return layout.ground_baseline_y_pixels - round(config.GROUND_LINE_ABOVE_DINO_BOTTOM_GAME_UNITS * layout.pixels_per_game_unit)


def is_large_enough_to_be_obstacle(box: PixelBox, pixels_per_game_unit: float) -> bool:
    smallest_size_pixels = config.SMALLEST_OBSTACLE_SIZE_GAME_UNITS * pixels_per_game_unit
    return box.width >= smallest_size_pixels or box.height >= smallest_size_pixels


def measure_span_box(band_mask: np.ndarray, span: ColumnSpan, obstacle_band: PixelBox) -> PixelBox:
    occupied_rows = np.nonzero(band_mask[:, span.first : span.last + 1].any(axis=1))[0]
    top_in_band = int(occupied_rows.min())
    return PixelBox(
        left=obstacle_band.left + span.first,
        top=obstacle_band.top + top_in_band,
        width=span.last - span.first + 1,
        height=int(occupied_rows.max()) - top_in_band + 1,
    )


def describe_obstacle(box: PixelBox, layout: StripLayout, obstacle_band: PixelBox) -> Obstacle:
    pixels_per_game_unit = layout.pixels_per_game_unit
    ground_line_y_pixels = find_ground_line_y_pixels(layout)
    is_on_ground = box.bottom >= obstacle_band.bottom
    visible_bottom_pixels = ground_line_y_pixels if is_on_ground else box.bottom
    measured_box = PixelBox(left=box.left, top=box.top, width=box.width, height=visible_bottom_pixels - box.top)
    return Obstacle(
        box=measured_box,
        distance_game_units=(box.left - layout.dino_box.right) / pixels_per_game_unit,
        width_game_units=box.width / pixels_per_game_unit,
        height_game_units=measured_box.height / pixels_per_game_unit,
        bottom_above_ground_game_units=(ground_line_y_pixels - visible_bottom_pixels) / pixels_per_game_unit,
        is_cut_off_by_scan_edge=box.right >= obstacle_band.right,
    )


def detect_obstacles(gray_strip: np.ndarray, layout: StripLayout) -> list[Obstacle]:
    obstacle_band = compute_obstacle_band(layout)
    if obstacle_band is None:
        return []
    band_mask = build_obstacle_band_mask(gray_strip, obstacle_band)
    occupied_columns = np.nonzero(band_mask.any(axis=0))[0]
    largest_gap_pixels = round(config.LARGEST_GAP_WITHIN_OBSTACLE_GAME_UNITS * layout.pixels_per_game_unit)
    obstacles = []
    for span in group_occupied_columns(occupied_columns, largest_gap_pixels):
        box = measure_span_box(band_mask, span, obstacle_band)
        if is_large_enough_to_be_obstacle(box, layout.pixels_per_game_unit):
            obstacles.append(describe_obstacle(box, layout, obstacle_band))
    return obstacles
