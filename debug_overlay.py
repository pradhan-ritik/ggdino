from dataclasses import dataclass

import cv2
import numpy as np

import config
from calibration import PixelBox
from vision import Obstacle


@dataclass(frozen=True)
class DebugReadout:
    status: str
    fps: float | None = None
    pixels_per_game_unit: float | None = None
    match_confidence: float | None = None
    speed_game_units_per_second: float | None = None
    time_to_collision_seconds: float | None = None
    action_text: str | None = None


@dataclass
class FpsCounter:
    previous_frame_seconds: float | None = None
    smoothed_fps: float | None = None


def record_frame(fps_counter: FpsCounter, now_seconds: float) -> float | None:
    previous_frame_seconds = fps_counter.previous_frame_seconds
    fps_counter.previous_frame_seconds = now_seconds
    if previous_frame_seconds is None or now_seconds <= previous_frame_seconds:
        return fps_counter.smoothed_fps
    instant_fps = 1.0 / (now_seconds - previous_frame_seconds)
    if fps_counter.smoothed_fps is None:
        fps_counter.smoothed_fps = instant_fps
    else:
        fps_counter.smoothed_fps += config.FPS_SMOOTHING_FACTOR * (instant_fps - fps_counter.smoothed_fps)
    return fps_counter.smoothed_fps


def format_optional_number(value: float | None, number_format: str, unit: str = "") -> str:
    if value is None:
        return "--"
    return f"{value:{number_format}}{unit}"


def format_readout_lines(readout: DebugReadout) -> list[str]:
    return [
        readout.status,
        (
            f"FPS {format_optional_number(readout.fps, '.0f')}   "
            f"scale {format_optional_number(readout.pixels_per_game_unit, '.3f', ' px/unit')}   "
            f"match {format_optional_number(readout.match_confidence, '.2f')}"
        ),
        (
            f"speed {format_optional_number(readout.speed_game_units_per_second, '.0f', ' units/s')}   "
            f"time to collision {format_optional_number(readout.time_to_collision_seconds, '.2f', ' s')}   "
            f"action {readout.action_text or '--'}"
        ),
    ]


def draw_text_panel(lines: list[str], width_pixels: int) -> np.ndarray:
    height_pixels = config.OVERLAY_PANEL_PADDING_PIXELS * 2 + config.OVERLAY_PANEL_LINE_HEIGHT_PIXELS * len(lines)
    panel = np.full((height_pixels, width_pixels, 3), config.OVERLAY_PANEL_COLOR_BGR, dtype=np.uint8)
    for line_index, line in enumerate(lines):
        baseline_y_pixels = config.OVERLAY_PANEL_PADDING_PIXELS + config.OVERLAY_PANEL_LINE_HEIGHT_PIXELS * (line_index + 1) - 6
        cv2.putText(
            panel,
            line,
            (config.OVERLAY_PANEL_PADDING_PIXELS, baseline_y_pixels),
            cv2.FONT_HERSHEY_SIMPLEX,
            config.OVERLAY_FONT_SCALE,
            config.OVERLAY_TEXT_COLOR_BGR,
            1,
            cv2.LINE_AA,
        )
    return panel


def draw_box(image: np.ndarray, box: PixelBox, color_bgr: tuple[int, int, int]) -> None:
    cv2.rectangle(
        image,
        (box.left, box.top),
        (box.right - 1, box.bottom - 1),
        color_bgr,
        config.OVERLAY_BOX_THICKNESS_PIXELS,
    )


def fit_to_overlay_width(image: np.ndarray) -> np.ndarray:
    image_width_pixels = image.shape[1]
    if image_width_pixels <= config.OVERLAY_MAXIMUM_IMAGE_WIDTH_PIXELS:
        return image
    shrink_factor = config.OVERLAY_MAXIMUM_IMAGE_WIDTH_PIXELS / image_width_pixels
    return cv2.resize(image, None, fx=shrink_factor, fy=shrink_factor, interpolation=cv2.INTER_AREA)


def pad_to_width(image: np.ndarray, width_pixels: int) -> np.ndarray:
    missing_width_pixels = width_pixels - image.shape[1]
    if missing_width_pixels <= 0:
        return image
    return cv2.copyMakeBorder(image, 0, 0, 0, missing_width_pixels, cv2.BORDER_CONSTANT, value=config.OVERLAY_PANEL_COLOR_BGR)


def format_obstacle_label(obstacle: Obstacle) -> str:
    return f"{obstacle.kind.value} {obstacle.distance_game_units:.0f}u {obstacle.width_game_units:.0f}x{obstacle.height_game_units:.0f}"


def draw_obstacle(image: np.ndarray, obstacle: Obstacle, color_bgr: tuple[int, int, int]) -> None:
    draw_box(image, obstacle.box, color_bgr)
    label_baseline_y_pixels = max(config.OVERLAY_OBSTACLE_LABEL_HEIGHT_PIXELS, obstacle.box.top - config.OVERLAY_OBSTACLE_LABEL_GAP_PIXELS)
    cv2.putText(
        image,
        format_obstacle_label(obstacle),
        (obstacle.box.left, label_baseline_y_pixels),
        cv2.FONT_HERSHEY_SIMPLEX,
        config.OVERLAY_OBSTACLE_LABEL_FONT_SCALE,
        color_bgr,
        1,
        cv2.LINE_AA,
    )


def draw_obstacles(image: np.ndarray, obstacles: list[Obstacle]) -> None:
    for obstacle_index, obstacle in enumerate(obstacles):
        is_nearest = obstacle_index == 0
        color_bgr = config.OVERLAY_NEAREST_OBSTACLE_COLOR_BGR if is_nearest else config.OVERLAY_OBSTACLE_COLOR_BGR
        draw_obstacle(image, obstacle, color_bgr)


def compose_debug_view(
    strip_image: np.ndarray, dino_box: PixelBox, scan_area: PixelBox, readout: DebugReadout, obstacles: list[Obstacle] | None = None
) -> np.ndarray:
    annotated_strip = strip_image.copy()
    draw_box(annotated_strip, scan_area, config.OVERLAY_SCAN_AREA_COLOR_BGR)
    draw_box(annotated_strip, dino_box, config.OVERLAY_DINO_BOX_COLOR_BGR)
    draw_obstacles(annotated_strip, obstacles or [])
    fitted_strip = pad_to_width(fit_to_overlay_width(annotated_strip), config.OVERLAY_MINIMUM_WIDTH_PIXELS)
    panel = draw_text_panel(format_readout_lines(readout), fitted_strip.shape[1])
    return np.vstack([panel, fitted_strip])


def compose_status_view(readout: DebugReadout) -> np.ndarray:
    return draw_text_panel(format_readout_lines(readout), config.OVERLAY_MINIMUM_WIDTH_PIXELS)


def do_boxes_overlap(first_box: PixelBox, second_box: PixelBox) -> bool:
    return (
        first_box.left < second_box.right
        and second_box.left < first_box.right
        and first_box.top < second_box.bottom
        and second_box.top < first_box.bottom
    )


def is_box_inside(inner_box: PixelBox, outer_box: PixelBox) -> bool:
    return (
        inner_box.left >= outer_box.left
        and inner_box.top >= outer_box.top
        and inner_box.right <= outer_box.right
        and inner_box.bottom <= outer_box.bottom
    )


def list_overlay_candidates(game_window: PixelBox, protected_area: PixelBox, overlay_width_pixels: int, overlay_height_pixels: int) -> list[PixelBox]:
    gap_pixels = config.OVERLAY_GAP_PIXELS
    candidate_corners = [
        (game_window.right + gap_pixels, game_window.top),
        (game_window.left, game_window.bottom + gap_pixels),
        (game_window.left - overlay_width_pixels - gap_pixels, game_window.top),
        (game_window.left, game_window.top - overlay_height_pixels - gap_pixels),
        (protected_area.left, protected_area.bottom + gap_pixels),
        (protected_area.left, protected_area.top - overlay_height_pixels - gap_pixels),
    ]
    return [PixelBox(left, top, overlay_width_pixels, overlay_height_pixels) for left, top in candidate_corners]


def choose_overlay_position(game_window: PixelBox, protected_area: PixelBox, overlay_width_pixels: int, overlay_height_pixels: int, screen: PixelBox) -> tuple[int, int]:
    outer_height_pixels = overlay_height_pixels + config.OVERLAY_TITLE_BAR_ALLOWANCE_PIXELS
    for candidate in list_overlay_candidates(game_window, protected_area, overlay_width_pixels, outer_height_pixels):
        if is_box_inside(candidate, screen) and not do_boxes_overlap(candidate, protected_area):
            return candidate.left, candidate.top
    return screen.left, screen.bottom - outer_height_pixels
