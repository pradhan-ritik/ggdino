import math
from dataclasses import dataclass, field, replace
from enum import Enum

import cv2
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


def sample_sprite_level(gray_rows: np.ndarray, background_level: int) -> int | None:
    level_counts = np.bincount(gray_rows.ravel(), minlength=256)
    lowest_background_level = max(0, background_level - config.BACKGROUND_LEVEL_TOLERANCE)
    level_counts[lowest_background_level : background_level + config.BACKGROUND_LEVEL_TOLERANCE + 1] = 0
    if not level_counts.any():
        return None
    return int(np.argmax(level_counts))


def build_sprite_mask(gray_strip: np.ndarray, sprite_level: int, background_level: int) -> np.ndarray:
    largest_difference = (1 - config.OBSTACLE_CONTRAST_FRACTION_OF_STRONGEST) * abs(sprite_level - background_level)
    return np.where(measure_contrast(gray_strip, sprite_level) < largest_difference, 255, 0).astype(np.uint8)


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


def sample_standing_dino_rows(gray_strip: np.ndarray, layout: StripLayout) -> np.ndarray:
    rows_at_dino_height = PixelBox(
        left=layout.scan_area.left, top=layout.dino_box.top, width=layout.scan_area.width, height=layout.dino_box.height
    )
    return crop(gray_strip, rows_at_dino_height)[:, :: config.BACKGROUND_SAMPLE_STEP_PIXELS]


def remove_thin_outlines(mask: np.ndarray, pixels_per_game_unit: float) -> np.ndarray:
    scaled_thickness_pixels = math.ceil(config.THICKEST_CLOUD_OUTLINE_GAME_UNITS * pixels_per_game_unit)
    thickness_pixels = max(config.MINIMUM_CLOUD_OUTLINE_THICKNESS_PIXELS, scaled_thickness_pixels)
    return cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((thickness_pixels, thickness_pixels), dtype=np.uint8))


def build_obstacle_band_mask(gray_strip: np.ndarray, obstacle_band: PixelBox, layout: StripLayout) -> np.ndarray:
    background_level = sample_background_level(gray_strip)
    sprite_level = sample_sprite_level(sample_standing_dino_rows(gray_strip, layout), background_level)
    if sprite_level is None:
        return crop(build_obstacle_mask(gray_strip), obstacle_band)
    sprite_mask = build_sprite_mask(crop(gray_strip, obstacle_band), sprite_level, background_level)
    return remove_thin_outlines(sprite_mask, layout.pixels_per_game_unit)


class ObstacleKind(Enum):
    CACTUS = "cactus"
    LOW_BIRD = "low bird"
    MID_BIRD = "mid bird"
    HIGH_BIRD = "high bird"


@dataclass(frozen=True)
class Obstacle:
    box: PixelBox
    distance_game_units: float
    width_game_units: float
    height_game_units: float
    bottom_above_ground_game_units: float
    is_cut_off_by_scan_edge: bool
    kind: ObstacleKind = ObstacleKind.CACTUS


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


def is_low_bird(obstacle: Obstacle) -> bool:
    width_error_game_units = abs(obstacle.width_game_units - config.BIRD_WIDTH_GAME_UNITS)
    if width_error_game_units > config.BIRD_WIDTH_TOLERANCE_GAME_UNITS:
        return False
    top_above_ground_game_units = obstacle.bottom_above_ground_game_units + obstacle.height_game_units
    return (
        config.LOWEST_LOW_BIRD_TOP_ABOVE_GROUND_GAME_UNITS
        <= top_above_ground_game_units
        <= config.HIGHEST_LOW_BIRD_TOP_ABOVE_GROUND_GAME_UNITS
    )


def classify_obstacle(obstacle: Obstacle) -> ObstacleKind:
    if obstacle.bottom_above_ground_game_units >= config.HIGH_BIRD_MINIMUM_BOTTOM_ABOVE_GROUND_GAME_UNITS:
        return ObstacleKind.HIGH_BIRD
    if obstacle.bottom_above_ground_game_units >= config.MID_BIRD_MINIMUM_BOTTOM_ABOVE_GROUND_GAME_UNITS:
        return ObstacleKind.MID_BIRD
    if is_low_bird(obstacle):
        return ObstacleKind.LOW_BIRD
    return ObstacleKind.CACTUS


def restore_low_bird_height(obstacle: Obstacle) -> Obstacle:
    top_above_ground_game_units = obstacle.bottom_above_ground_game_units + obstacle.height_game_units
    are_wings_up = top_above_ground_game_units >= config.LOW_BIRD_WINGS_UP_MINIMUM_TOP_ABOVE_GROUND_GAME_UNITS
    height_game_units = config.BIRD_WINGS_UP_HEIGHT_GAME_UNITS if are_wings_up else config.BIRD_WINGS_DOWN_HEIGHT_GAME_UNITS
    return replace(
        obstacle,
        height_game_units=height_game_units,
        bottom_above_ground_game_units=top_above_ground_game_units - height_game_units,
    )


def label_obstacle(obstacle: Obstacle) -> Obstacle:
    kind = classify_obstacle(obstacle)
    labeled_obstacle = replace(obstacle, kind=kind)
    return restore_low_bird_height(labeled_obstacle) if kind == ObstacleKind.LOW_BIRD else labeled_obstacle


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


def is_low_enough_to_be_obstacle(obstacle: Obstacle) -> bool:
    return obstacle.bottom_above_ground_game_units <= config.HIGHEST_OBSTACLE_BOTTOM_ABOVE_GROUND_GAME_UNITS


def detect_obstacles(gray_strip: np.ndarray, layout: StripLayout) -> list[Obstacle]:
    obstacle_band = compute_obstacle_band(layout)
    if obstacle_band is None:
        return []
    band_mask = build_obstacle_band_mask(gray_strip, obstacle_band, layout)
    occupied_columns = np.nonzero(band_mask.any(axis=0))[0]
    largest_gap_pixels = round(config.LARGEST_GAP_WITHIN_OBSTACLE_GAME_UNITS * layout.pixels_per_game_unit)
    obstacles = []
    for span in group_occupied_columns(occupied_columns, largest_gap_pixels):
        box = measure_span_box(band_mask, span, obstacle_band)
        if not is_large_enough_to_be_obstacle(box, layout.pixels_per_game_unit):
            continue
        obstacle = label_obstacle(describe_obstacle(box, layout, obstacle_band))
        if is_low_enough_to_be_obstacle(obstacle):
            obstacles.append(obstacle)
    return obstacles


@dataclass
class ObstacleTrack:
    start_time_seconds: float
    latest_time_seconds: float
    latest_distance_game_units: float
    last_moved_seconds: float
    sample_count: int = 0
    sum_elapsed_seconds: float = 0.0
    sum_distance_game_units: float = 0.0
    sum_elapsed_squared: float = 0.0
    sum_elapsed_times_distance: float = 0.0


@dataclass
class SpeedEstimator:
    tracks: list[ObstacleTrack] = field(default_factory=list)
    smoothed_speed_game_units_per_second: float | None = None
    last_accepted_sample_seconds: float | None = None
    consecutive_rejected_samples: int = 0


def start_track(distance_game_units: float, now_seconds: float) -> ObstacleTrack:
    track = ObstacleTrack(
        start_time_seconds=now_seconds,
        latest_time_seconds=now_seconds,
        latest_distance_game_units=distance_game_units,
        last_moved_seconds=now_seconds,
    )
    add_track_sample(track, distance_game_units, now_seconds)
    return track


def add_track_sample(track: ObstacleTrack, distance_game_units: float, now_seconds: float) -> None:
    elapsed_seconds = now_seconds - track.start_time_seconds
    track.sample_count += 1
    track.sum_elapsed_seconds += elapsed_seconds
    track.sum_distance_game_units += distance_game_units
    track.sum_elapsed_squared += elapsed_seconds * elapsed_seconds
    track.sum_elapsed_times_distance += elapsed_seconds * distance_game_units
    track.latest_time_seconds = now_seconds
    track.latest_distance_game_units = distance_game_units


def measure_track_span_seconds(track: ObstacleTrack) -> float:
    return track.latest_time_seconds - track.start_time_seconds


def fit_track_speed(track: ObstacleTrack) -> float | None:
    if measure_track_span_seconds(track) < config.SHORTEST_SPEED_FIT_SECONDS:
        return None
    count = track.sample_count
    elapsed_variance = count * track.sum_elapsed_squared - track.sum_elapsed_seconds**2
    if elapsed_variance <= 0.0:
        return None
    slope = (count * track.sum_elapsed_times_distance - track.sum_elapsed_seconds * track.sum_distance_game_units) / elapsed_variance
    return -slope


def list_trackable_distances(obstacles: list[Obstacle]) -> list[float]:
    return [
        obstacle.distance_game_units
        for obstacle in obstacles
        if obstacle.distance_game_units > config.SMALLEST_TRACKABLE_DISTANCE_GAME_UNITS
    ]


def predict_travel_game_units(estimator: SpeedEstimator, elapsed_seconds: float) -> float | None:
    if estimator.smoothed_speed_game_units_per_second is None:
        return None
    return estimator.smoothed_speed_game_units_per_second * elapsed_seconds


def measure_match_error(track: ObstacleTrack, distance_game_units: float, estimator: SpeedEstimator, now_seconds: float) -> float | None:
    elapsed_seconds = now_seconds - track.latest_time_seconds
    travel_game_units = track.latest_distance_game_units - distance_game_units
    tolerance_game_units = config.TRACK_MATCH_TOLERANCE_GAME_UNITS
    travel_window_seconds = max(elapsed_seconds, config.SHORTEST_TRACK_MATCH_WINDOW_SECONDS)
    largest_travel_game_units = config.MAXIMUM_PLAUSIBLE_SPEED_GAME_UNITS_PER_SECOND * travel_window_seconds + tolerance_game_units
    if travel_game_units < -tolerance_game_units or travel_game_units > largest_travel_game_units:
        return None
    predicted_travel_game_units = predict_travel_game_units(estimator, elapsed_seconds)
    if predicted_travel_game_units is None:
        return abs(travel_game_units)
    return abs(travel_game_units - predicted_travel_game_units)


def find_best_track(
    tracks: list[ObstacleTrack], distance_game_units: float, estimator: SpeedEstimator, now_seconds: float
) -> ObstacleTrack | None:
    best_track = None
    best_error = None
    for track in tracks:
        match_error = measure_match_error(track, distance_game_units, estimator, now_seconds)
        if match_error is None:
            continue
        if best_error is None or match_error < best_error:
            best_track = track
            best_error = match_error
    return best_track


def is_track_still(track: ObstacleTrack, now_seconds: float) -> bool:
    return now_seconds - track.last_moved_seconds > config.TRACK_STILL_SECONDS


def has_track_moved_recently(track: ObstacleTrack, now_seconds: float) -> bool:
    has_moved_since_start = track.last_moved_seconds > track.start_time_seconds
    return has_moved_since_start and not is_track_still(track, now_seconds)


def are_obstacles_moving(estimator: SpeedEstimator, now_seconds: float) -> bool:
    return any(has_track_moved_recently(track, now_seconds) for track in estimator.tracks)


def forget_speed(estimator: SpeedEstimator) -> None:
    estimator.smoothed_speed_game_units_per_second = None
    estimator.last_accepted_sample_seconds = None
    estimator.consecutive_rejected_samples = 0


def advance_track(estimator: SpeedEstimator, track: ObstacleTrack, distance_game_units: float, now_seconds: float) -> ObstacleTrack:
    has_moved = abs(track.latest_distance_game_units - distance_game_units) > config.TRACK_STILL_TOLERANCE_GAME_UNITS
    if has_moved:
        track.last_moved_seconds = now_seconds
    if is_track_still(track, now_seconds):
        forget_speed(estimator)
        return start_track(distance_game_units, now_seconds)
    add_track_sample(track, distance_game_units, now_seconds)
    return track


def update_tracks(estimator: SpeedEstimator, distances_game_units: list[float], now_seconds: float) -> None:
    unmatched_tracks = list(estimator.tracks)
    updated_tracks = []
    for distance_game_units in distances_game_units:
        track = find_best_track(unmatched_tracks, distance_game_units, estimator, now_seconds)
        if track is None:
            updated_tracks.append(start_track(distance_game_units, now_seconds))
            continue
        unmatched_tracks.remove(track)
        updated_tracks.append(advance_track(estimator, track, distance_game_units, now_seconds))
    estimator.tracks = updated_tracks


def fit_longest_track_speed(tracks: list[ObstacleTrack]) -> float | None:
    fitted_tracks = [track for track in tracks if fit_track_speed(track) is not None]
    if not fitted_tracks:
        return None
    return fit_track_speed(max(fitted_tracks, key=measure_track_span_seconds))


def is_plausible_speed(speed_game_units_per_second: float) -> bool:
    return config.MINIMUM_PLAUSIBLE_SPEED_GAME_UNITS_PER_SECOND <= speed_game_units_per_second <= config.MAXIMUM_PLAUSIBLE_SPEED_GAME_UNITS_PER_SECOND


def is_consistent_with_estimate(estimator: SpeedEstimator, speed_sample: float) -> bool:
    current_speed = estimator.smoothed_speed_game_units_per_second
    if current_speed is None:
        return True
    return abs(speed_sample - current_speed) <= config.SPEED_OUTLIER_FRACTION * current_speed


def blend_speed_sample(estimator: SpeedEstimator, speed_sample: float, now_seconds: float) -> None:
    current_speed = estimator.smoothed_speed_game_units_per_second
    previous_sample_seconds = estimator.last_accepted_sample_seconds
    estimator.last_accepted_sample_seconds = now_seconds
    if current_speed is None or previous_sample_seconds is None:
        estimator.smoothed_speed_game_units_per_second = speed_sample
        return
    blend_weight = 1.0 - math.exp(-(now_seconds - previous_sample_seconds) / config.SPEED_SMOOTHING_SECONDS)
    estimator.smoothed_speed_game_units_per_second = current_speed + blend_weight * (speed_sample - current_speed)


def accept_speed_sample(estimator: SpeedEstimator, speed_sample: float, now_seconds: float) -> None:
    if not is_plausible_speed(speed_sample):
        return
    if is_consistent_with_estimate(estimator, speed_sample):
        estimator.consecutive_rejected_samples = 0
        blend_speed_sample(estimator, speed_sample, now_seconds)
        return
    estimator.consecutive_rejected_samples += 1
    if estimator.consecutive_rejected_samples >= config.SPEED_RESET_AFTER_REJECTED_SAMPLES:
        estimator.consecutive_rejected_samples = 0
        estimator.smoothed_speed_game_units_per_second = speed_sample
        estimator.last_accepted_sample_seconds = now_seconds


def read_current_speed(estimator: SpeedEstimator, now_seconds: float) -> float | None:
    if estimator.last_accepted_sample_seconds is None:
        return None
    if now_seconds - estimator.last_accepted_sample_seconds > config.SPEED_STALE_SECONDS:
        return None
    return estimator.smoothed_speed_game_units_per_second


def update_speed_estimate(estimator: SpeedEstimator, obstacles: list[Obstacle], now_seconds: float) -> float | None:
    update_tracks(estimator, list_trackable_distances(obstacles), now_seconds)
    speed_sample = fit_longest_track_speed(estimator.tracks)
    if speed_sample is not None:
        accept_speed_sample(estimator, speed_sample, now_seconds)
    return read_current_speed(estimator, now_seconds)


@dataclass
class ObstacleSpeeds:
    cactus_estimator: SpeedEstimator = field(default_factory=SpeedEstimator)
    bird_estimator: SpeedEstimator = field(default_factory=SpeedEstimator)


def update_obstacle_speeds(speeds: ObstacleSpeeds, obstacles: list[Obstacle], now_seconds: float) -> None:
    cacti = [obstacle for obstacle in obstacles if obstacle.kind == ObstacleKind.CACTUS]
    birds = [obstacle for obstacle in obstacles if obstacle.kind != ObstacleKind.CACTUS]
    update_speed_estimate(speeds.cactus_estimator, cacti, now_seconds)
    update_speed_estimate(speeds.bird_estimator, birds, now_seconds)


def read_obstacle_speed(speeds: ObstacleSpeeds, obstacle: Obstacle | None, now_seconds: float) -> float | None:
    cactus_speed = read_current_speed(speeds.cactus_estimator, now_seconds)
    bird_speed = read_current_speed(speeds.bird_estimator, now_seconds)
    if obstacle is not None and obstacle.kind != ObstacleKind.CACTUS:
        return cactus_speed if bird_speed is None else bird_speed
    return bird_speed if cactus_speed is None else cactus_speed


def is_any_obstacle_moving(speeds: ObstacleSpeeds, now_seconds: float) -> bool:
    return are_obstacles_moving(speeds.cactus_estimator, now_seconds) or are_obstacles_moving(speeds.bird_estimator, now_seconds)


def list_obstacles_ahead(obstacles: list[Obstacle]) -> list[Obstacle]:
    return [obstacle for obstacle in obstacles if obstacle.distance_game_units > config.SMALLEST_TRACKABLE_DISTANCE_GAME_UNITS]


def find_nearest_obstacle(obstacles: list[Obstacle]) -> Obstacle | None:
    if not obstacles:
        return None
    return min(obstacles, key=lambda obstacle: obstacle.distance_game_units)


def estimate_time_to_collision_seconds(obstacles: list[Obstacle], speed_game_units_per_second: float | None) -> float | None:
    nearest_obstacle = find_nearest_obstacle(obstacles)
    if nearest_obstacle is None or speed_game_units_per_second is None or speed_game_units_per_second <= 0.0:
        return None
    return nearest_obstacle.distance_game_units / speed_game_units_per_second
