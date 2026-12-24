import random
from dataclasses import dataclass, field
from typing import Callable

import pytest

from calibration import PixelBox
from vision import Obstacle, SpeedEstimator, estimate_time_to_collision_seconds, update_speed_estimate

GAME_FRAMES_PER_SECOND = 60
SPAWN_DISTANCE_GAME_UNITS = 560.0
SHORTEST_SPAWN_GAP_GAME_UNITS = 150.0
LONGEST_SPAWN_GAP_GAME_UNITS = 400.0
CAPTURE_JITTER_SECONDS = 0.001
WARM_UP_SECONDS = 1.0
SPEED_TOLERANCE_FRACTION = 0.03
GAME_ACCELERATION_GAME_UNITS_PER_SECOND_SQUARED = 3.6
PLACEHOLDER_BOX = PixelBox(left=0, top=0, width=1, height=1)


@dataclass
class SimulatedGame:
    speed_at: Callable[[float], float]
    pixels_per_game_unit: float
    random_source: random.Random
    obstacle_distances_game_units: list[float] = field(default_factory=lambda: [SPAWN_DISTANCE_GAME_UNITS])
    next_spawn_gap_game_units: float = 250.0
    game_frame_index: int = 0
    is_frozen: bool = False

    def advance_to(self, time_seconds: float) -> None:
        while (self.game_frame_index + 1) / GAME_FRAMES_PER_SECOND <= time_seconds:
            self.game_frame_index += 1
            if not self.is_frozen:
                self.step(self.speed_at(self.game_frame_index / GAME_FRAMES_PER_SECOND) / GAME_FRAMES_PER_SECOND)

    def step(self, travel_game_units: float) -> None:
        self.obstacle_distances_game_units = [distance - travel_game_units for distance in self.obstacle_distances_game_units]
        self.obstacle_distances_game_units = [distance for distance in self.obstacle_distances_game_units if distance > -30]
        if SPAWN_DISTANCE_GAME_UNITS - self.obstacle_distances_game_units[-1] >= self.next_spawn_gap_game_units:
            self.obstacle_distances_game_units.append(SPAWN_DISTANCE_GAME_UNITS)
            self.next_spawn_gap_game_units = self.random_source.uniform(SHORTEST_SPAWN_GAP_GAME_UNITS, LONGEST_SPAWN_GAP_GAME_UNITS)

    def capture_obstacles(self) -> list[Obstacle]:
        return [self.build_obstacle(distance) for distance in self.obstacle_distances_game_units if distance >= 0]

    def build_obstacle(self, distance_game_units: float) -> Obstacle:
        quantized_distance_game_units = round(distance_game_units * self.pixels_per_game_unit) / self.pixels_per_game_unit
        return Obstacle(
            box=PLACEHOLDER_BOX,
            distance_game_units=quantized_distance_game_units,
            width_game_units=15.0,
            height_game_units=27.0,
            bottom_above_ground_game_units=0.0,
            is_cut_off_by_scan_edge=False,
        )


def list_capture_times(duration_seconds: float, capture_fps: float, random_source: random.Random) -> list[float]:
    capture_times = []
    previous_time_seconds = 0.0
    for capture_index in range(int(duration_seconds * capture_fps)):
        jittered_time_seconds = capture_index / capture_fps + random_source.gauss(0.0, CAPTURE_JITTER_SECONDS)
        previous_time_seconds = max(previous_time_seconds + 1e-4, jittered_time_seconds)
        capture_times.append(previous_time_seconds)
    return capture_times


def run_simulation(
    speed_at: Callable[[float], float], duration_seconds: float, capture_fps: float, pixels_per_game_unit: float, seed: int = 0
) -> list[tuple[float, float | None]]:
    random_source = random.Random(seed)
    game = SimulatedGame(speed_at=speed_at, pixels_per_game_unit=pixels_per_game_unit, random_source=random_source)
    estimator = SpeedEstimator()
    estimates = []
    for capture_time_seconds in list_capture_times(duration_seconds, capture_fps, random_source):
        game.advance_to(capture_time_seconds)
        estimates.append((capture_time_seconds, update_speed_estimate(estimator, game.capture_obstacles(), capture_time_seconds)))
    return estimates


def assert_estimates_track_speed(estimates: list[tuple[float, float | None]], speed_at: Callable[[float], float], start_seconds: float) -> None:
    checked_estimates = [(time_seconds, estimate) for time_seconds, estimate in estimates if time_seconds >= start_seconds]
    assert checked_estimates
    for time_seconds, estimate in checked_estimates:
        assert estimate is not None
        assert estimate == pytest.approx(speed_at(time_seconds), rel=SPEED_TOLERANCE_FRACTION)


@pytest.mark.parametrize("speed_game_units_per_second", [360.0, 600.0, 780.0])
@pytest.mark.parametrize("pixels_per_game_unit", [1.0, 2.0])
@pytest.mark.parametrize("capture_fps", [45.0, 120.0, 300.0])
def test_constant_speed_is_recovered(speed_game_units_per_second: float, pixels_per_game_unit: float, capture_fps: float) -> None:
    def speed_at(time_seconds: float) -> float:
        return speed_game_units_per_second

    estimates = run_simulation(speed_at, 6.0, capture_fps, pixels_per_game_unit)
    assert_estimates_track_speed(estimates, speed_at, WARM_UP_SECONDS)


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_accelerating_game_is_followed(seed: int) -> None:
    def speed_at(time_seconds: float) -> float:
        return 360.0 + GAME_ACCELERATION_GAME_UNITS_PER_SECOND_SQUARED * time_seconds

    estimates = run_simulation(speed_at, 30.0, 200.0, 1.94, seed)
    assert_estimates_track_speed(estimates, speed_at, WARM_UP_SECONDS)


def test_unknown_before_any_movement_is_measured() -> None:
    assert update_speed_estimate(SpeedEstimator(), [], 0.0) is None


def test_speed_becomes_unknown_when_obstacles_stop_moving() -> None:
    random_source = random.Random(0)
    game = SimulatedGame(speed_at=lambda time_seconds: 500.0, pixels_per_game_unit=2.0, random_source=random_source)
    estimator = SpeedEstimator()
    estimate = None
    for capture_time_seconds in list_capture_times(4.0, 200.0, random_source):
        game.is_frozen = capture_time_seconds >= 2.0
        game.advance_to(capture_time_seconds)
        estimate = update_speed_estimate(estimator, game.capture_obstacles(), capture_time_seconds)
        if capture_time_seconds < 2.0 and capture_time_seconds > WARM_UP_SECONDS:
            assert estimate == pytest.approx(500.0, rel=SPEED_TOLERANCE_FRACTION)
    assert estimate is None


def test_new_run_at_lower_speed_takes_over() -> None:
    new_run_start_seconds = 4.0

    def speed_at(time_seconds: float) -> float:
        return 780.0 if time_seconds < new_run_start_seconds else 360.0

    estimates = run_simulation(speed_at, 8.0, 200.0, 1.94)
    settled_after_seconds = new_run_start_seconds + 1.5
    assert_estimates_track_speed(estimates, speed_at, settled_after_seconds)


def make_obstacle_at(distance_game_units: float) -> Obstacle:
    return Obstacle(
        box=PLACEHOLDER_BOX,
        distance_game_units=distance_game_units,
        width_game_units=15.0,
        height_game_units=27.0,
        bottom_above_ground_game_units=0.0,
        is_cut_off_by_scan_edge=False,
    )


def test_time_to_collision_uses_nearest_obstacle() -> None:
    obstacles = [make_obstacle_at(300.0), make_obstacle_at(120.0)]
    assert estimate_time_to_collision_seconds(obstacles, 400.0) == pytest.approx(0.3)


@pytest.mark.parametrize("speed_game_units_per_second", [None, 0.0])
def test_time_to_collision_is_unknown_without_speed(speed_game_units_per_second: float | None) -> None:
    assert estimate_time_to_collision_seconds([make_obstacle_at(100.0)], speed_game_units_per_second) is None


def test_time_to_collision_is_unknown_without_obstacles() -> None:
    assert estimate_time_to_collision_seconds([], 400.0) is None


def test_speed_is_kept_through_a_gap_without_obstacles() -> None:
    estimator = SpeedEstimator()
    speed_game_units_per_second = 400.0
    capture_interval_seconds = 0.005
    time_seconds = 0.0
    while time_seconds < 1.0:
        distance_game_units = 500.0 - speed_game_units_per_second * time_seconds
        update_speed_estimate(estimator, [make_obstacle_at(distance_game_units)], time_seconds)
        time_seconds += capture_interval_seconds
    gap_end_seconds = time_seconds + 1.5
    estimate = None
    while time_seconds < gap_end_seconds:
        estimate = update_speed_estimate(estimator, [], time_seconds)
        time_seconds += capture_interval_seconds
    assert estimate == pytest.approx(speed_game_units_per_second, rel=SPEED_TOLERANCE_FRACTION)


def test_speed_is_forgotten_soon_after_obstacles_freeze() -> None:
    estimator = SpeedEstimator()
    time_seconds = 0.0
    while time_seconds < 1.0:
        update_speed_estimate(estimator, [make_obstacle_at(500.0 - 400.0 * time_seconds)], time_seconds)
        time_seconds += 0.005
    frozen_distance_game_units = 500.0 - 400.0 * time_seconds
    freeze_start_seconds = time_seconds
    estimate = 0.0
    while time_seconds < freeze_start_seconds + 0.2:
        estimate = update_speed_estimate(estimator, [make_obstacle_at(frozen_distance_game_units)], time_seconds)
        time_seconds += 0.005
    assert estimate is None
