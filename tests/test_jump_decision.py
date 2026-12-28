import pytest

import config
from control import should_jump
from obstacle_builders import make_obstacle

CACTUS_SIZES = [(15, 27), (32, 27), (48, 27), (23, 42), (48, 42), (73, 42)]
SPEEDS = [340, 430, 600, 780]
FRAME_SECONDS = 1 / 60
SLOWEST_EXTRA_LATENCY_SECONDS = 0.05
STALLED_TAKEOFF_SECONDS = 0.1
TOP_SPEED = 780
CLEARED_AFTER_PRESS_SECONDS = config.INPUT_LATENCY_SECONDS + config.SECONDS_FROM_TAKEOFF_TO_CLEAR_LARGE_CACTUS
FALLEN_AFTER_PRESS_SECONDS = config.INPUT_LATENCY_SECONDS + config.SECONDS_FROM_TAKEOFF_TO_FALL_BELOW_LARGE_CACTUS


def find_jump_distance(width_game_units: float, height_game_units: float, speed: float, frame_seconds: float = 0.001) -> float:
    distance = 600.0
    while not should_jump([make_obstacle(distance, width_game_units, height_game_units)], speed, is_dino_on_ground=True):
        distance -= speed * frame_seconds
        assert distance > 0, "never jumped"
    return distance


@pytest.mark.parametrize("speed", SPEEDS)
@pytest.mark.parametrize("width, height", CACTUS_SIZES)
def test_jump_clears_every_cactus_group(width: float, height: float, speed: float) -> None:
    distance = find_jump_distance(width, height, speed)
    front_arrives_seconds = distance / speed
    back_leaves_seconds = (distance + width + config.DINO_COLLISION_WIDTH_GAME_UNITS) / speed
    assert front_arrives_seconds >= CLEARED_AFTER_PRESS_SECONDS
    assert back_leaves_seconds <= FALLEN_AFTER_PRESS_SECONDS


@pytest.mark.parametrize("speed", SPEEDS)
def test_narrow_cactus_jump_tolerates_slow_input_or_a_late_frame(speed: float) -> None:
    distance = find_jump_distance(23, 42, speed)
    assert distance / speed >= CLEARED_AFTER_PRESS_SECONDS + SLOWEST_EXTRA_LATENCY_SECONDS
    late_distance = find_jump_distance(23, 42, speed, frame_seconds=FRAME_SECONDS)
    assert late_distance / speed >= CLEARED_AFTER_PRESS_SECONDS


def test_distant_cactus_does_not_trigger_a_jump() -> None:
    assert not should_jump([make_obstacle(300)], 340, is_dino_on_ground=True)


def test_unknown_speed_uses_the_starting_speed() -> None:
    near, far = [make_obstacle(45)], [make_obstacle(120)]
    assert should_jump(near, None, is_dino_on_ground=True)
    assert not should_jump(far, None, is_dino_on_ground=True)


def test_cactus_already_passing_under_the_dino_is_ignored() -> None:
    assert not should_jump([make_obstacle(0, width_game_units=10)], 340, is_dino_on_ground=True)


def test_no_obstacles_means_no_jump() -> None:
    assert not should_jump([], 340, is_dino_on_ground=True)


def test_back_to_back_cacti_are_jumped_once_the_dino_lands() -> None:
    passing_and_next = [make_obstacle(0, width_game_units=5), make_obstacle(40)]
    assert not should_jump(passing_and_next, 340, is_dino_on_ground=False)
    assert should_jump(passing_and_next, 340, is_dino_on_ground=True)


@pytest.mark.parametrize("width, height", CACTUS_SIZES)
def test_top_speed_jump_survives_a_stalled_takeoff(width: float, height: float) -> None:
    distance = find_jump_distance(width, height, TOP_SPEED)
    assert distance / TOP_SPEED >= CLEARED_AFTER_PRESS_SECONDS + STALLED_TAKEOFF_SECONDS
