from pathlib import Path

import cv2
import pytest

import config
from calibration import calibrate, convert_to_gray, load_template
from obstacle_builders import make_bird, make_obstacle
from vision import ObstacleKind, ObstacleSpeeds, StripLayout, detect_obstacles, list_obstacles_ahead, read_obstacle_speed, update_obstacle_speeds

FIXTURES_DIRECTORY = Path(__file__).parent / "fixtures"
TOLERANCE_GAME_UNITS = 2.0
MEASURED_BIRD_WIDTH_GAME_UNITS = 42
MEASURED_HEIGHT_BY_WINGS = {"up": 26, "down": 30}
MEASURED_BOTTOM_BY_BIRD = {
    (ObstacleKind.LOW_BIRD, "up"): 5,
    (ObstacleKind.LOW_BIRD, "down"): -5,
    (ObstacleKind.MID_BIRD, "up"): 30,
    (ObstacleKind.MID_BIRD, "down"): 20,
    (ObstacleKind.HIGH_BIRD, "up"): 55,
    (ObstacleKind.HIGH_BIRD, "down"): 45,
}
CACTUS_SPEED = 500.0
BIRD_SPEED = 450.0
FRAME_SECONDS = 0.01
SPEED_TOLERANCE = 5.0


def build_file_name(theme: str, kind: ObstacleKind, wings: str) -> str:
    height_name = kind.value.split()[0]
    return f"{theme}_bird_{height_name}_wings_{wings}_2_00_px_per_unit.png"


@pytest.mark.parametrize("theme", ["dark_theme", "real_night"])
@pytest.mark.parametrize("kind, wings", sorted(MEASURED_BOTTOM_BY_BIRD, key=str))
def test_bird_height_and_size_match_hand_measurements(theme: str, kind: ObstacleKind, wings: str) -> None:
    frame = cv2.imread(str(FIXTURES_DIRECTORY / build_file_name(theme, kind, wings)))
    calibration = calibrate(frame, load_template())
    assert calibration is not None
    layout = StripLayout(calibration.dino_box, calibration.scan_area, calibration.pixels_per_game_unit)
    birds = list_obstacles_ahead(detect_obstacles(convert_to_gray(frame), layout))
    assert [bird.kind for bird in birds] == [kind]
    measured = (birds[0].width_game_units, birds[0].height_game_units, birds[0].bottom_above_ground_game_units)
    expected = (MEASURED_BIRD_WIDTH_GAME_UNITS, MEASURED_HEIGHT_BY_WINGS[wings], MEASURED_BOTTOM_BY_BIRD[(kind, wings)])
    assert measured == pytest.approx(expected, abs=TOLERANCE_GAME_UNITS)


def test_birds_and_cacti_keep_separate_speeds() -> None:
    speeds = ObstacleSpeeds()
    frame_count = 50
    for frame in range(frame_count):
        now_seconds = frame * FRAME_SECONDS
        obstacles = [
            make_obstacle(300 - CACTUS_SPEED * now_seconds),
            make_bird(ObstacleKind.MID_BIRD, 550 - BIRD_SPEED * now_seconds),
        ]
        update_obstacle_speeds(speeds, obstacles, now_seconds)
    now_seconds = (frame_count - 1) * FRAME_SECONDS
    assert read_obstacle_speed(speeds, make_obstacle(100), now_seconds) == pytest.approx(CACTUS_SPEED, abs=SPEED_TOLERANCE)
    assert read_obstacle_speed(speeds, make_bird(ObstacleKind.MID_BIRD, 100), now_seconds) == pytest.approx(BIRD_SPEED, abs=SPEED_TOLERANCE)


def test_first_bird_uses_the_cactus_speed_until_its_own_is_known() -> None:
    speeds = ObstacleSpeeds()
    speeds.cactus_estimator.smoothed_speed_game_units_per_second = CACTUS_SPEED
    speeds.cactus_estimator.last_accepted_sample_seconds = 0.0
    assert config.SPEED_STALE_SECONDS > FRAME_SECONDS
    assert read_obstacle_speed(speeds, make_bird(ObstacleKind.LOW_BIRD, 100), FRAME_SECONDS) == CACTUS_SPEED
