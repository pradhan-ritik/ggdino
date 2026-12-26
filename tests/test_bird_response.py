from types import SimpleNamespace

import pytest
from pynput.keyboard import Key

import config
import main
from calibration import PixelBox
from control import GameView, KeySender, MovementState, PlayerAction, is_ducking, play_frame, should_duck, should_jump
from key_sender_fakes import FocusSwitch, RecordingKeyboard
from obstacle_builders import make_bird, make_obstacle
from vision import Obstacle, ObstacleKind

SPEED = 500.0
FRAME_SECONDS = 0.005
NEAR_DISTANCE = SPEED * 0.1
LATEST_WORKABLE_DUCK_SECONDS = 0.15


@pytest.fixture
def recording_keyboard() -> RecordingKeyboard:
    return RecordingKeyboard()


@pytest.fixture
def key_sender(recording_keyboard: RecordingKeyboard) -> KeySender:
    return KeySender(is_game_focused=FocusSwitch(), keyboard_controller=recording_keyboard)


@pytest.mark.parametrize(
    "kind, expected_jump, expected_duck",
    [(ObstacleKind.LOW_BIRD, True, False), (ObstacleKind.MID_BIRD, False, True), (ObstacleKind.HIGH_BIRD, False, False)],
)
def test_response_to_each_bird_height(kind: ObstacleKind, expected_jump: bool, expected_duck: bool) -> None:
    obstacles = [make_bird(kind, NEAR_DISTANCE)]
    assert should_jump(obstacles, SPEED, is_dino_on_ground=True) == expected_jump
    assert should_duck(obstacles, SPEED) == expected_duck


def test_distant_mid_bird_does_not_trigger_a_duck() -> None:
    assert not should_duck([make_bird(ObstacleKind.MID_BIRD, 300)], SPEED)


def test_cactus_behind_a_high_bird_is_still_jumped() -> None:
    assert should_jump([make_bird(ObstacleKind.HIGH_BIRD, 30), make_obstacle(NEAR_DISTANCE)], SPEED, is_dino_on_ground=True)


def play_past(key_sender: KeySender, first_obstacle: Obstacle, seconds: float) -> list[tuple[float, PlayerAction]]:
    movement_state = MovementState()
    actions = []
    for frame in range(round(seconds / FRAME_SECONDS)):
        now_seconds = frame * FRAME_SECONDS
        distance = max(0.0, first_obstacle.distance_game_units - SPEED * now_seconds)
        is_down_held = Key.down in key_sender.held_keys
        own_ducking_body = [make_obstacle(0, width_game_units=15, height_game_units=18)] if is_down_held else []
        obstacles = own_ducking_body + ([make_bird(first_obstacle.kind, distance)] if distance > 0 else [])
        action = play_frame(key_sender, movement_state, GameView(obstacles, SPEED, True, is_dino_in_place=not is_down_held), now_seconds)
        actions.append((now_seconds, action))
    return actions


def test_duck_is_held_until_the_bird_has_passed_and_own_body_is_ignored(key_sender: KeySender, recording_keyboard: RecordingKeyboard) -> None:
    actions = play_past(key_sender, make_bird(ObstacleKind.MID_BIRD, 150), seconds=1.0)
    ducking_seconds = [now_seconds for now_seconds, action in actions if action == PlayerAction.DUCK]
    bird_passed_seconds = (150 + 42 + config.DUCKING_DINO_WIDTH_GAME_UNITS) / SPEED
    assert ducking_seconds[0] <= 150 / SPEED - LATEST_WORKABLE_DUCK_SECONDS
    assert ducking_seconds[-1] >= bird_passed_seconds - FRAME_SECONDS
    assert recording_keyboard.events == [("press", Key.down), ("release", Key.down)]


def test_long_duck_does_not_count_as_a_missing_dino(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(main, "is_dino_present", lambda *_: False)
    calibrated_view = SimpleNamespace(scaled_template=object(), calibration=SimpleNamespace(pixels_per_game_unit=2.0))
    session = SimpleNamespace(movement_state=MovementState(duck_until_seconds=5.0), dino_missing_since_seconds=None)
    dino_box = PixelBox(left=0, top=0, width=1, height=1)
    for now_seconds in (0.0, 1.0, 2.0):
        main.check_dino_still_in_place(session, calibrated_view, None, dino_box, now_seconds)
    assert is_ducking(session.movement_state, 2.0)
    assert not main.has_dino_been_missing_too_long(session.dino_missing_since_seconds, 2.0)
