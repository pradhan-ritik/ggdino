import pytest
from pynput.keyboard import Key

import config
from control import GameView, MovementState, KeySender, PlayerAction, play_frame
from key_sender_fakes import FocusSwitch, RecordingKeyboard
from obstacle_builders import make_obstacle
from vision import SpeedEstimator, are_obstacles_moving, update_speed_estimate

NEAR_CACTUS = make_obstacle(40)
SPEED = 340.0
FRAME_SECONDS = 1 / 60


def make_view(is_dino_in_place: bool = True, is_moving: bool = True) -> GameView:
    return GameView([NEAR_CACTUS], SPEED, are_obstacles_moving=is_moving, is_dino_in_place=is_dino_in_place)


@pytest.fixture
def recording_keyboard() -> RecordingKeyboard:
    return RecordingKeyboard()


@pytest.fixture
def key_sender(recording_keyboard: RecordingKeyboard) -> KeySender:
    return KeySender(is_game_focused=FocusSwitch(), keyboard_controller=recording_keyboard)


def test_one_jump_presses_and_releases_the_key_once(key_sender: KeySender, recording_keyboard: RecordingKeyboard) -> None:
    movement_state = MovementState()
    assert play_frame(key_sender, movement_state, make_view(), 0.0) == PlayerAction.JUMP
    assert play_frame(key_sender, movement_state, make_view(), config.INPUT_LATENCY_SECONDS) == PlayerAction.JUMP
    assert play_frame(key_sender, movement_state, make_view(is_dino_in_place=False), config.JUMP_KEY_HOLD_SECONDS) == PlayerAction.AIRBORNE
    assert recording_keyboard.events == [("press", Key.up), ("release", Key.up)]


def test_next_cactus_is_jumped_after_landing(key_sender: KeySender, recording_keyboard: RecordingKeyboard) -> None:
    movement_state = MovementState(pressed_seconds=0.0)
    assert play_frame(key_sender, movement_state, make_view(), 0.6) == PlayerAction.JUMP
    assert recording_keyboard.events == [("press", Key.up)]


def test_still_cactus_on_the_game_over_screen_is_not_jumped(key_sender: KeySender, recording_keyboard: RecordingKeyboard) -> None:
    assert play_frame(key_sender, MovementState(), make_view(is_moving=False), 0.0) == PlayerAction.WAIT
    assert recording_keyboard.events == []


def test_unfocused_window_gets_no_jump(recording_keyboard: RecordingKeyboard) -> None:
    key_sender = KeySender(is_game_focused=FocusSwitch(is_focused=False), keyboard_controller=recording_keyboard)
    assert play_frame(key_sender, MovementState(), make_view(), 0.0) == PlayerAction.WAIT
    assert recording_keyboard.events == []


def test_obstacles_count_as_moving_only_while_they_move() -> None:
    estimator = SpeedEstimator()
    for frame in range(10):
        update_speed_estimate(estimator, [make_obstacle(300 - SPEED * frame * FRAME_SECONDS)], frame * FRAME_SECONDS)
    assert are_obstacles_moving(estimator, 9 * FRAME_SECONDS)
    for frame in range(10, 20):
        update_speed_estimate(estimator, [make_obstacle(300 - SPEED * 9 * FRAME_SECONDS)], frame * FRAME_SECONDS)
    assert not are_obstacles_moving(estimator, 19 * FRAME_SECONDS)


def test_obstacles_first_seen_standing_still_are_not_moving() -> None:
    estimator = SpeedEstimator()
    for frame in range(3):
        update_speed_estimate(estimator, [make_obstacle(40)], frame * FRAME_SECONDS)
    assert not are_obstacles_moving(estimator, 2 * FRAME_SECONDS)


def test_dino_hidden_by_the_fade_still_jumps_if_it_has_not_jumped_recently(key_sender: KeySender, recording_keyboard: RecordingKeyboard) -> None:
    hidden_dino_view = make_view(is_dino_in_place=False)
    movement_state = MovementState(pressed_seconds=0.0)
    assert play_frame(key_sender, movement_state, hidden_dino_view, config.LONGEST_AIRTIME_AFTER_PRESS_SECONDS / 2) == PlayerAction.AIRBORNE
    assert play_frame(key_sender, movement_state, hidden_dino_view, config.LONGEST_AIRTIME_AFTER_PRESS_SECONDS) == PlayerAction.JUMP
    assert recording_keyboard.events == [("press", Key.up)]
