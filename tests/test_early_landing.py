import pytest
from pynput.keyboard import Key

import config
from control import GameView, MovementState, KeySender, PlayerAction, compute_drop_delay_seconds, play_frame
from key_sender_fakes import FocusSwitch, RecordingKeyboard
from obstacle_builders import make_obstacle

SPEED = 500.0
FRAME_SECONDS = 0.005
FASTEST_MEASURED_LANDING_AFTER_DROP_SECONDS = 0.15


@pytest.mark.parametrize("width", [15, 23, 32, 48, 73])
@pytest.mark.parametrize("speed", [340, 500, 780])
def test_dino_stays_above_the_cactus_until_it_has_passed(width: float, speed: float) -> None:
    obstacle = make_obstacle(speed * 0.15, width_game_units=width)
    drop_delay_seconds = compute_drop_delay_seconds(obstacle, speed)
    if drop_delay_seconds is None:
        return
    passed_seconds = (obstacle.distance_game_units + width + config.DINO_COLLISION_WIDTH_GAME_UNITS) / speed
    assert drop_delay_seconds + config.SECONDS_FROM_DROP_PRESS_TO_LARGE_CACTUS_HEIGHT >= passed_seconds - 1e-9


def test_wide_group_at_low_speed_lands_without_a_drop() -> None:
    assert compute_drop_delay_seconds(make_obstacle(60, width_game_units=73), 300) is None


def play_whole_jump(landing_seconds: float) -> tuple[RecordingKeyboard, list[PlayerAction]]:
    recording_keyboard = RecordingKeyboard()
    key_sender = KeySender(is_game_focused=FocusSwitch(), keyboard_controller=recording_keyboard)
    movement_state = MovementState()
    actions = []
    for frame in range(round(0.8 / FRAME_SECONDS)):
        now_seconds = frame * FRAME_SECONDS
        obstacles = [make_obstacle(70)] if frame == 0 else []
        is_in_place = now_seconds < config.INPUT_LATENCY_SECONDS or now_seconds > landing_seconds
        actions.append(play_frame(key_sender, movement_state, GameView(obstacles, SPEED, True, is_in_place), now_seconds))
    return recording_keyboard, actions


def test_jump_presses_down_once_and_releases_it() -> None:
    recording_keyboard, actions = play_whole_jump(landing_seconds=0.35)
    assert recording_keyboard.events == [("press", Key.up), ("release", Key.up), ("press", Key.down), ("release", Key.down)]
    assert actions[-1] == PlayerAction.WAIT


def test_down_is_not_pressed_after_the_dino_has_landed() -> None:
    recording_keyboard, _ = play_whole_jump(landing_seconds=0.12)
    assert ("press", Key.down) not in recording_keyboard.events


def test_down_is_released_before_the_dino_lands() -> None:
    assert config.DROP_KEY_HOLD_SECONDS < FASTEST_MEASURED_LANDING_AFTER_DROP_SECONDS
