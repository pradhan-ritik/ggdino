from collections.abc import Callable
from dataclasses import dataclass, field
from enum import Enum
from typing import Protocol

from pynput import keyboard

import config
from vision import Obstacle, find_nearest_obstacle


class KeyboardController(Protocol):
    def press(self, key: keyboard.Key) -> None: ...

    def release(self, key: keyboard.Key) -> None: ...


@dataclass
class KeySender:
    is_game_focused: Callable[[], bool]
    keyboard_controller: KeyboardController = field(default_factory=keyboard.Controller)
    held_keys: list[keyboard.Key] = field(default_factory=list)


def press_key(key_sender: KeySender, key: keyboard.Key) -> bool:
    if not key_sender.is_game_focused():
        release_all_keys(key_sender)
        return False
    if key in key_sender.held_keys:
        return True
    key_sender.held_keys.append(key)
    key_sender.keyboard_controller.press(key)
    return True


def release_key(key_sender: KeySender, key: keyboard.Key) -> None:
    if key not in key_sender.held_keys:
        return
    key_sender.keyboard_controller.release(key)
    key_sender.held_keys.remove(key)


def release_all_keys(key_sender: KeySender) -> None:
    release_errors = []
    for key in list(key_sender.held_keys):
        try:
            release_key(key_sender, key)
        except Exception as error:
            release_errors.append(error)
    if release_errors:
        raise release_errors[0]


def release_keys_if_unfocused(key_sender: KeySender) -> None:
    if key_sender.held_keys and not key_sender.is_game_focused():
        release_all_keys(key_sender)


def list_obstacles_ahead(obstacles: list[Obstacle]) -> list[Obstacle]:
    return [obstacle for obstacle in obstacles if obstacle.distance_game_units > config.SMALLEST_TRACKABLE_DISTANCE_GAME_UNITS]


def choose_decision_speed(speed_game_units_per_second: float | None) -> float:
    if speed_game_units_per_second is None or speed_game_units_per_second <= 0.0:
        return config.ASSUMED_STARTING_SPEED_GAME_UNITS_PER_SECOND
    return speed_game_units_per_second


def compute_latest_jump_seconds() -> float:
    return config.INPUT_LATENCY_SECONDS + config.SECONDS_FROM_TAKEOFF_TO_CLEAR_LARGE_CACTUS


def compute_earliest_jump_seconds(obstacle_width_game_units: float, speed_game_units_per_second: float) -> float:
    crossing_seconds = (obstacle_width_game_units + config.DINO_COLLISION_WIDTH_GAME_UNITS) / speed_game_units_per_second
    return config.INPUT_LATENCY_SECONDS + config.SECONDS_FROM_TAKEOFF_TO_FALL_BELOW_LARGE_CACTUS - crossing_seconds


def choose_jump_time_to_collision_seconds(obstacle_width_game_units: float, speed_game_units_per_second: float) -> float:
    latest_jump_seconds = compute_latest_jump_seconds()
    earliest_jump_seconds = compute_earliest_jump_seconds(obstacle_width_game_units, speed_game_units_per_second)
    middle_of_window_seconds = (latest_jump_seconds + earliest_jump_seconds) / 2
    preferred_jump_seconds = latest_jump_seconds + config.JUMP_SAFETY_MARGIN_SECONDS
    return max(latest_jump_seconds, min(preferred_jump_seconds, middle_of_window_seconds))


def should_jump(obstacles: list[Obstacle], speed_game_units_per_second: float | None, is_dino_on_ground: bool) -> bool:
    if not is_dino_on_ground:
        return False
    nearest_obstacle = find_nearest_obstacle(list_obstacles_ahead(obstacles))
    if nearest_obstacle is None:
        return False
    decision_speed = choose_decision_speed(speed_game_units_per_second)
    time_to_collision_seconds = nearest_obstacle.distance_game_units / decision_speed
    return time_to_collision_seconds <= choose_jump_time_to_collision_seconds(nearest_obstacle.width_game_units, decision_speed)


class PlayerAction(Enum):
    WAIT = "waiting"
    JUMP = "jump"
    AIRBORNE = "in the air"
    DROP = "dropping"


@dataclass
class JumpState:
    pressed_seconds: float | None = None
    drop_at_seconds: float | None = None
    dropped_seconds: float | None = None


@dataclass(frozen=True)
class GameView:
    obstacles: list[Obstacle]
    speed_game_units_per_second: float | None
    are_obstacles_moving: bool
    is_dino_in_place: bool


def is_jump_key_due_for_release(jump_state: JumpState, now_seconds: float) -> bool:
    return jump_state.pressed_seconds is None or now_seconds - jump_state.pressed_seconds >= config.JUMP_KEY_HOLD_SECONDS


def compute_drop_delay_seconds(obstacle: Obstacle, speed_game_units_per_second: float) -> float | None:
    distance_until_passed = obstacle.distance_game_units + obstacle.width_game_units + config.DINO_COLLISION_WIDTH_GAME_UNITS
    seconds_until_passed = distance_until_passed / speed_game_units_per_second
    seconds_until_clear_of_ground = compute_latest_jump_seconds()
    drop_delay_seconds = max(seconds_until_clear_of_ground, seconds_until_passed - config.SECONDS_FROM_DROP_PRESS_TO_LARGE_CACTUS_HEIGHT)
    if drop_delay_seconds > config.LATEST_USEFUL_DROP_SECONDS_AFTER_JUMP:
        return None
    return drop_delay_seconds


def start_jump(key_sender: KeySender, jump_state: JumpState, game_view: GameView, now_seconds: float) -> PlayerAction:
    nearest_obstacle = find_nearest_obstacle(list_obstacles_ahead(game_view.obstacles))
    if nearest_obstacle is None or not press_key(key_sender, keyboard.Key.up):
        return PlayerAction.WAIT
    drop_delay_seconds = compute_drop_delay_seconds(nearest_obstacle, choose_decision_speed(game_view.speed_game_units_per_second))
    jump_state.pressed_seconds = now_seconds
    jump_state.drop_at_seconds = None if drop_delay_seconds is None else now_seconds + drop_delay_seconds
    return PlayerAction.JUMP


def is_drop_due(jump_state: JumpState, now_seconds: float) -> bool:
    return jump_state.drop_at_seconds is not None and now_seconds >= jump_state.drop_at_seconds


def start_drop(key_sender: KeySender, jump_state: JumpState, now_seconds: float) -> PlayerAction:
    jump_state.drop_at_seconds = None
    if not press_key(key_sender, keyboard.Key.down):
        return PlayerAction.AIRBORNE
    jump_state.dropped_seconds = now_seconds
    return PlayerAction.DROP


def is_dropping(jump_state: JumpState, now_seconds: float) -> bool:
    if jump_state.dropped_seconds is None:
        return False
    return now_seconds - jump_state.dropped_seconds < config.SECONDS_FROM_DROP_PRESS_TO_LANDING


def finish_drop(key_sender: KeySender, jump_state: JumpState) -> None:
    jump_state.dropped_seconds = None
    release_key(key_sender, keyboard.Key.down)


def play_frame(key_sender: KeySender, jump_state: JumpState, game_view: GameView, now_seconds: float) -> PlayerAction:
    if not is_jump_key_due_for_release(jump_state, now_seconds):
        return PlayerAction.JUMP
    release_key(key_sender, keyboard.Key.up)
    if is_dropping(jump_state, now_seconds):
        return PlayerAction.DROP
    finish_drop(key_sender, jump_state)
    if not game_view.is_dino_in_place:
        return start_drop(key_sender, jump_state, now_seconds) if is_drop_due(jump_state, now_seconds) else PlayerAction.AIRBORNE
    if not game_view.are_obstacles_moving:
        return PlayerAction.WAIT
    if not should_jump(game_view.obstacles, game_view.speed_game_units_per_second, is_dino_on_ground=True):
        return PlayerAction.WAIT
    return start_jump(key_sender, jump_state, game_view, now_seconds)
