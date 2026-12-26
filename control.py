from collections.abc import Callable
from dataclasses import dataclass, field
from enum import Enum
from typing import Protocol

from pynput import keyboard

import config
from vision import Obstacle, ObstacleKind, find_nearest_obstacle, list_obstacles_ahead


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


def find_next_threat(obstacles: list[Obstacle]) -> Obstacle | None:
    threats = [obstacle for obstacle in list_obstacles_ahead(obstacles) if obstacle.kind != ObstacleKind.HIGH_BIRD]
    return find_nearest_obstacle(threats)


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
    next_threat = find_next_threat(obstacles)
    if next_threat is None or next_threat.kind == ObstacleKind.MID_BIRD:
        return False
    decision_speed = choose_decision_speed(speed_game_units_per_second)
    time_to_collision_seconds = next_threat.distance_game_units / decision_speed
    return time_to_collision_seconds <= choose_jump_time_to_collision_seconds(next_threat.width_game_units, decision_speed)


def should_duck(obstacles: list[Obstacle], speed_game_units_per_second: float | None) -> bool:
    next_threat = find_next_threat(obstacles)
    if next_threat is None or next_threat.kind != ObstacleKind.MID_BIRD:
        return False
    decision_speed = choose_decision_speed(speed_game_units_per_second)
    return next_threat.distance_game_units / decision_speed <= config.DUCK_TIME_TO_COLLISION_SECONDS


def compute_duck_duration_seconds(bird: Obstacle, speed_game_units_per_second: float) -> float:
    distance_until_passed = bird.distance_game_units + bird.width_game_units + config.DUCKING_DINO_WIDTH_GAME_UNITS
    return distance_until_passed / speed_game_units_per_second + config.DUCK_RELEASE_MARGIN_SECONDS


class PlayerAction(Enum):
    WAIT = "waiting"
    JUMP = "jump"
    AIRBORNE = "in the air"
    DROP = "dropping"
    DUCK = "ducking"


@dataclass
class MovementState:
    pressed_seconds: float | None = None
    drop_at_seconds: float | None = None
    dropped_seconds: float | None = None
    duck_until_seconds: float | None = None


@dataclass(frozen=True)
class GameView:
    obstacles: list[Obstacle]
    speed_game_units_per_second: float | None
    are_obstacles_moving: bool
    is_dino_in_place: bool


def is_jump_key_due_for_release(movement_state: MovementState, now_seconds: float) -> bool:
    return movement_state.pressed_seconds is None or now_seconds - movement_state.pressed_seconds >= config.JUMP_KEY_HOLD_SECONDS


def compute_drop_delay_seconds(obstacle: Obstacle, speed_game_units_per_second: float) -> float | None:
    distance_until_passed = obstacle.distance_game_units + obstacle.width_game_units + config.DINO_COLLISION_WIDTH_GAME_UNITS
    seconds_until_passed = distance_until_passed / speed_game_units_per_second
    seconds_until_clear_of_ground = compute_latest_jump_seconds()
    drop_delay_seconds = max(seconds_until_clear_of_ground, seconds_until_passed - config.SECONDS_FROM_DROP_PRESS_TO_LARGE_CACTUS_HEIGHT)
    if drop_delay_seconds > config.LATEST_USEFUL_DROP_SECONDS_AFTER_JUMP:
        return None
    return drop_delay_seconds


def has_jumped_recently(movement_state: MovementState, now_seconds: float) -> bool:
    if movement_state.pressed_seconds is None:
        return False
    return now_seconds - movement_state.pressed_seconds < config.LONGEST_AIRTIME_AFTER_PRESS_SECONDS


def is_dino_on_ground(movement_state: MovementState, game_view: GameView, now_seconds: float) -> bool:
    return game_view.is_dino_in_place or not has_jumped_recently(movement_state, now_seconds)


def start_jump(key_sender: KeySender, movement_state: MovementState, game_view: GameView, now_seconds: float) -> PlayerAction:
    next_threat = find_next_threat(game_view.obstacles)
    if next_threat is None or not press_key(key_sender, keyboard.Key.up):
        return PlayerAction.WAIT
    drop_delay_seconds = compute_drop_delay_seconds(next_threat, choose_decision_speed(game_view.speed_game_units_per_second))
    movement_state.pressed_seconds = now_seconds
    movement_state.drop_at_seconds = None if drop_delay_seconds is None else now_seconds + drop_delay_seconds
    return PlayerAction.JUMP


def is_drop_due(movement_state: MovementState, now_seconds: float) -> bool:
    return movement_state.drop_at_seconds is not None and now_seconds >= movement_state.drop_at_seconds


def start_drop(key_sender: KeySender, movement_state: MovementState, now_seconds: float) -> PlayerAction:
    movement_state.drop_at_seconds = None
    if not press_key(key_sender, keyboard.Key.down):
        return PlayerAction.AIRBORNE
    movement_state.dropped_seconds = now_seconds
    return PlayerAction.DROP


def is_dropping(movement_state: MovementState, now_seconds: float) -> bool:
    if movement_state.dropped_seconds is None:
        return False
    return now_seconds - movement_state.dropped_seconds < config.SECONDS_FROM_DROP_PRESS_TO_LANDING


def start_duck(key_sender: KeySender, movement_state: MovementState, game_view: GameView, now_seconds: float) -> PlayerAction:
    next_threat = find_next_threat(game_view.obstacles)
    if next_threat is None or not press_key(key_sender, keyboard.Key.down):
        return PlayerAction.WAIT
    duck_duration_seconds = compute_duck_duration_seconds(next_threat, choose_decision_speed(game_view.speed_game_units_per_second))
    movement_state.duck_until_seconds = now_seconds + duck_duration_seconds
    return PlayerAction.DUCK


def is_ducking(movement_state: MovementState, now_seconds: float) -> bool:
    return movement_state.duck_until_seconds is not None and now_seconds < movement_state.duck_until_seconds


def finish_drop_or_duck(key_sender: KeySender, movement_state: MovementState) -> None:
    movement_state.dropped_seconds = None
    movement_state.duck_until_seconds = None
    release_key(key_sender, keyboard.Key.down)


def play_frame(key_sender: KeySender, movement_state: MovementState, game_view: GameView, now_seconds: float) -> PlayerAction:
    if not is_jump_key_due_for_release(movement_state, now_seconds):
        return PlayerAction.JUMP
    release_key(key_sender, keyboard.Key.up)
    if is_dropping(movement_state, now_seconds):
        return PlayerAction.DROP
    if is_ducking(movement_state, now_seconds):
        return PlayerAction.DUCK
    finish_drop_or_duck(key_sender, movement_state)
    if not is_dino_on_ground(movement_state, game_view, now_seconds):
        return start_drop(key_sender, movement_state, now_seconds) if is_drop_due(movement_state, now_seconds) else PlayerAction.AIRBORNE
    if not game_view.are_obstacles_moving:
        return PlayerAction.WAIT
    if should_duck(game_view.obstacles, game_view.speed_game_units_per_second):
        return start_duck(key_sender, movement_state, game_view, now_seconds)
    if not should_jump(game_view.obstacles, game_view.speed_game_units_per_second, is_dino_on_ground=True):
        return PlayerAction.WAIT
    return start_jump(key_sender, movement_state, game_view, now_seconds)
