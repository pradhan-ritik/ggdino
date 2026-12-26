from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Protocol

from pynput import keyboard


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
