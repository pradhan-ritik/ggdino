import pytest
from pynput.keyboard import Key

from control import KeySender, press_key, release_all_keys, release_key, release_keys_if_unfocused
from key_sender_fakes import FocusSwitch, RecordingKeyboard
from window import is_window_focused


def make_sender(is_focused: bool = True) -> tuple[KeySender, RecordingKeyboard, FocusSwitch]:
    recording_keyboard = RecordingKeyboard()
    focus_switch = FocusSwitch(is_focused)
    return KeySender(is_game_focused=focus_switch, keyboard_controller=recording_keyboard), recording_keyboard, focus_switch


def test_press_is_sent_while_focused() -> None:
    key_sender, recording_keyboard, _ = make_sender()
    assert press_key(key_sender, Key.up)
    assert recording_keyboard.events == [("press", Key.up)]


def test_press_is_blocked_while_unfocused() -> None:
    key_sender, recording_keyboard, _ = make_sender(is_focused=False)
    assert not press_key(key_sender, Key.up)
    assert recording_keyboard.events == []


def test_held_key_is_pressed_once() -> None:
    key_sender, recording_keyboard, _ = make_sender()
    press_key(key_sender, Key.down)
    press_key(key_sender, Key.down)
    assert recording_keyboard.events == [("press", Key.down)]


def test_only_held_keys_are_released() -> None:
    key_sender, recording_keyboard, _ = make_sender()
    release_key(key_sender, Key.up)
    assert recording_keyboard.events == []


def test_losing_focus_releases_held_keys_once() -> None:
    key_sender, recording_keyboard, focus_switch = make_sender()
    press_key(key_sender, Key.down)
    release_keys_if_unfocused(key_sender)
    assert key_sender.held_keys == [Key.down]
    focus_switch.is_focused = False
    release_keys_if_unfocused(key_sender)
    release_keys_if_unfocused(key_sender)
    assert recording_keyboard.events == [("press", Key.down), ("release", Key.down)]


def test_blocked_press_releases_other_held_keys() -> None:
    key_sender, recording_keyboard, focus_switch = make_sender()
    press_key(key_sender, Key.down)
    focus_switch.is_focused = False
    press_key(key_sender, Key.up)
    assert recording_keyboard.events == [("press", Key.down), ("release", Key.down)]


def test_one_failed_release_does_not_leave_other_keys_held() -> None:
    key_sender, recording_keyboard, _ = make_sender()
    press_key(key_sender, Key.up)
    press_key(key_sender, Key.down)
    recording_keyboard.keys_failing_to_release = {Key.up}
    with pytest.raises(RuntimeError):
        release_all_keys(key_sender)
    assert ("release", Key.down) in recording_keyboard.events


class ClosedWindow:
    @property
    def isActive(self) -> bool:
        raise OSError("window is gone")


def test_closed_window_counts_as_unfocused() -> None:
    assert not is_window_focused(ClosedWindow())
