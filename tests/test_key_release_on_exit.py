import os
import signal
import threading
from collections.abc import Callable, Iterator
from types import SimpleNamespace

import pytest
from pynput.keyboard import Key

import main
from control import KeySender, press_key
from game_over import GameProgress
from key_sender_fakes import FocusSwitch, RecordingKeyboard
from run_log import FrameTimer

PRESS_THEN_RELEASE = [("press", Key.down), ("release", Key.down)]


@pytest.fixture
def restore_signal_handlers() -> Iterator[None]:
    original_handlers = {quit_signal: signal.getsignal(quit_signal) for quit_signal in main.QUIT_SIGNALS}
    yield
    for quit_signal, original_handler in original_handlers.items():
        signal.signal(quit_signal, original_handler)


def run_with_key_held(monkeypatch: pytest.MonkeyPatch, quit_requested: threading.Event, end_frame: Callable[[], None]) -> RecordingKeyboard:
    recording_keyboard = RecordingKeyboard()
    key_sender = KeySender(is_game_focused=FocusSwitch(), keyboard_controller=recording_keyboard)
    session = SimpleNamespace(
        key_sender=key_sender, has_overlay_pending_events=False, frame_timer=FrameTimer(), game_progress=GameProgress(), requested_game_count=None
    )

    def hold_key_then_end_frame(_: object) -> bool:
        press_key(key_sender, Key.down)
        end_frame()
        return True

    monkeypatch.setattr(main, "run_one_frame", hold_key_then_end_frame)
    try:
        main.run_until_quit(session, quit_requested)
    except (RuntimeError, main.WindowClosedError, KeyboardInterrupt):
        pass
    return recording_keyboard


def test_quit_hotkey_releases_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    quit_requested = threading.Event()
    assert run_with_key_held(monkeypatch, quit_requested, quit_requested.set).events == PRESS_THEN_RELEASE


@pytest.mark.parametrize("quit_signal", main.QUIT_SIGNALS)
def test_quit_signals_release_keys(quit_signal: signal.Signals, monkeypatch: pytest.MonkeyPatch, restore_signal_handlers: None) -> None:
    quit_requested = threading.Event()
    main.install_quit_signal_handlers(quit_requested)

    def send_quit_signal() -> None:
        os.kill(os.getpid(), quit_signal)
        assert quit_requested.wait(timeout=1.0)

    assert run_with_key_held(monkeypatch, quit_requested, send_quit_signal).events == PRESS_THEN_RELEASE


@pytest.mark.parametrize("error", [RuntimeError("crash"), main.WindowClosedError("closed"), KeyboardInterrupt()])
def test_errors_release_keys(error: BaseException, monkeypatch: pytest.MonkeyPatch) -> None:
    def raise_error() -> None:
        raise error

    assert run_with_key_held(monkeypatch, threading.Event(), raise_error).events == PRESS_THEN_RELEASE
