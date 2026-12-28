from types import SimpleNamespace

import pytest
from pynput.keyboard import Key

import config
import main
from control import KeySender
from key_sender_fakes import RecordingKeyboard

GAME_OVER_SECONDS = 100.0
DUE_SECONDS = GAME_OVER_SECONDS + config.GAME_OVER_RESTART_DELAY_SECONDS
SPACE_TAP = [("press", Key.space), ("release", Key.space)]


def make_session(requested_game_count: int | None, finished_game_count: int, is_focused: bool = True) -> tuple[SimpleNamespace, RecordingKeyboard]:
    recording_keyboard = RecordingKeyboard()
    key_sender = KeySender(is_game_focused=lambda: is_focused, keyboard_controller=recording_keyboard)
    session = SimpleNamespace(
        key_sender=key_sender,
        requested_game_count=requested_game_count,
        run_log=SimpleNamespace(finished_game_count=finished_game_count),
        restart_at_seconds=None,
    )
    return session, recording_keyboard


def test_game_restarts_once_after_the_delay() -> None:
    session, recording_keyboard = make_session(requested_game_count=3, finished_game_count=1)
    main.schedule_restart(session, GAME_OVER_SECONDS)
    main.restart_game_if_due(session, DUE_SECONDS - 0.1)
    assert recording_keyboard.events == []
    main.restart_game_if_due(session, DUE_SECONDS)
    main.restart_game_if_due(session, DUE_SECONDS + 0.1)
    assert recording_keyboard.events == SPACE_TAP


@pytest.mark.parametrize(("requested_game_count", "finished_game_count"), [(None, 1), (3, 3)])
def test_no_restart_without_the_option_or_after_the_last_game(requested_game_count: int | None, finished_game_count: int) -> None:
    session, recording_keyboard = make_session(requested_game_count, finished_game_count)
    main.schedule_restart(session, GAME_OVER_SECONDS)
    main.restart_game_if_due(session, DUE_SECONDS + 10)
    assert recording_keyboard.events == []


def test_no_restart_while_another_window_is_focused() -> None:
    session, recording_keyboard = make_session(requested_game_count=3, finished_game_count=1, is_focused=False)
    main.schedule_restart(session, GAME_OVER_SECONDS)
    main.restart_game_if_due(session, DUE_SECONDS)
    assert recording_keyboard.events == []


def test_game_count_must_be_positive() -> None:
    assert main.parse_arguments([]).games is None
    assert main.parse_arguments(["--games", "10"]).games == 10
    with pytest.raises(SystemExit):
        main.parse_arguments(["--games", "0"])
