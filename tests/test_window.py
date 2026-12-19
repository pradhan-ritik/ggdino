from collections.abc import Iterator

import config
from window import (
    WindowGeometry,
    WindowInfo,
    choose_window,
    find_rejection_reason,
    format_window_menu,
    is_background_window,
    parse_menu_number,
)


def make_window(title: str, width_pixels: int, height_pixels: int = 600) -> WindowInfo:
    return WindowInfo(handle=hash(title), title=title, geometry=WindowGeometry(0, 0, width_pixels, height_pixels))


def scripted_answers(answers: list[str]) -> Iterator[str]:
    yield from answers


def run_picker(windows: list[WindowInfo], answers: list[str]) -> tuple[WindowInfo | None, list[str]]:
    answer_stream = scripted_answers(answers)
    messages: list[str] = []
    chosen_window = choose_window(windows, read_answer=lambda prompt: next(answer_stream), show_message=messages.append)
    return chosen_window, messages


def test_wide_window_is_accepted() -> None:
    assert find_rejection_reason(make_window("dino", config.MINIMUM_WINDOW_WIDTH_PIXELS)) is None


def test_narrow_window_is_rejected_with_reason() -> None:
    reason = find_rejection_reason(make_window("dino", config.MINIMUM_WINDOW_WIDTH_PIXELS - 1))
    assert reason is not None and "narrow" in reason


def test_short_window_is_rejected_with_reason() -> None:
    reason = find_rejection_reason(make_window("dino", 1000, config.MINIMUM_WINDOW_HEIGHT_PIXELS - 1))
    assert reason is not None and "short" in reason


def test_menu_numbers_windows_and_marks_unusable_ones() -> None:
    menu = format_window_menu([make_window("Chrome", 1200), make_window("Tiny", 100)])
    assert "1. Chrome  [1200x600]" in menu
    assert "2. Tiny  [100x600]  (unusable: too narrow" in menu


def test_menu_number_parsing() -> None:
    assert parse_menu_number(" 2 ", 3) == 2
    assert parse_menu_number("0", 3) is None
    assert parse_menu_number("4", 3) is None
    assert parse_menu_number("abc", 3) is None


def test_picker_returns_chosen_window() -> None:
    windows = [make_window("Editor", 1200), make_window("Chrome", 1200)]
    chosen_window, _ = run_picker(windows, ["2"])
    assert chosen_window == windows[1]


def test_picker_refuses_narrow_window_and_asks_again() -> None:
    windows = [make_window("Tiny", 100), make_window("Chrome", 1200)]
    chosen_window, messages = run_picker(windows, ["1", "2"])
    assert chosen_window == windows[1]
    assert any("Cannot use 'Tiny'" in message for message in messages)


def test_picker_asks_again_on_invalid_input() -> None:
    windows = [make_window("Chrome", 1200)]
    chosen_window, messages = run_picker(windows, ["x", "9", "1"])
    assert chosen_window == windows[0]
    assert sum("Enter a number" in message for message in messages) == 2


def test_picker_can_quit() -> None:
    chosen_window, _ = run_picker([make_window("Chrome", 1200)], ["q"])
    assert chosen_window is None


def test_picker_handles_no_windows() -> None:
    chosen_window, messages = run_picker([], [])
    assert chosen_window is None
    assert messages == ["No open windows found."]


def test_desktop_and_dock_windows_are_background() -> None:
    assert is_background_window(["_NET_WM_WINDOW_TYPE_DESKTOP"])
    assert is_background_window(["_NET_WM_WINDOW_TYPE_DOCK"])
    assert not is_background_window(["_NET_WM_WINDOW_TYPE_NORMAL"])
    assert not is_background_window([])
