from dataclasses import dataclass
from typing import Callable

import pywinctl

import config


@dataclass(frozen=True)
class WindowGeometry:
    left_pixels: int
    top_pixels: int
    width_pixels: int
    height_pixels: int


@dataclass(frozen=True)
class WindowInfo:
    handle: int
    title: str
    geometry: WindowGeometry


def read_geometry(native_window: pywinctl.Window) -> WindowGeometry:
    return WindowGeometry(
        left_pixels=native_window.left,
        top_pixels=native_window.top,
        width_pixels=native_window.width,
        height_pixels=native_window.height,
    )


def read_window_types(native_window: pywinctl.Window) -> list[str]:
    try:
        return list(native_window._win.getWmWindowType(text=True) or [])
    except Exception:
        return []


def is_background_window(window_types: list[str]) -> bool:
    return any(window_type in config.UNLISTED_WINDOW_TYPES for window_type in window_types)


def is_listable_window(native_window: pywinctl.Window) -> bool:
    if not native_window.title.strip():
        return False
    if is_background_window(read_window_types(native_window)):
        return False
    if native_window.isMinimized or not native_window.isVisible:
        return False
    return native_window.width > 0 and native_window.height > 0


def list_open_windows() -> list[WindowInfo]:
    return [
        WindowInfo(handle=native_window.getHandle(), title=native_window.title, geometry=read_geometry(native_window))
        for native_window in pywinctl.getAllWindows()
        if is_listable_window(native_window)
    ]


def find_rejection_reason(window: WindowInfo) -> str | None:
    if window.geometry.width_pixels < config.MINIMUM_WINDOW_WIDTH_PIXELS:
        return (
            f"too narrow ({window.geometry.width_pixels}px wide, need at least "
            f"{config.MINIMUM_WINDOW_WIDTH_PIXELS}px for enough reaction time)"
        )
    if window.geometry.height_pixels < config.MINIMUM_WINDOW_HEIGHT_PIXELS:
        return (
            f"too short ({window.geometry.height_pixels}px tall, need at least "
            f"{config.MINIMUM_WINDOW_HEIGHT_PIXELS}px)"
        )
    return None


def format_menu_line(menu_number: int, window: WindowInfo) -> str:
    size_text = f"{window.geometry.width_pixels}x{window.geometry.height_pixels}"
    line = f"{menu_number:>3}. {window.title}  [{size_text}]"
    rejection_reason = find_rejection_reason(window)
    if rejection_reason is None:
        return line
    return f"{line}  (unusable: {rejection_reason})"


def format_window_menu(windows: list[WindowInfo]) -> str:
    menu_lines = [format_menu_line(index + 1, window) for index, window in enumerate(windows)]
    menu_lines.append(f"  {config.WINDOW_MENU_QUIT_KEY}. quit")
    return "\n".join(menu_lines)


def parse_menu_number(answer: str, window_count: int) -> int | None:
    stripped_answer = answer.strip()
    if not stripped_answer.isdigit():
        return None
    menu_number = int(stripped_answer)
    if not 1 <= menu_number <= window_count:
        return None
    return menu_number


def choose_window(
    windows: list[WindowInfo],
    read_answer: Callable[[str], str] = input,
    show_message: Callable[[str], None] = print,
) -> WindowInfo | None:
    if not windows:
        show_message("No open windows found.")
        return None
    show_message(format_window_menu(windows))
    while True:
        answer = read_answer("Choose the window showing chrome://dino: ")
        if answer.strip().lower() == config.WINDOW_MENU_QUIT_KEY:
            return None
        menu_number = parse_menu_number(answer, len(windows))
        if menu_number is None:
            show_message(f"Enter a number from 1 to {len(windows)}, or {config.WINDOW_MENU_QUIT_KEY} to quit.")
            continue
        chosen_window = windows[menu_number - 1]
        rejection_reason = find_rejection_reason(chosen_window)
        if rejection_reason is None:
            return chosen_window
        show_message(f"Cannot use '{chosen_window.title}': {rejection_reason}. Resize it or pick another.")
