import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pywinctl

import config
from calibration import PixelBox, crop, tighten_to_foreground
from main import UnsupportedSessionError, ensure_supported_session, read_session_type
from screen_capture import capture_region, create_screen_grabber
from window import choose_window, list_open_windows

SELECTION_WINDOW_TITLE = "Drag a box around the standing dino, then press Enter"


def activate_window(window_handle: int) -> None:
    for native_window in pywinctl.getAllWindows():
        if native_window.getHandle() == window_handle:
            native_window.activate()
            return


def compute_display_scale(image_width_pixels: int) -> float:
    return min(1.0, config.TEMPLATE_SELECTION_MAXIMUM_DISPLAY_WIDTH_PIXELS / image_width_pixels)


def ask_user_for_dino_box(window_image: np.ndarray) -> PixelBox | None:
    display_scale = compute_display_scale(window_image.shape[1])
    display_image = cv2.resize(window_image, None, fx=display_scale, fy=display_scale, interpolation=cv2.INTER_AREA)
    left, top, width, height = cv2.selectROI(SELECTION_WINDOW_TITLE, display_image, showCrosshair=False)
    cv2.destroyAllWindows()
    if width == 0 or height == 0:
        return None
    return PixelBox(
        left=round(left / display_scale),
        top=round(top / display_scale),
        width=round(width / display_scale),
        height=round(height / display_scale),
    )


def describe_template_shape(template: np.ndarray) -> str:
    height_pixels, width_pixels = template.shape[:2]
    measured_aspect_ratio = width_pixels / height_pixels
    expected_aspect_ratio = config.STANDING_DINO_WIDTH_GAME_UNITS / config.STANDING_DINO_HEIGHT_GAME_UNITS
    pixels_per_game_unit = height_pixels / config.STANDING_DINO_HEIGHT_GAME_UNITS
    return (
        f"Template is {width_pixels}x{height_pixels}px. "
        f"Width/height {measured_aspect_ratio:.3f} (expected {expected_aspect_ratio:.3f} for a "
        f"{config.STANDING_DINO_WIDTH_GAME_UNITS}x{config.STANDING_DINO_HEIGHT_GAME_UNITS} unit dino). "
        f"That is {pixels_per_game_unit:.3f} pixels per game unit."
    )


def main() -> int:
    try:
        ensure_supported_session(read_session_type())
    except UnsupportedSessionError as error:
        print(error, file=sys.stderr)
        return config.EXIT_CODE_UNSUPPORTED_SESSION
    chosen_window = choose_window(list_open_windows())
    if chosen_window is None:
        return config.EXIT_CODE_SUCCESS
    activate_window(chosen_window.handle)
    time.sleep(config.WINDOW_ACTIVATION_DELAY_SECONDS)
    window_image = capture_region(create_screen_grabber(), chosen_window.geometry)
    dino_box = ask_user_for_dino_box(window_image)
    if dino_box is None:
        print("No box selected; nothing saved.")
        return config.EXIT_CODE_SUCCESS
    template = tighten_to_foreground(crop(window_image, dino_box))
    if template is None:
        print("The selected box contains no dino pixels; nothing saved.")
        return config.EXIT_CODE_SUCCESS
    Path(config.DINO_TEMPLATE_PATH).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(config.DINO_TEMPLATE_PATH, template)
    print(f"Saved {config.DINO_TEMPLATE_PATH}. {describe_template_shape(template)}")
    return config.EXIT_CODE_SUCCESS


if __name__ == "__main__":
    sys.exit(main())
