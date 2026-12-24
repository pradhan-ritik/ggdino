import numpy as np
import pytest

import config
from calibration import PixelBox
from debug_overlay import (
    DebugReadout,
    FpsCounter,
    choose_overlay_position,
    compose_debug_view,
    compose_status_view,
    do_boxes_overlap,
    format_readout_lines,
    record_frame,
)

SCREEN = PixelBox(left=0, top=0, width=3440, height=1440)
PANEL_HEIGHT_PIXELS = config.OVERLAY_PANEL_PADDING_PIXELS * 2 + config.OVERLAY_PANEL_LINE_HEIGHT_PIXELS * 3


def make_strip(width_pixels: int = 700, height_pixels: int = 120) -> np.ndarray:
    return np.full((height_pixels, width_pixels, 3), 33, dtype=np.uint8)


def test_fps_counter_needs_two_frames_then_smooths() -> None:
    fps_counter = FpsCounter()
    assert record_frame(fps_counter, 0.0) is None
    assert record_frame(fps_counter, 0.01) == pytest.approx(100.0)
    smoothed_fps = record_frame(fps_counter, 0.03)
    assert smoothed_fps is not None and 50.0 < smoothed_fps < 100.0


def test_readout_shows_placeholders_for_missing_values() -> None:
    lines = format_readout_lines(DebugReadout(status="Looking"))
    assert lines[0] == "Looking"
    assert "FPS --" in lines[1]
    assert "speed --" in lines[2] and "time to collision --" in lines[2]


def test_readout_shows_values_with_units() -> None:
    readout = DebugReadout(status="ok", fps=120.4, pixels_per_game_unit=1.0, match_confidence=0.99, speed_game_units_per_second=360.0, time_to_collision_seconds=0.42)
    lines = format_readout_lines(readout)
    assert "FPS 120" in lines[1] and "1.000 px/unit" in lines[1] and "match 0.99" in lines[1]
    assert "360 units/s" in lines[2] and "0.42 s" in lines[2]


def test_debug_view_draws_boxes_below_panel_without_changing_strip() -> None:
    strip = make_strip()
    original_strip = strip.copy()
    dino_box = PixelBox(left=10, top=60, width=44, height=47)
    scan_area = PixelBox(left=10, top=7, width=600, height=100)
    view = compose_debug_view(strip, dino_box, scan_area, DebugReadout(status="ok"))
    assert np.array_equal(strip, original_strip)
    assert view.shape == (PANEL_HEIGHT_PIXELS + 120, 700, 3)
    image_part = view[PANEL_HEIGHT_PIXELS:]
    assert tuple(image_part[dino_box.top, dino_box.left + 5]) == config.OVERLAY_DINO_BOX_COLOR_BGR
    assert tuple(image_part[scan_area.top, scan_area.left + 300]) == config.OVERLAY_SCAN_AREA_COLOR_BGR


def test_wide_strip_is_shrunk_to_maximum_width() -> None:
    wide_strip = make_strip(width_pixels=2000, height_pixels=300)
    view = compose_debug_view(wide_strip, PixelBox(0, 0, 10, 10), PixelBox(0, 0, 100, 100), DebugReadout(status="ok"))
    assert view.shape[1] == config.OVERLAY_MAXIMUM_IMAGE_WIDTH_PIXELS


def test_narrow_strip_is_padded_to_fit_text() -> None:
    narrow_strip = make_strip(width_pixels=100, height_pixels=40)
    view = compose_debug_view(narrow_strip, PixelBox(0, 0, 10, 10), PixelBox(0, 0, 100, 40), DebugReadout(status="ok"))
    assert view.shape[1] == config.OVERLAY_MINIMUM_WIDTH_PIXELS


def test_status_view_is_only_the_panel() -> None:
    assert compose_status_view(DebugReadout(status="Looking")).shape == (PANEL_HEIGHT_PIXELS, config.OVERLAY_MINIMUM_WIDTH_PIXELS, 3)


def test_overlay_goes_right_of_window_when_there_is_room() -> None:
    game_window = PixelBox(left=100, top=100, width=1200, height=700)
    protected_area = PixelBox(left=300, top=250, width=650, height=110)
    left, top = choose_overlay_position(game_window, protected_area, 700, 190, SCREEN)
    assert (left, top) == (game_window.right + config.OVERLAY_GAP_PIXELS, game_window.top)


def test_overlay_goes_below_window_when_right_side_is_full() -> None:
    game_window = PixelBox(left=2000, top=100, width=1400, height=700)
    protected_area = PixelBox(left=2200, top=250, width=650, height=110)
    left, top = choose_overlay_position(game_window, protected_area, 700, 190, SCREEN)
    assert (left, top) == (game_window.left, game_window.bottom + config.OVERLAY_GAP_PIXELS)


@pytest.mark.parametrize("protected_top_pixels", [250, 1250])
def test_overlay_on_maximized_window_never_covers_captured_area(protected_top_pixels: int) -> None:
    protected_area = PixelBox(left=300, top=protected_top_pixels, width=650, height=110)
    left, top = choose_overlay_position(SCREEN, protected_area, 700, 190, SCREEN)
    overlay_box = PixelBox(left, top, 700, 190 + config.OVERLAY_TITLE_BAR_ALLOWANCE_PIXELS)
    assert not do_boxes_overlap(overlay_box, protected_area)
    assert left >= 0 and top >= 0 and overlay_box.bottom <= SCREEN.bottom
