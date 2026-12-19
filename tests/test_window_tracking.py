import config
from window import (
    GeometryChange,
    WindowGeometry,
    WindowInfo,
    WindowTracker,
    classify_geometry_change,
    is_geometry_check_due,
    is_window_settling,
    read_current_geometry,
    start_tracking,
    update_tracker,
)

ORIGINAL_GEOMETRY = WindowGeometry(left_pixels=100, top_pixels=100, width_pixels=1200, height_pixels=700)
MOVED_GEOMETRY = WindowGeometry(left_pixels=300, top_pixels=150, width_pixels=1200, height_pixels=700)
RESIZED_GEOMETRY = WindowGeometry(left_pixels=100, top_pixels=100, width_pixels=900, height_pixels=700)
SETTLE_SECONDS = config.WINDOW_SETTLE_SECONDS
TINY_SECONDS = 0.01


def make_tracker() -> WindowTracker:
    return start_tracking(WindowInfo(handle=1, title="Chrome", geometry=ORIGINAL_GEOMETRY), now_seconds=0.0)


def test_classify_unchanged_moved_and_resized() -> None:
    assert classify_geometry_change(ORIGINAL_GEOMETRY, ORIGINAL_GEOMETRY) == GeometryChange.UNCHANGED
    assert classify_geometry_change(ORIGINAL_GEOMETRY, MOVED_GEOMETRY) == GeometryChange.MOVED
    assert classify_geometry_change(ORIGINAL_GEOMETRY, RESIZED_GEOMETRY) == GeometryChange.RESIZED


def test_geometry_check_waits_for_interval() -> None:
    tracker = make_tracker()
    assert not is_geometry_check_due(tracker, config.WINDOW_GEOMETRY_CHECK_INTERVAL_SECONDS - TINY_SECONDS)
    assert is_geometry_check_due(tracker, config.WINDOW_GEOMETRY_CHECK_INTERVAL_SECONDS)


def test_unchanged_window_never_needs_recalibration() -> None:
    tracker = make_tracker()
    assert not any(update_tracker(tracker, ORIGINAL_GEOMETRY, float(seconds)) for seconds in range(1, 20))


def test_move_triggers_one_recalibration_after_settling() -> None:
    tracker = make_tracker()
    assert not update_tracker(tracker, MOVED_GEOMETRY, 1.0)
    assert is_window_settling(tracker)
    assert not update_tracker(tracker, MOVED_GEOMETRY, 1.0 + SETTLE_SECONDS - TINY_SECONDS)
    assert update_tracker(tracker, MOVED_GEOMETRY, 1.0 + SETTLE_SECONDS)
    assert not update_tracker(tracker, MOVED_GEOMETRY, 2.0 + SETTLE_SECONDS)
    assert tracker.geometry == MOVED_GEOMETRY


def test_resize_triggers_recalibration_after_settling() -> None:
    tracker = make_tracker()
    assert not update_tracker(tracker, RESIZED_GEOMETRY, 1.0)
    assert update_tracker(tracker, RESIZED_GEOMETRY, 1.0 + SETTLE_SECONDS)


def test_continuous_dragging_postpones_recalibration_until_still() -> None:
    tracker = make_tracker()
    drag_seconds = [1.0, 1.1, 1.2, 1.3, 1.4]
    for step_index, seconds in enumerate(drag_seconds):
        dragged_geometry = WindowGeometry(100 + step_index * 10, 100, 1200, 700)
        assert not update_tracker(tracker, dragged_geometry, seconds)
    assert not update_tracker(tracker, tracker.geometry, drag_seconds[-1] + SETTLE_SECONDS - TINY_SECONDS)
    assert update_tracker(tracker, tracker.geometry, drag_seconds[-1] + SETTLE_SECONDS)


class ClosedWindow:
    isAlive = False


class BrokenWindow:
    @property
    def isAlive(self) -> bool:
        raise RuntimeError("window vanished")


def test_closed_or_broken_window_has_no_geometry() -> None:
    assert read_current_geometry(ClosedWindow()) is None
    assert read_current_geometry(BrokenWindow()) is None
