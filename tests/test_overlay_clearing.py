from types import SimpleNamespace

import pytest

import config
import main
from debug_overlay import FpsCounter
from run_log import FrameTimer
from window import WindowGeometry


def test_debug_window_is_cleared_before_calibrating_again(monkeypatch: pytest.MonkeyPatch) -> None:
    events = []
    clock = SimpleNamespace(now_seconds=100.0)
    monkeypatch.setattr(main.time, "perf_counter", lambda: clock.now_seconds)
    monkeypatch.setattr(main, "release_keys_if_unfocused", lambda _: None)
    monkeypatch.setattr(main, "refresh_window_tracking", lambda *_: None)
    monkeypatch.setattr(main, "is_window_settling", lambda _: False)
    monkeypatch.setattr(main, "show_overlay", lambda *_: events.append("cleared"))
    monkeypatch.setattr(main, "show_status", lambda *_: None)
    monkeypatch.setattr(main, "attempt_calibration", lambda _: events.append("calibrated"))
    session = SimpleNamespace(
        key_sender=None,
        tracker=SimpleNamespace(geometry=WindowGeometry(0, 0, 1200, 700)),
        fps_counter=FpsCounter(),
        frame_timer=FrameTimer(),
        restart_at_seconds=None,
        calibrated_view=None,
        last_calibration_attempt_seconds=None,
        is_game_drawn_on_overlay=True,
        has_overlay_pending_events=False,
    )
    main.run_one_frame(session)
    main.run_one_frame(session)
    assert events == ["cleared"]
    clock.now_seconds += 2 * config.OVERLAY_CLEAR_SECONDS
    main.run_one_frame(session)
    assert events == ["cleared", "calibrated"]
