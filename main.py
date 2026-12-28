import argparse
import os
import signal
import sys
import threading
import time
from dataclasses import dataclass, field

import cv2
import mss
import numpy as np
from pynput import keyboard

import config
from calibration import (
    CalibrationResult,
    PixelBox,
    calibrate,
    clip_box,
    combine_boxes,
    convert_to_gray,
    is_dino_present,
    load_template,
    scale_template_to_calibration,
    translate_box,
)
from control import (
    GameView,
    KeySender,
    MovementState,
    PlayerAction,
    find_next_threat,
    is_ducking,
    play_frame,
    press_key,
    release_all_keys,
    release_keys_if_unfocused,
)
from debug_overlay import DebugReadout, FpsCounter, choose_overlay_position, compose_debug_view, compose_status_view, record_frame
from game_over import (
    GameProgress,
    has_game_just_ended,
    is_game_over_text_visible,
    load_game_over_text_template,
    load_score_digit_templates,
    read_score,
)
from run_log import (
    FrameRecord,
    FrameStage,
    FrameTimer,
    GameEnding,
    GameResult,
    RunLog,
    create_run_log,
    finish_game,
    finish_stage,
    format_games_summary,
    record_game_frame,
    record_if_slow,
    start_next_frame,
)
from screen_capture import capture_region, create_screen_grabber
from vision import (
    ObstacleSpeeds,
    StripLayout,
    detect_obstacles,
    estimate_time_to_collision_seconds,
    is_any_obstacle_moving,
    read_obstacle_speed,
    update_obstacle_speeds,
)
from window import (
    WindowGeometry,
    WindowInfo,
    WindowTracker,
    choose_window,
    is_geometry_check_due,
    is_window_focused,
    is_window_settling,
    list_open_windows,
    open_native_window,
    read_current_geometry,
    start_tracking,
    update_tracker,
)


class UnsupportedSessionError(Exception):
    pass


class WindowClosedError(Exception):
    pass


@dataclass(frozen=True)
class CalibratedView:
    calibration: CalibrationResult
    origin_left_pixels: int
    origin_top_pixels: int
    scaled_template: np.ndarray | None = None


@dataclass
class BotSession:
    native_window: object
    tracker: WindowTracker
    screen_grabber: mss.MSS
    screen_box: PixelBox
    template: np.ndarray
    key_sender: KeySender
    calibrated_view: CalibratedView | None = None
    last_calibration_attempt_seconds: float | None = None
    dino_missing_since_seconds: float | None = None
    overlay_placement: tuple[int, int, int, int] | None = None
    fps_counter: FpsCounter = field(default_factory=FpsCounter)
    obstacle_speeds: ObstacleSpeeds = field(default_factory=ObstacleSpeeds)
    last_overlay_refresh_seconds: float | None = None
    has_overlay_pending_events: bool = False
    is_game_drawn_on_overlay: bool = False
    movement_state: MovementState = field(default_factory=MovementState)
    game_over_text_template: np.ndarray = field(default_factory=load_game_over_text_template)
    game_progress: GameProgress = field(default_factory=GameProgress)
    is_game_over: bool = False
    score_digit_templates: list[np.ndarray] = field(default_factory=load_score_digit_templates)
    final_score: int | None = None
    run_log: RunLog = field(default_factory=create_run_log)
    frame_timer: FrameTimer = field(default_factory=FrameTimer)
    requested_game_count: int | None = None
    restart_at_seconds: float | None = None


def read_session_type() -> str:
    return os.environ.get("XDG_SESSION_TYPE", "").strip().lower()


def describe_unsupported_session(session_type: str) -> str:
    shown_session_type = session_type or "unknown"
    return (
        f"This bot needs an X11 session, but this session is '{shown_session_type}'.\n"
        "See 'Running on Wayland' in README.md to run Chrome and the bot inside Xephyr."
    )


def ensure_supported_session(session_type: str) -> None:
    if session_type == config.SUPPORTED_SESSION_TYPE:
        return
    raise UnsupportedSessionError(describe_unsupported_session(session_type))


def is_session_supported_or_report() -> bool:
    try:
        ensure_supported_session(read_session_type())
    except UnsupportedSessionError as error:
        print(error, file=sys.stderr)
        return False
    return True


def convert_geometry_to_box(geometry: WindowGeometry) -> PixelBox:
    return PixelBox(left=geometry.left_pixels, top=geometry.top_pixels, width=geometry.width_pixels, height=geometry.height_pixels)


def read_screen_box(screen_grabber: mss.MSS) -> PixelBox:
    all_monitors = screen_grabber.monitors[0]
    return PixelBox(left=all_monitors["left"], top=all_monitors["top"], width=all_monitors["width"], height=all_monitors["height"])


def convert_box_to_geometry(box: PixelBox) -> WindowGeometry:
    return WindowGeometry(left_pixels=box.left, top_pixels=box.top, width_pixels=box.width, height_pixels=box.height)


def capture_box(screen_grabber: mss.MSS, screen_region: PixelBox) -> np.ndarray:
    return capture_region(screen_grabber, convert_box_to_geometry(screen_region))


def attempt_calibration(session: BotSession) -> CalibratedView | None:
    visible_window_box = clip_box(convert_geometry_to_box(session.tracker.geometry), session.screen_box)
    if visible_window_box is None:
        return None
    window_frame = capture_box(session.screen_grabber, visible_window_box)
    calibration = calibrate(window_frame, session.template)
    if calibration is None:
        return None
    return CalibratedView(
        calibration=calibration,
        origin_left_pixels=visible_window_box.left,
        origin_top_pixels=visible_window_box.top,
        scaled_template=scale_template_to_calibration(session.template, calibration),
    )


def compute_capture_area_on_screen(calibrated_view: CalibratedView, visible_window_box: PixelBox) -> PixelBox | None:
    calibration = calibrated_view.calibration
    margin_pixels = round(config.CAPTURE_MARGIN_GAME_UNITS * calibration.pixels_per_game_unit)
    needed_area = combine_boxes(calibration.dino_box, calibration.scan_area)
    padded_area = PixelBox(
        left=needed_area.left - margin_pixels,
        top=needed_area.top - margin_pixels,
        width=needed_area.width + 2 * margin_pixels,
        height=needed_area.height + 2 * margin_pixels,
    )
    capture_area = translate_box(padded_area, calibrated_view.origin_left_pixels, calibrated_view.origin_top_pixels)
    return clip_box(capture_area, visible_window_box)


def convert_to_capture_coordinates(box_in_window: PixelBox, calibrated_view: CalibratedView, capture_area: PixelBox) -> PixelBox:
    return translate_box(
        box_in_window,
        calibrated_view.origin_left_pixels - capture_area.left,
        calibrated_view.origin_top_pixels - capture_area.top,
    )


def build_readout(
    status: str,
    fps: float | None,
    calibration: CalibrationResult | None = None,
    speed_game_units_per_second: float | None = None,
    time_to_collision_seconds: float | None = None,
    action: PlayerAction | None = None,
) -> DebugReadout:
    if calibration is None:
        return DebugReadout(status=status, fps=fps)
    return DebugReadout(
        status=status,
        fps=fps,
        pixels_per_game_unit=calibration.pixels_per_game_unit,
        match_confidence=calibration.match_confidence,
        speed_game_units_per_second=speed_game_units_per_second,
        time_to_collision_seconds=time_to_collision_seconds,
        action_text=None if action is None else action.value,
    )


def show_overlay(session: BotSession, view: np.ndarray, protected_area: PixelBox) -> None:
    overlay_height_pixels, overlay_width_pixels = view.shape[:2]
    game_window_box = convert_geometry_to_box(session.tracker.geometry)
    overlay_left, overlay_top = choose_overlay_position(
        game_window_box, protected_area, overlay_width_pixels, overlay_height_pixels, session.screen_box
    )
    placement = (overlay_left, overlay_top, overlay_width_pixels, overlay_height_pixels)
    if placement != session.overlay_placement:
        cv2.moveWindow(config.OVERLAY_WINDOW_TITLE, overlay_left, overlay_top)
        session.overlay_placement = placement
    cv2.imshow(config.OVERLAY_WINDOW_TITLE, view)


def is_overlay_refresh_due(last_overlay_refresh_seconds: float | None, now_seconds: float) -> bool:
    if last_overlay_refresh_seconds is None:
        return True
    return now_seconds - last_overlay_refresh_seconds >= 1.0 / config.OVERLAY_REFRESH_FPS


def claim_overlay_refresh(session: BotSession) -> bool:
    now_seconds = time.perf_counter()
    if not is_overlay_refresh_due(session.last_overlay_refresh_seconds, now_seconds):
        return False
    session.last_overlay_refresh_seconds = now_seconds
    session.has_overlay_pending_events = True
    return True


def show_status(session: BotSession, status: str, fps: float | None) -> None:
    if not claim_overlay_refresh(session):
        return
    show_overlay(session, compose_status_view(build_readout(status, fps)), convert_geometry_to_box(session.tracker.geometry))


def clear_game_from_overlay(session: BotSession, now_seconds: float) -> None:
    status_view = compose_status_view(build_readout("Recalibrating", session.fps_counter.smoothed_fps))
    show_overlay(session, status_view, convert_geometry_to_box(session.tracker.geometry))
    session.is_game_drawn_on_overlay = False
    session.has_overlay_pending_events = True
    session.last_calibration_attempt_seconds = now_seconds + config.OVERLAY_CLEAR_SECONDS - config.CALIBRATION_RETRY_INTERVAL_SECONDS


def track_dino_absence(dino_missing_since_seconds: float | None, is_dino_visible: bool, now_seconds: float) -> float | None:
    if is_dino_visible:
        return None
    if dino_missing_since_seconds is None:
        return now_seconds
    return dino_missing_since_seconds


def has_dino_been_missing_too_long(dino_missing_since_seconds: float | None, now_seconds: float) -> bool:
    if dino_missing_since_seconds is None:
        return False
    return now_seconds - dino_missing_since_seconds >= config.DINO_MISSING_RECALIBRATION_SECONDS


def forget_calibration(session: BotSession) -> None:
    session.calibrated_view = None
    session.obstacle_speeds = ObstacleSpeeds()
    session.last_calibration_attempt_seconds = None
    session.dino_missing_since_seconds = None


def refresh_window_tracking(session: BotSession, now_seconds: float) -> None:
    if not is_geometry_check_due(session.tracker, now_seconds):
        return
    current_geometry = read_current_geometry(session.native_window)
    if current_geometry is None:
        raise WindowClosedError("The game window was closed.")
    if update_tracker(session.tracker, current_geometry, now_seconds):
        forget_calibration(session)


def is_calibration_retry_due(session: BotSession, now_seconds: float) -> bool:
    if session.last_calibration_attempt_seconds is None:
        return True
    return now_seconds - session.last_calibration_attempt_seconds >= config.CALIBRATION_RETRY_INTERVAL_SECONDS


def ensure_calibrated(session: BotSession, now_seconds: float) -> CalibratedView | None:
    if session.calibrated_view is not None:
        return session.calibrated_view
    if not is_calibration_retry_due(session, now_seconds):
        return None
    session.last_calibration_attempt_seconds = now_seconds
    session.calibrated_view = attempt_calibration(session)
    return session.calibrated_view


def check_dino_still_in_place(session: BotSession, calibrated_view: CalibratedView, strip_image: np.ndarray, dino_box_in_strip: PixelBox, now_seconds: float) -> bool:
    is_dino_visible = calibrated_view.scaled_template is not None and is_dino_present(
        strip_image, dino_box_in_strip, calibrated_view.scaled_template, calibrated_view.calibration.pixels_per_game_unit
    )
    is_dino_accounted_for = is_dino_visible or is_ducking(session.movement_state, now_seconds)
    session.dino_missing_since_seconds = track_dino_absence(session.dino_missing_since_seconds, is_dino_accounted_for, now_seconds)
    return is_dino_visible


def read_final_score(session: BotSession, calibrated_view: CalibratedView) -> int | None:
    visible_window_box = clip_box(convert_geometry_to_box(session.tracker.geometry), session.screen_box)
    if visible_window_box is None:
        return None
    gray_window = convert_to_gray(capture_box(session.screen_grabber, visible_window_box))
    calibration = calibrated_view.calibration
    window_layout = StripLayout(calibration.dino_box, calibration.scan_area, calibration.pixels_per_game_unit)
    return read_score(gray_window, window_layout, session.score_digit_templates)


def log_finished_game(session: BotSession, ending: GameEnding) -> None:
    calibrated_view = session.calibrated_view
    session.final_score = None if calibrated_view is None else read_final_score(session, calibrated_view)
    geometry = session.tracker.geometry
    result = GameResult(
        ending=ending,
        score=session.final_score,
        window_width_pixels=geometry.width_pixels,
        window_height_pixels=geometry.height_pixels,
        pixels_per_game_unit=None if calibrated_view is None else calibrated_view.calibration.pixels_per_game_unit,
    )
    finish_game(session.run_log, result)


def has_played_all_games(session: BotSession) -> bool:
    return session.requested_game_count is not None and session.run_log.finished_game_count >= session.requested_game_count


def schedule_restart(session: BotSession, now_seconds: float) -> None:
    if session.requested_game_count is None or has_played_all_games(session):
        return
    session.restart_at_seconds = now_seconds + config.GAME_OVER_RESTART_DELAY_SECONDS


def restart_game_if_due(session: BotSession, now_seconds: float) -> None:
    if session.restart_at_seconds is None or now_seconds < session.restart_at_seconds:
        return
    if not press_key(session.key_sender, keyboard.Key.space):
        return
    time.sleep(config.RESTART_KEY_HOLD_SECONDS)
    release_all_keys(session.key_sender)
    session.restart_at_seconds = now_seconds + config.RESTART_RETRY_SECONDS


def describe_game_over(final_score: int | None) -> str:
    shown_score = "unknown" if final_score is None else str(final_score)
    return f"Game over. Score {shown_score}. Press space to play again."


def update_game_over(session: BotSession, gray_strip: np.ndarray, layout: StripLayout, are_obstacles_moving: bool) -> None:
    if has_game_just_ended(
        session.game_progress,
        are_obstacles_moving,
        lambda: is_game_over_text_visible(gray_strip, layout, session.game_over_text_template),
    ):
        session.is_game_over = True
        log_finished_game(session, GameEnding.DIED)
        schedule_restart(session, time.perf_counter())
        return
    if session.game_progress.is_game_running:
        session.is_game_over = False
        session.restart_at_seconds = None


def choose_status(session: BotSession, is_dino_visible: bool) -> str:
    if session.is_game_over:
        return describe_game_over(session.final_score)
    if is_dino_visible:
        return "Tracking dino. Esc quits."
    return "Dino not in its box; recalibrating if it stays away"


def play_calibrated_frame(session: BotSession, calibrated_view: CalibratedView, fps: float | None, now_seconds: float) -> None:
    visible_window_box = clip_box(convert_geometry_to_box(session.tracker.geometry), session.screen_box)
    capture_area = None if visible_window_box is None else compute_capture_area_on_screen(calibrated_view, visible_window_box)
    if capture_area is None:
        forget_calibration(session)
        show_status(session, "Game area is off screen", fps)
        return
    strip_image = capture_box(session.screen_grabber, capture_area)
    captured_seconds = time.perf_counter()
    finish_stage(session.frame_timer, FrameStage.CAPTURE)
    calibration = calibrated_view.calibration
    layout = StripLayout(
        dino_box=convert_to_capture_coordinates(calibration.dino_box, calibrated_view, capture_area),
        scan_area=convert_to_capture_coordinates(calibration.scan_area, calibrated_view, capture_area),
        pixels_per_game_unit=calibration.pixels_per_game_unit,
    )
    gray_strip = convert_to_gray(strip_image)
    obstacles = detect_obstacles(gray_strip, layout)
    update_obstacle_speeds(session.obstacle_speeds, obstacles, captured_seconds)
    next_threat = find_next_threat(obstacles)
    speed_game_units_per_second = read_obstacle_speed(session.obstacle_speeds, next_threat, captured_seconds)
    is_dino_visible = check_dino_still_in_place(session, calibrated_view, strip_image, layout.dino_box, now_seconds)
    are_obstacles_moving = is_any_obstacle_moving(session.obstacle_speeds, captured_seconds)
    update_game_over(session, gray_strip, layout, are_obstacles_moving)
    game_view = GameView(
        obstacles=obstacles,
        speed_game_units_per_second=speed_game_units_per_second,
        are_obstacles_moving=are_obstacles_moving,
        is_dino_in_place=is_dino_visible,
    )
    finish_stage(session.frame_timer, FrameStage.DETECTION)
    action = play_frame(session.key_sender, session.movement_state, game_view, time.perf_counter())
    finish_stage(session.frame_timer, FrameStage.KEYS)
    if session.game_progress.is_game_running:
        frame_record = FrameRecord(captured_seconds, action.value, speed_game_units_per_second, is_dino_visible, obstacles)
        record_game_frame(session.run_log, frame_record, strip_image)
    if has_dino_been_missing_too_long(session.dino_missing_since_seconds, now_seconds):
        forget_calibration(session)
    if not claim_overlay_refresh(session):
        return
    readout = build_readout(
        choose_status(session, is_dino_visible),
        fps,
        calibration,
        speed_game_units_per_second,
        estimate_time_to_collision_seconds(obstacles, speed_game_units_per_second),
        action,
    )
    view = compose_debug_view(strip_image, layout.dino_box, layout.scan_area, readout, obstacles)
    show_overlay(session, view, capture_area)
    session.is_game_drawn_on_overlay = True


def run_one_frame(session: BotSession) -> bool:
    now_seconds = time.perf_counter()
    release_keys_if_unfocused(session.key_sender)
    restart_game_if_due(session, now_seconds)
    refresh_window_tracking(session, now_seconds)
    if is_window_settling(session.tracker):
        show_status(session, "Window moving; will recalibrate when it stops", session.fps_counter.smoothed_fps)
        return False
    if session.calibrated_view is None and session.is_game_drawn_on_overlay:
        clear_game_from_overlay(session, now_seconds)
        return False
    finish_stage(session.frame_timer, FrameStage.WINDOW_CHECK)
    calibrated_view = ensure_calibrated(session, now_seconds)
    finish_stage(session.frame_timer, FrameStage.CALIBRATION)
    if calibrated_view is None:
        show_status(session, "Looking for the dino. Keep chrome://dino visible.", session.fps_counter.smoothed_fps)
        return False
    fps = record_frame(session.fps_counter, now_seconds)
    play_calibrated_frame(session, calibrated_view, fps, now_seconds)
    return True


def start_quit_hotkey_listener(quit_requested: threading.Event) -> keyboard.GlobalHotKeys:
    hotkey_listener = keyboard.GlobalHotKeys({config.QUIT_HOTKEY: quit_requested.set})
    hotkey_listener.start()
    return hotkey_listener


QUIT_SIGNALS = (signal.SIGINT, signal.SIGTERM)


def install_quit_signal_handlers(quit_requested: threading.Event) -> None:
    for quit_signal in QUIT_SIGNALS:
        signal.signal(quit_signal, lambda signal_number, stack_frame: quit_requested.set())


def is_overlay_quit_key(pressed_key_code: int) -> bool:
    return pressed_key_code != -1 and chr(pressed_key_code & 0xFF).lower() == config.OVERLAY_QUIT_KEY


def is_overlay_closed() -> bool:
    return cv2.getWindowProperty(config.OVERLAY_WINDOW_TITLE, cv2.WND_PROP_VISIBLE) < 1


def create_session(window: WindowInfo, template: np.ndarray) -> BotSession:
    screen_grabber = create_screen_grabber()
    native_window = open_native_window(window.handle)
    return BotSession(
        native_window=native_window,
        tracker=start_tracking(window, time.perf_counter()),
        screen_grabber=screen_grabber,
        screen_box=read_screen_box(screen_grabber),
        template=template,
        key_sender=KeySender(is_game_focused=lambda: is_window_focused(native_window)),
    )


def time_next_frame(session: BotSession) -> None:
    finish_stage(session.frame_timer, FrameStage.DEBUG_WINDOW)
    finished_timing = start_next_frame(session.frame_timer)
    if finished_timing is not None and session.game_progress.is_game_running:
        record_if_slow(session.run_log, finished_timing)


def run_until_quit(session: BotSession, quit_requested: threading.Event) -> None:
    try:
        while not quit_requested.is_set() and not has_played_all_games(session):
            time_next_frame(session)
            has_captured_strip = run_one_frame(session)
            if not session.has_overlay_pending_events:
                if not has_captured_strip:
                    time.sleep(config.IDLE_LOOP_SLEEP_SECONDS)
                continue
            session.has_overlay_pending_events = False
            if is_overlay_quit_key(cv2.waitKey(1)) or is_overlay_closed():
                break
    finally:
        release_all_keys(session.key_sender)


def run_bot(window: WindowInfo, template: np.ndarray, requested_game_count: int | None = None) -> None:
    session = create_session(window, template)
    session.requested_game_count = requested_game_count
    quit_requested = threading.Event()
    install_quit_signal_handlers(quit_requested)
    hotkey_listener = start_quit_hotkey_listener(quit_requested)
    cv2.namedWindow(config.OVERLAY_WINDOW_TITLE, cv2.WINDOW_AUTOSIZE | cv2.WINDOW_GUI_NORMAL)
    try:
        run_until_quit(session, quit_requested)
    finally:
        if session.game_progress.is_game_running:
            log_finished_game(session, GameEnding.STOPPED)
        if requested_game_count is not None:
            print(format_games_summary(session.run_log))
        hotkey_listener.stop()
        cv2.destroyAllWindows()


def parse_game_count(text: str) -> int:
    game_count = int(text)
    if game_count < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return game_count


def parse_arguments(arguments: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Play the Chrome dinosaur game using screen capture only.")
    parser.add_argument("--games", type=parse_game_count, help="play this many games, restarting after each game over, then exit")
    return parser.parse_args(arguments)


def main(command_line: list[str] | None = None) -> int:
    arguments = parse_arguments(command_line)
    if not is_session_supported_or_report():
        return config.EXIT_CODE_UNSUPPORTED_SESSION
    try:
        template = load_template()
    except FileNotFoundError as error:
        print(error, file=sys.stderr)
        return config.EXIT_CODE_MISSING_TEMPLATE
    chosen_window = choose_window(list_open_windows())
    if chosen_window is None:
        return config.EXIT_CODE_SUCCESS
    try:
        run_bot(chosen_window, template, arguments.games)
    except WindowClosedError as error:
        print(error)
    except KeyboardInterrupt:
        pass
    return config.EXIT_CODE_SUCCESS


if __name__ == "__main__":
    sys.exit(main())
