import statistics
import sys
import time
from dataclasses import dataclass, field

import numpy as np
from pynput import keyboard

import config
from calibration import PixelBox, convert_to_gray, find_best_match, load_template
from control import press_key, release_all_keys, release_key
from main import BotSession, CalibratedView, attempt_calibration, capture_box, create_session, is_session_supported_or_report
from window import choose_window, list_open_windows


class GameNotFocusedError(Exception):
    pass


@dataclass(frozen=True)
class JumpStyle:
    name: str
    hold_seconds: float
    drop_after_seconds: float | None = None


@dataclass(frozen=True)
class HeightSample:
    seconds_after_press: float
    height_game_units: float


@dataclass(frozen=True)
class JumpMeasurement:
    latency_seconds: float
    airtime_seconds: float
    peak_height_game_units: float
    seconds_above_small_cactus: tuple[float, float]
    seconds_above_large_cactus: tuple[float, float]


@dataclass
class StyleResults:
    style: JumpStyle
    measurements: list[JumpMeasurement] = field(default_factory=list)


JUMP_STYLES = (
    JumpStyle("short tap", config.MEASURED_SHORT_TAP_SECONDS),
    JumpStyle("full hold", config.MEASURED_FULL_HOLD_SECONDS),
    *(
        JumpStyle(f"full hold, down at {drop_seconds:.2f} s", min(drop_seconds, config.MEASURED_FULL_HOLD_SECONDS), drop_seconds)
        for drop_seconds in config.MEASURED_DROP_TIMES_SECONDS
    ),
)


def find_takeoff_seconds(samples: list[HeightSample]) -> float | None:
    for sample in samples:
        if sample.height_game_units > config.JUMP_MOTION_THRESHOLD_GAME_UNITS:
            return sample.seconds_after_press
    return None


def find_landing_seconds(samples: list[HeightSample], takeoff_seconds: float) -> float | None:
    for sample in samples:
        if sample.seconds_after_press > takeoff_seconds and sample.height_game_units <= config.JUMP_MOTION_THRESHOLD_GAME_UNITS:
            return sample.seconds_after_press
    return None


def find_seconds_above_height(samples: list[HeightSample], height_game_units: float) -> tuple[float, float]:
    seconds_above = [sample.seconds_after_press for sample in samples if sample.height_game_units >= height_game_units]
    if not seconds_above:
        return (0.0, 0.0)
    return (seconds_above[0], seconds_above[-1])


def analyze_jump(samples: list[HeightSample]) -> JumpMeasurement | None:
    takeoff_seconds = find_takeoff_seconds(samples)
    if takeoff_seconds is None:
        return None
    landing_seconds = find_landing_seconds(samples, takeoff_seconds)
    if landing_seconds is None:
        return None
    return JumpMeasurement(
        latency_seconds=takeoff_seconds,
        airtime_seconds=landing_seconds - takeoff_seconds,
        peak_height_game_units=max(sample.height_game_units for sample in samples),
        seconds_above_small_cactus=find_seconds_above_height(samples, config.SMALL_CACTUS_TOP_ABOVE_DINO_BOTTOM_GAME_UNITS),
        seconds_above_large_cactus=find_seconds_above_height(samples, config.LARGE_CACTUS_TOP_ABOVE_DINO_BOTTOM_GAME_UNITS),
    )


def compute_jump_column(view: CalibratedView) -> PixelBox:
    dino_box = view.calibration.dino_box
    margin_pixels = round(config.DINO_PRESENCE_SEARCH_MARGIN_GAME_UNITS * view.calibration.pixels_per_game_unit)
    column_height_pixels = round(config.JUMP_COLUMN_HEIGHT_GAME_UNITS * view.calibration.pixels_per_game_unit)
    top = max(0, dino_box.bottom - column_height_pixels)
    return PixelBox(
        left=view.origin_left_pixels + dino_box.left - margin_pixels,
        top=view.origin_top_pixels + top,
        width=dino_box.width + 2 * margin_pixels,
        height=dino_box.bottom + margin_pixels - top,
    )


def measure_dino_height(column_image: np.ndarray, view: CalibratedView, jump_column: PixelBox) -> float | None:
    match = find_best_match(convert_to_gray(column_image), view.scaled_template)
    if match is None or match.confidence < config.MINIMUM_DINO_PRESENCE_CONFIDENCE:
        return None
    standing_top_pixels = view.origin_top_pixels + view.calibration.dino_box.top - jump_column.top
    return (standing_top_pixels - match.box.top) / view.calibration.pixels_per_game_unit


def press_or_stop(session: BotSession, key: keyboard.Key) -> None:
    if not press_key(session.key_sender, key):
        raise GameNotFocusedError("The game window is not focused, so no more keys were sent.")


def update_jump_keys(session: BotSession, style: JumpStyle, seconds_after_press: float) -> None:
    if seconds_after_press >= style.hold_seconds:
        release_key(session.key_sender, keyboard.Key.up)
    if style.drop_after_seconds is not None and seconds_after_press >= style.drop_after_seconds:
        press_or_stop(session, keyboard.Key.down)


def record_jump(session: BotSession, view: CalibratedView, style: JumpStyle) -> list[HeightSample]:
    jump_column = compute_jump_column(view)
    samples: list[HeightSample] = []
    pressed_seconds = time.perf_counter()
    press_or_stop(session, keyboard.Key.up)
    try:
        while time.perf_counter() - pressed_seconds < config.JUMP_RECORDING_SECONDS:
            column_image = capture_box(session.screen_grabber, jump_column)
            seconds_after_press = time.perf_counter() - pressed_seconds
            height_game_units = measure_dino_height(column_image, view, jump_column)
            if height_game_units is not None:
                samples.append(HeightSample(seconds_after_press, height_game_units))
            if analyze_jump(samples) is not None:
                return samples
            update_jump_keys(session, style, seconds_after_press)
    finally:
        release_all_keys(session.key_sender)
    return samples


def tap_to_start_run(session: BotSession) -> None:
    press_or_stop(session, keyboard.Key.up)
    time.sleep(config.MEASURED_SHORT_TAP_SECONDS)
    release_all_keys(session.key_sender)


def wait_for_running_view(session: BotSession) -> CalibratedView | None:
    deadline_seconds = time.perf_counter() + config.RUN_START_TIMEOUT_SECONDS
    previous_view = None
    while time.perf_counter() < deadline_seconds:
        view = attempt_calibration(session)
        if view is not None and previous_view is not None and view.calibration.dino_box == previous_view.calibration.dino_box:
            return view
        previous_view = view
        time.sleep(config.RUN_START_POLL_SECONDS)
    return None


def start_run(session: BotSession) -> CalibratedView | None:
    time.sleep(config.GAME_OVER_RESTART_DELAY_SECONDS)
    tap_to_start_run(session)
    time.sleep(config.RUN_INTRO_SECONDS)
    return wait_for_running_view(session)


def find_style_needing_most_jumps(results: list[StyleResults]) -> StyleResults:
    return min(results, key=lambda style_results: len(style_results.measurements))


def has_enough_jumps(results: list[StyleResults], jumps_per_style: int) -> bool:
    return all(len(style_results.measurements) >= jumps_per_style for style_results in results)


def measure_jumps(session: BotSession, jumps_per_style: int, deadline_seconds: float) -> list[StyleResults]:
    results = [StyleResults(style) for style in JUMP_STYLES]
    view = None
    while not has_enough_jumps(results, jumps_per_style) and time.perf_counter() < deadline_seconds:
        if view is None:
            view = start_run(session)
            continue
        style_results = find_style_needing_most_jumps(results)
        measurement = analyze_jump(record_jump(session, view, style_results.style))
        if measurement is None:
            view = None
            continue
        style_results.measurements.append(measurement)
        time.sleep(config.PAUSE_BETWEEN_MEASURED_JUMPS_SECONDS)
    return results


def format_spread(values: list[float], number_format: str) -> str:
    return f"{statistics.median(values):{number_format}} ({min(values):{number_format}} to {max(values):{number_format}})"


def format_time_range(ranges: list[tuple[float, float]]) -> str:
    first_seconds = statistics.median(first for first, _ in ranges)
    last_seconds = statistics.median(last for _, last in ranges)
    return f"{first_seconds:.3f} to {last_seconds:.3f}"


def format_results(results: list[StyleResults]) -> str:
    measured_results = [style_results for style_results in results if style_results.measurements]
    all_latencies = [measurement.latency_seconds for style_results in measured_results for measurement in style_results.measurements]
    if not all_latencies:
        return "No jumps were measured."
    lines = [f"Latency over {len(all_latencies)} jumps: median {format_spread(all_latencies, '.3f')} s"]
    for style_results in measured_results:
        measurements = style_results.measurements
        lines.append(
            f"{style_results.style.name}: {len(measurements)} jumps, "
            f"airtime {format_spread([measurement.airtime_seconds for measurement in measurements], '.3f')} s, "
            f"peak {format_spread([measurement.peak_height_game_units for measurement in measurements], '.0f')} units, "
            f"above small cactus {format_time_range([measurement.seconds_above_small_cactus for measurement in measurements])} s, "
            f"above large cactus {format_time_range([measurement.seconds_above_large_cactus for measurement in measurements])} s"
        )
    return "\n".join(lines)


def main() -> int:
    if not is_session_supported_or_report():
        return config.EXIT_CODE_UNSUPPORTED_SESSION
    chosen_window = choose_window(list_open_windows())
    if chosen_window is None:
        return config.EXIT_CODE_SUCCESS
    session = create_session(chosen_window, load_template())
    session.native_window.activate()
    time.sleep(config.WINDOW_ACTIVATION_DELAY_SECONDS)
    deadline_seconds = time.perf_counter() + config.JUMP_MEASUREMENT_TIMEOUT_SECONDS
    try:
        print(format_results(measure_jumps(session, config.MEASURED_JUMPS_PER_STYLE, deadline_seconds)))
    except GameNotFocusedError as error:
        print(error, file=sys.stderr)
    finally:
        release_all_keys(session.key_sender)
    return config.EXIT_CODE_SUCCESS


if __name__ == "__main__":
    sys.exit(main())
