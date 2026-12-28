import csv
import os
import resource
import statistics
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from pathlib import Path

import cv2
import numpy as np

import config
from vision import Obstacle


class GameEnding(Enum):
    DIED = "died"
    STOPPED = "stopped"


@dataclass(frozen=True)
class FrameRecord:
    captured_seconds: float
    action_text: str
    speed_game_units_per_second: float | None
    is_dino_in_place: bool
    obstacles: list[Obstacle]


class FrameStage(Enum):
    WINDOW_CHECK = "window check"
    CALIBRATION = "calibration"
    CAPTURE = "capture"
    DETECTION = "detection"
    KEYS = "keys"
    DEBUG_WINDOW = "debug window"


@dataclass(frozen=True)
class FrameTiming:
    started_seconds: float
    total_seconds: float
    processor_seconds: float
    disk_page_fault_count: int
    seconds_by_stage: dict[FrameStage, float]


@dataclass
class FrameTimer:
    started_seconds: float | None = None
    last_stage_end_seconds: float = 0.0
    started_processor_seconds: float = 0.0
    started_disk_page_fault_count: int = 0
    seconds_by_stage: dict[FrameStage, float] = field(default_factory=dict)


@dataclass(frozen=True)
class SlowFrame:
    timing: FrameTiming
    system_load: float


@dataclass(frozen=True)
class SavedStrip:
    captured_seconds: float
    strip_image: np.ndarray


@dataclass(frozen=True)
class GameResult:
    ending: GameEnding
    score: int | None
    window_width_pixels: int
    window_height_pixels: int
    pixels_per_game_unit: float | None


@dataclass(frozen=True)
class FinishedGame:
    result: GameResult
    survival_seconds: float


@dataclass
class RunLog:
    directory: Path
    finished_games: list[FinishedGame] = field(default_factory=list)
    first_frame_seconds: float | None = None
    frame_count: int = 0
    frames: deque[FrameRecord] = field(default_factory=lambda: deque(maxlen=config.LOGGED_DECISION_COUNT))
    slow_frames: deque[SlowFrame] = field(default_factory=lambda: deque(maxlen=config.LOGGED_SLOW_FRAME_COUNT))
    strips: deque[SavedStrip] = field(default_factory=lambda: deque(maxlen=config.LOGGED_STRIP_COUNT))

    @property
    def finished_game_count(self) -> int:
        return len(self.finished_games)


MILLISECONDS_PER_SECOND = 1000
SUMMARY_COLUMNS = (
    "game",
    "finished_at",
    "ending",
    "score",
    "survival_seconds",
    "average_fps",
    "slow_frame_count",
    "window_width_pixels",
    "window_height_pixels",
    "pixels_per_game_unit",
)
SLOW_FRAME_COLUMNS = (
    "game",
    "survival_seconds",
    "frame_milliseconds",
    "slowest_stage",
    "processor_milliseconds",
    "disk_page_faults",
    "system_load",
    *(f"{stage.value} milliseconds".replace(" ", "_") for stage in FrameStage),
)
DECISION_COLUMNS = ("seconds_before_last_frame", "action", "speed_game_units_per_second", "is_dino_in_place", "obstacles", "image")


def create_run_log(parent_directory: Path = Path(config.RUN_LOG_DIRECTORY)) -> RunLog:
    return RunLog(directory=parent_directory / datetime.now().strftime("%Y-%m-%d_%H-%M-%S"))


def count_disk_page_faults() -> int:
    return resource.getrusage(resource.RUSAGE_SELF).ru_majflt


def finish_stage(frame_timer: FrameTimer, stage: FrameStage) -> None:
    now_seconds = time.perf_counter()
    frame_timer.seconds_by_stage[stage] = now_seconds - frame_timer.last_stage_end_seconds
    frame_timer.last_stage_end_seconds = now_seconds


def summarize_frame(frame_timer: FrameTimer, now_seconds: float) -> FrameTiming | None:
    if frame_timer.started_seconds is None:
        return None
    return FrameTiming(
        started_seconds=frame_timer.started_seconds,
        total_seconds=now_seconds - frame_timer.started_seconds,
        processor_seconds=time.process_time() - frame_timer.started_processor_seconds,
        disk_page_fault_count=count_disk_page_faults() - frame_timer.started_disk_page_fault_count,
        seconds_by_stage=frame_timer.seconds_by_stage,
    )


def start_next_frame(frame_timer: FrameTimer) -> FrameTiming | None:
    now_seconds = time.perf_counter()
    finished_timing = summarize_frame(frame_timer, now_seconds)
    frame_timer.started_seconds = now_seconds
    frame_timer.last_stage_end_seconds = now_seconds
    frame_timer.started_processor_seconds = time.process_time()
    frame_timer.started_disk_page_fault_count = count_disk_page_faults()
    frame_timer.seconds_by_stage = {}
    return finished_timing


def record_if_slow(run_log: RunLog, timing: FrameTiming) -> None:
    if timing.total_seconds > config.SLOW_FRAME_SECONDS:
        run_log.slow_frames.append(SlowFrame(timing, os.getloadavg()[0]))


def is_strip_due(run_log: RunLog, captured_seconds: float) -> bool:
    if not run_log.strips:
        return True
    return captured_seconds - run_log.strips[-1].captured_seconds >= config.LOGGED_STRIP_INTERVAL_SECONDS


def record_game_frame(run_log: RunLog, frame: FrameRecord, strip_image: np.ndarray) -> None:
    if run_log.first_frame_seconds is None:
        run_log.first_frame_seconds = frame.captured_seconds
    run_log.frame_count += 1
    run_log.frames.append(frame)
    if is_strip_due(run_log, frame.captured_seconds):
        run_log.strips.append(SavedStrip(frame.captured_seconds, strip_image))


def measure_survival_seconds(run_log: RunLog) -> float:
    if run_log.first_frame_seconds is None or not run_log.frames:
        return 0.0
    return run_log.frames[-1].captured_seconds - run_log.first_frame_seconds


def measure_average_fps(run_log: RunLog) -> float:
    survival_seconds = measure_survival_seconds(run_log)
    return 0.0 if survival_seconds == 0.0 else run_log.frame_count / survival_seconds


def format_optional(value: float | int | None, number_format: str = "") -> str:
    return "unknown" if value is None else format(value, number_format)


def build_summary_row(run_log: RunLog, result: GameResult) -> list[object]:
    return [
        run_log.finished_game_count,
        datetime.now().isoformat(timespec="seconds"),
        result.ending.value,
        format_optional(result.score),
        f"{measure_survival_seconds(run_log):.1f}",
        f"{measure_average_fps(run_log):.0f}",
        len(run_log.slow_frames),
        result.window_width_pixels,
        result.window_height_pixels,
        format_optional(result.pixels_per_game_unit, ".3f"),
    ]


def append_csv_row(path: Path, columns: tuple[str, ...], row: list[object]) -> None:
    is_new_file = not path.exists()
    with path.open("a", newline="") as csv_file:
        writer = csv.writer(csv_file)
        if is_new_file:
            writer.writerow(columns)
        writer.writerow(row)


def describe_obstacle(obstacle: Obstacle) -> str:
    return (
        f"{obstacle.kind.value} at {obstacle.distance_game_units:.1f}, "
        f"{obstacle.width_game_units:.1f} x {obstacle.height_game_units:.1f}, "
        f"{obstacle.bottom_above_ground_game_units:.1f} above ground"
    )


def build_decision_row(frame: FrameRecord, last_frame_seconds: float, image_name: str) -> list[object]:
    return [
        f"{last_frame_seconds - frame.captured_seconds:.3f}",
        frame.action_text,
        format_optional(frame.speed_game_units_per_second, ".0f"),
        frame.is_dino_in_place,
        "; ".join(describe_obstacle(obstacle) for obstacle in frame.obstacles),
        image_name,
    ]


def format_milliseconds(seconds: float) -> str:
    return f"{seconds * MILLISECONDS_PER_SECOND:.1f}"


def build_slow_frame_row(run_log: RunLog, slow_frame: SlowFrame) -> list[object]:
    timing = slow_frame.timing
    first_frame_seconds = timing.started_seconds if run_log.first_frame_seconds is None else run_log.first_frame_seconds
    slowest_stage = max(timing.seconds_by_stage, key=lambda stage: timing.seconds_by_stage[stage])
    return [
        run_log.finished_game_count,
        f"{timing.started_seconds - first_frame_seconds:.2f}",
        format_milliseconds(timing.total_seconds),
        slowest_stage.value,
        format_milliseconds(timing.processor_seconds),
        timing.disk_page_fault_count,
        f"{slow_frame.system_load:.2f}",
        *(format_milliseconds(timing.seconds_by_stage.get(stage, 0.0)) for stage in FrameStage),
    ]


def save_slow_frames(run_log: RunLog) -> None:
    for slow_frame in run_log.slow_frames:
        append_csv_row(run_log.directory / config.SLOW_FRAMES_FILE_NAME, SLOW_FRAME_COLUMNS, build_slow_frame_row(run_log, slow_frame))


def save_death_details(run_log: RunLog, game_directory: Path) -> None:
    game_directory.mkdir(parents=True, exist_ok=True)
    image_names = {strip.captured_seconds: f"frame_{index:02d}.png" for index, strip in enumerate(run_log.strips)}
    for strip in run_log.strips:
        cv2.imwrite(str(game_directory / image_names[strip.captured_seconds]), strip.strip_image)
    last_frame_seconds = run_log.frames[-1].captured_seconds
    with (game_directory / config.DECISIONS_FILE_NAME).open("w", newline="") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(DECISION_COLUMNS)
        writer.writerows(build_decision_row(frame, last_frame_seconds, image_names.get(frame.captured_seconds, "")) for frame in run_log.frames)


def forget_current_game(run_log: RunLog) -> None:
    run_log.first_frame_seconds = None
    run_log.frame_count = 0
    run_log.frames.clear()
    run_log.strips.clear()
    run_log.slow_frames.clear()


def finish_game(run_log: RunLog, result: GameResult) -> None:
    if not run_log.frames:
        return
    run_log.finished_games.append(FinishedGame(result, measure_survival_seconds(run_log)))
    run_log.directory.mkdir(parents=True, exist_ok=True)
    append_csv_row(run_log.directory / config.SUMMARY_FILE_NAME, SUMMARY_COLUMNS, build_summary_row(run_log, result))
    save_slow_frames(run_log)
    if result.ending == GameEnding.DIED:
        save_death_details(run_log, run_log.directory / f"game_{run_log.finished_game_count:03d}")
    forget_current_game(run_log)


def describe_finished_game(game_number: int, game: FinishedGame) -> str:
    return f"Game {game_number}: score {format_optional(game.result.score)}, {game.result.ending.value} after {game.survival_seconds:.0f} s"


def format_games_summary(run_log: RunLog) -> str:
    if not run_log.finished_games:
        return "No games were finished."
    lines = [describe_finished_game(number, game) for number, game in enumerate(run_log.finished_games, start=1)]
    known_scores = [game.result.score for game in run_log.finished_games if game.result.score is not None]
    if known_scores:
        lines.append(f"Average score over {len(known_scores)} games with a known score: {statistics.mean(known_scores):.0f}")
    lines.append(f"Logs: {run_log.directory}")
    return "\n".join(lines)
