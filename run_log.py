import csv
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


@dataclass
class RunLog:
    directory: Path
    finished_game_count: int = 0
    first_frame_seconds: float | None = None
    frame_count: int = 0
    frames: deque[FrameRecord] = field(default_factory=lambda: deque(maxlen=config.LOGGED_DECISION_COUNT))
    strips: deque[SavedStrip] = field(default_factory=lambda: deque(maxlen=config.LOGGED_STRIP_COUNT))


SUMMARY_COLUMNS = (
    "game",
    "finished_at",
    "ending",
    "score",
    "survival_seconds",
    "average_fps",
    "window_width_pixels",
    "window_height_pixels",
    "pixels_per_game_unit",
)
DECISION_COLUMNS = ("seconds_before_last_frame", "action", "speed_game_units_per_second", "is_dino_in_place", "obstacles", "image")


def create_run_log(parent_directory: Path = Path(config.RUN_LOG_DIRECTORY)) -> RunLog:
    return RunLog(directory=parent_directory / datetime.now().strftime("%Y-%m-%d_%H-%M-%S"))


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


def finish_game(run_log: RunLog, result: GameResult) -> None:
    if not run_log.frames:
        return
    run_log.finished_game_count += 1
    run_log.directory.mkdir(parents=True, exist_ok=True)
    append_csv_row(run_log.directory / config.SUMMARY_FILE_NAME, SUMMARY_COLUMNS, build_summary_row(run_log, result))
    if result.ending == GameEnding.DIED:
        save_death_details(run_log, run_log.directory / f"game_{run_log.finished_game_count:03d}")
    forget_current_game(run_log)
