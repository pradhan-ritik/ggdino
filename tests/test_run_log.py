import csv
from pathlib import Path

import numpy as np

import config
from obstacle_builders import make_obstacle
from run_log import (
    FrameRecord,
    FrameStage,
    FrameTimer,
    FrameTiming,
    GameEnding,
    GameResult,
    RunLog,
    finish_game,
    finish_stage,
    format_games_summary,
    record_game_frame,
    record_if_slow,
    start_next_frame,
)

FRAME_SECONDS = 1 / 60
STRIP_IMAGE = np.zeros((20, 40, 3), dtype=np.uint8)


def make_result(ending: GameEnding = GameEnding.DIED, score: int | None = 1234) -> GameResult:
    return GameResult(ending, score, window_width_pixels=1200, window_height_pixels=700, pixels_per_game_unit=1.94)


def record_frames(run_log: RunLog, frame_count: int) -> None:
    for index in range(frame_count):
        frame = FrameRecord(index * FRAME_SECONDS, "waiting", 400.0, True, [make_obstacle(100)])
        record_game_frame(run_log, frame, STRIP_IMAGE)


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as csv_file:
        return list(csv.DictReader(csv_file))


def test_nothing_is_written_during_a_game(tmp_path: Path) -> None:
    run_log = RunLog(tmp_path / "session")
    record_frames(run_log, 200)
    assert list(tmp_path.iterdir()) == []


def test_death_saves_a_row_the_last_strips_and_decisions(tmp_path: Path) -> None:
    run_log = RunLog(tmp_path)
    record_frames(run_log, 121)
    finish_game(run_log, make_result())
    [row] = read_rows(tmp_path / config.SUMMARY_FILE_NAME)
    assert (row["ending"], row["score"], row["survival_seconds"]) == ("died", "1234", "2.0")
    game_directory = tmp_path / "game_001"
    assert len(list(game_directory.glob("*.png"))) <= config.LOGGED_STRIP_COUNT
    decisions = read_rows(game_directory / config.DECISIONS_FILE_NAME)
    assert len(decisions) == 121
    assert decisions[-1]["seconds_before_last_frame"] == "0.000"
    assert "cactus at 100.0" in decisions[-1]["obstacles"]


def test_strips_are_limited_in_number_and_rate(tmp_path: Path) -> None:
    run_log = RunLog(tmp_path)
    for index in range(1000):
        record_game_frame(run_log, FrameRecord(index * 0.005, "waiting", None, True, []), STRIP_IMAGE)
    assert len(run_log.strips) == config.LOGGED_STRIP_COUNT
    first_strip, second_strip = run_log.strips[0], run_log.strips[1]
    assert second_strip.captured_seconds - first_strip.captured_seconds >= config.LOGGED_STRIP_INTERVAL_SECONDS


def test_stopped_game_is_not_logged_as_a_death(tmp_path: Path) -> None:
    run_log = RunLog(tmp_path)
    record_frames(run_log, 10)
    finish_game(run_log, make_result(GameEnding.STOPPED))
    [row] = read_rows(tmp_path / config.SUMMARY_FILE_NAME)
    assert row["ending"] == "stopped"
    assert not (tmp_path / "game_001").exists()


def test_each_game_gets_its_own_row_and_starts_fresh(tmp_path: Path) -> None:
    run_log = RunLog(tmp_path)
    for frame_count, score in ((61, 100), (31, None)):
        record_frames(run_log, frame_count)
        finish_game(run_log, make_result(score=score))
    rows = read_rows(tmp_path / config.SUMMARY_FILE_NAME)
    assert [(row["game"], row["score"], row["survival_seconds"]) for row in rows] == [("1", "100", "1.0"), ("2", "unknown", "0.5")]


def test_game_without_frames_is_not_logged(tmp_path: Path) -> None:
    finish_game(RunLog(tmp_path), make_result())
    assert list(tmp_path.iterdir()) == []


def make_timing(total_seconds: float) -> FrameTiming:
    seconds_by_stage = {FrameStage.WINDOW_CHECK: 0.001, FrameStage.CAPTURE: total_seconds - 0.002, FrameStage.DETECTION: 0.001}
    return FrameTiming(1.0, total_seconds, 0.003, 0, seconds_by_stage)


def test_only_slow_frames_are_saved_with_their_slowest_stage(tmp_path: Path) -> None:
    run_log = RunLog(tmp_path)
    record_frames(run_log, 10)
    record_if_slow(run_log, make_timing(0.5 * config.SLOW_FRAME_SECONDS))
    record_if_slow(run_log, make_timing(0.1))
    finish_game(run_log, make_result(GameEnding.STOPPED))
    [row] = read_rows(tmp_path / config.SLOW_FRAMES_FILE_NAME)
    assert (row["frame_milliseconds"], row["slowest_stage"], row["survival_seconds"]) == ("100.0", "capture", "1.00")
    assert read_rows(tmp_path / config.SUMMARY_FILE_NAME)[0]["slow_frame_count"] == "1"


def test_frame_stages_add_up_to_the_whole_frame() -> None:
    frame_timer = FrameTimer()
    assert start_next_frame(frame_timer) is None
    for stage in FrameStage:
        finish_stage(frame_timer, stage)
    timing = start_next_frame(frame_timer)
    assert timing is not None
    assert set(timing.seconds_by_stage) == set(FrameStage)
    assert sum(timing.seconds_by_stage.values()) <= timing.total_seconds


def test_summary_averages_only_known_scores(tmp_path: Path) -> None:
    run_log = RunLog(tmp_path)
    for score in (100, None, 301):
        record_frames(run_log, 61)
        finish_game(run_log, make_result(score=score))
    summary = format_games_summary(run_log)
    assert "Game 2: score unknown, died after 1 s" in summary
    assert "Average score over 2 games with a known score: 200" in summary
