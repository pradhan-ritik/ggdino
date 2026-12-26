import numpy as np
import pytest

import config
from calibration import CalibrationResult, PixelBox, load_template
from main import CalibratedView
from measure_jumps import HeightSample, analyze_jump, compute_jump_column, measure_dino_height

SAMPLE_INTERVAL_SECONDS = 0.005
LATENCY_SECONDS = 0.03
AIRTIME_SECONDS = 0.5
PEAK_HEIGHT_GAME_UNITS = 90.0


def compute_parabola_height(seconds_after_press: float) -> float:
    progress = (seconds_after_press - LATENCY_SECONDS) / AIRTIME_SECONDS
    return max(0.0, 4.0 * PEAK_HEIGHT_GAME_UNITS * progress * (1.0 - progress))


def make_jump_samples(duration_seconds: float) -> list[HeightSample]:
    sample_count = round(duration_seconds / SAMPLE_INTERVAL_SECONDS)
    times_seconds = [index * SAMPLE_INTERVAL_SECONDS for index in range(sample_count)]
    return [HeightSample(seconds, compute_parabola_height(seconds)) for seconds in times_seconds]


def test_analyze_jump_measures_latency_airtime_and_peak() -> None:
    measurement = analyze_jump(make_jump_samples(duration_seconds=0.8))
    assert measurement is not None
    assert measurement.latency_seconds == pytest.approx(LATENCY_SECONDS, abs=2 * SAMPLE_INTERVAL_SECONDS)
    assert measurement.airtime_seconds == pytest.approx(AIRTIME_SECONDS, abs=3 * SAMPLE_INTERVAL_SECONDS)
    assert measurement.peak_height_game_units == pytest.approx(PEAK_HEIGHT_GAME_UNITS, abs=1.0)


def test_large_cactus_is_cleared_for_less_time_than_small_cactus() -> None:
    measurement = analyze_jump(make_jump_samples(duration_seconds=0.8))
    assert measurement is not None
    small_start, small_end = measurement.seconds_above_small_cactus
    large_start, large_end = measurement.seconds_above_large_cactus
    assert small_start < large_start < large_end < small_end


def test_jump_that_never_lands_is_not_measured() -> None:
    assert analyze_jump(make_jump_samples(duration_seconds=0.3)) is None


def test_dino_that_never_leaves_the_ground_is_not_measured() -> None:
    assert analyze_jump([HeightSample(index * SAMPLE_INTERVAL_SECONDS, 0.0) for index in range(100)]) is None


@pytest.mark.parametrize("height_game_units", [0, 20, 90])
def test_dino_height_is_measured_from_its_standing_position(height_game_units: int) -> None:
    template = load_template()
    dino_box = PixelBox(left=20, top=200, width=template.shape[1], height=template.shape[0])
    calibration = CalibrationResult(
        dino_box=dino_box, pixels_per_game_unit=1.0, ground_baseline_y_pixels=dino_box.bottom, scan_area=dino_box, match_confidence=1.0
    )
    view = CalibratedView(calibration, origin_left_pixels=100, origin_top_pixels=50, scaled_template=template)
    jump_column = compute_jump_column(view)
    column_image = np.full((jump_column.height, jump_column.width), int(template[0, 0]), dtype=np.uint8)
    dino_left = view.origin_left_pixels + dino_box.left - jump_column.left
    dino_top = view.origin_top_pixels + dino_box.top - jump_column.top - height_game_units
    column_image[dino_top : dino_top + dino_box.height, dino_left : dino_left + dino_box.width] = template
    assert dino_top + dino_box.height <= config.JUMP_COLUMN_HEIGHT_GAME_UNITS
    assert measure_dino_height(column_image, view, jump_column) == pytest.approx(height_game_units)
