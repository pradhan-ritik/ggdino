import time
from pathlib import Path

import cv2
import numpy as np
import pytest

import config
from calibration import CalibrationResult, PixelBox, calibrate, load_template

FIXTURES_DIRECTORY = Path(__file__).parent / "fixtures"
DARK_THEME_BACKGROUND_LEVEL = 33
DARK_THEME_SPRITE_LEVEL = 172
GROUND_LINE_OFFSET_GAME_UNITS = 7
BASELINE_MARGIN_PIXELS = 100
POSITION_TOLERANCE_PIXELS = 2
SCALE_TOLERANCE_FRACTION = 0.02
LARGE_FRAME_TIME_LIMIT_SECONDS = 3.0


@pytest.fixture(scope="module")
def template() -> np.ndarray:
    return load_template()


def resize_sprite(template: np.ndarray, pixels_per_game_unit: float) -> np.ndarray:
    is_whole_scale = pixels_per_game_unit == int(pixels_per_game_unit)
    interpolation = cv2.INTER_NEAREST if is_whole_scale else cv2.INTER_LINEAR
    return cv2.resize(template, None, fx=pixels_per_game_unit, fy=pixels_per_game_unit, interpolation=interpolation)


def draw_cactus(frame: np.ndarray, left_pixels: int, baseline_y_pixels: int, pixels_per_game_unit: float) -> None:
    cactus_height_pixels = round(50 * pixels_per_game_unit)
    cactus_width_pixels = round(25 * pixels_per_game_unit)
    frame[baseline_y_pixels - cactus_height_pixels : baseline_y_pixels, left_pixels : left_pixels + cactus_width_pixels] = DARK_THEME_SPRITE_LEVEL


def build_synthetic_frame(
    template: np.ndarray,
    pixels_per_game_unit: float,
    dino_left_pixels: int,
    frame_width_pixels: int = 1200,
    frame_height_pixels: int = 500,
) -> tuple[np.ndarray, PixelBox]:
    frame = np.full((frame_height_pixels, frame_width_pixels), DARK_THEME_BACKGROUND_LEVEL, dtype=np.uint8)
    sprite = resize_sprite(template, pixels_per_game_unit)
    baseline_y_pixels = frame_height_pixels - BASELINE_MARGIN_PIXELS
    dino_box = PixelBox(left=dino_left_pixels, top=baseline_y_pixels - sprite.shape[0], width=sprite.shape[1], height=sprite.shape[0])
    frame[dino_box.top : dino_box.bottom, dino_box.left : dino_box.right] = sprite
    frame[baseline_y_pixels - round(GROUND_LINE_OFFSET_GAME_UNITS * pixels_per_game_unit), :] = DARK_THEME_SPRITE_LEVEL
    draw_cactus(frame, dino_box.right + round(250 * pixels_per_game_unit), baseline_y_pixels, pixels_per_game_unit)
    return cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR), dino_box


def convert_to_night_mode(frame: np.ndarray) -> np.ndarray:
    return 255 - frame


def assert_box_close(found_box: PixelBox, expected_box: PixelBox) -> None:
    assert abs(found_box.left - expected_box.left) <= POSITION_TOLERANCE_PIXELS
    assert abs(found_box.top - expected_box.top) <= POSITION_TOLERANCE_PIXELS
    assert abs(found_box.bottom - expected_box.bottom) <= POSITION_TOLERANCE_PIXELS


def calibrate_or_fail(frame: np.ndarray, template: np.ndarray) -> CalibrationResult:
    result = calibrate(frame, template)
    assert result is not None
    return result


@pytest.mark.parametrize("is_night_mode", [False, True])
@pytest.mark.parametrize("pixels_per_game_unit", [0.75, 1.0, 1.25, 1.5, 2.0, 3.0])
def test_finds_dino_and_scale(template: np.ndarray, pixels_per_game_unit: float, is_night_mode: bool) -> None:
    frame, expected_dino_box = build_synthetic_frame(template, pixels_per_game_unit, dino_left_pixels=150)
    if is_night_mode:
        frame = convert_to_night_mode(frame)
    result = calibrate_or_fail(frame, template)
    assert_box_close(result.dino_box, expected_dino_box)
    assert result.pixels_per_game_unit == pytest.approx(pixels_per_game_unit, rel=SCALE_TOLERANCE_FRACTION)


@pytest.mark.parametrize("dino_left_pixels", [0, 37, 400, 1100])
def test_finds_dino_at_different_positions(template: np.ndarray, dino_left_pixels: int) -> None:
    frame, expected_dino_box = build_synthetic_frame(template, 1.0, dino_left_pixels=dino_left_pixels)
    result = calibrate_or_fail(frame, template)
    assert_box_close(result.dino_box, expected_dino_box)


@pytest.mark.parametrize("is_night_mode", [False, True])
def test_real_dark_theme_frame_is_one_pixel_per_game_unit(template: np.ndarray, is_night_mode: bool) -> None:
    frame = cv2.imread(str(FIXTURES_DIRECTORY / "dark_theme_intro_one_pixel_per_unit.png"))
    if is_night_mode:
        frame = convert_to_night_mode(frame)
    result = calibrate_or_fail(frame, template)
    assert result.dino_box == PixelBox(left=278, top=133, width=44, height=47)
    assert result.pixels_per_game_unit == pytest.approx(1.0)
    assert result.ground_baseline_y_pixels == 180


def test_scan_area_starts_at_dino_and_ends_at_ground(template: np.ndarray) -> None:
    frame, _ = build_synthetic_frame(template, 1.5, dino_left_pixels=150)
    result = calibrate_or_fail(frame, template)
    assert result.scan_area.left == result.dino_box.left
    assert result.scan_area.bottom == result.ground_baseline_y_pixels
    expected_height_pixels = round(config.SCAN_AREA_HEIGHT_GAME_UNITS * result.pixels_per_game_unit)
    assert result.scan_area.height == expected_height_pixels


def test_scan_area_is_clipped_to_frame(template: np.ndarray) -> None:
    frame, _ = build_synthetic_frame(template, 2.0, dino_left_pixels=900)
    result = calibrate_or_fail(frame, template)
    assert result.scan_area.right == frame.shape[1]


def test_blank_frame_has_no_dino(template: np.ndarray) -> None:
    blank_frame = np.full((500, 1200, 3), DARK_THEME_BACKGROUND_LEVEL, dtype=np.uint8)
    assert calibrate(blank_frame, template) is None


def test_noise_frame_has_no_dino(template: np.ndarray) -> None:
    noise_frame = np.random.default_rng(seed=0).integers(0, 256, size=(500, 1200, 3), dtype=np.uint8)
    assert calibrate(noise_frame, template) is None


def test_frame_smaller_than_dino_has_no_dino(template: np.ndarray) -> None:
    tiny_frame = np.full((10, 10, 3), DARK_THEME_BACKGROUND_LEVEL, dtype=np.uint8)
    assert calibrate(tiny_frame, template) is None


def test_full_screen_frame_calibrates_quickly(template: np.ndarray) -> None:
    frame, expected_dino_box = build_synthetic_frame(template, 2.0, dino_left_pixels=900, frame_width_pixels=3440, frame_height_pixels=1440)
    start_seconds = time.perf_counter()
    result = calibrate_or_fail(frame, template)
    elapsed_seconds = time.perf_counter() - start_seconds
    assert_box_close(result.dino_box, expected_dino_box)
    assert elapsed_seconds < LARGE_FRAME_TIME_LIMIT_SECONDS


def test_missing_template_explains_how_to_capture(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="capture_template.py"):
        load_template(str(tmp_path / "missing.png"))


RUNNING_PIXELS_PER_GAME_UNIT_IN_1156_PIXEL_WINDOW = 1.936
SAME_WINDOW_SCALE_TOLERANCE_FRACTION = 0.01


@pytest.mark.parametrize("is_night_mode", [False, True])
def test_game_over_dino_is_not_used_for_calibration(template: np.ndarray, is_night_mode: bool) -> None:
    frame = cv2.imread(str(FIXTURES_DIRECTORY / "dark_theme_game_over_window_1156px_wide.png"))
    if is_night_mode:
        frame = convert_to_night_mode(frame)
    assert calibrate(frame, template) is None


@pytest.mark.parametrize("is_night_mode", [False, True])
def test_running_dino_in_same_window_still_calibrates(template: np.ndarray, is_night_mode: bool) -> None:
    frame = cv2.imread(str(FIXTURES_DIRECTORY / "dark_theme_running_with_score_window_1156px_wide.png"))
    if is_night_mode:
        frame = convert_to_night_mode(frame)
    result = calibrate_or_fail(frame, template)
    assert result.pixels_per_game_unit == pytest.approx(
        RUNNING_PIXELS_PER_GAME_UNIT_IN_1156_PIXEL_WINDOW, rel=SAME_WINDOW_SCALE_TOLERANCE_FRACTION
    )


@pytest.mark.parametrize(
    "file_name",
    [
        "dark_theme_game_over_2_02_px_per_unit.png",
        "dark_theme_game_over_1_19_px_per_unit.png",
        "dark_theme_cactus_small_pair_dino_jumping_2_02_px_per_unit.png",
        "dark_theme_cactus_large_pair_2_02_px_per_unit.png",
        "dark_theme_cactus_small_triple_1_19_px_per_unit.png",
    ],
)
@pytest.mark.parametrize("is_night_mode", [False, True])
def test_dino_in_mid_air_is_not_used_for_calibration(template: np.ndarray, file_name: str, is_night_mode: bool) -> None:
    frame = cv2.imread(str(FIXTURES_DIRECTORY / file_name))
    if is_night_mode:
        frame = convert_to_night_mode(frame)
    assert calibrate(frame, template) is None


@pytest.mark.parametrize(
    ("file_name", "expected_pixels_per_game_unit", "expected_baseline_y_pixels"),
    [
        ("dark_theme_cactus_small_single_2_02_px_per_unit.png", 2.021, 353),
        ("dark_theme_cactus_large_then_small_2_02_px_per_unit.png", 2.021, 353),
        ("dark_theme_cactus_small_single_1_19_px_per_unit.png", 1.191, 237),
        ("dark_theme_cactus_mixed_group_1_19_px_per_unit.png", 1.191, 237),
    ],
)
def test_grounded_running_dino_calibrates(
    template: np.ndarray, file_name: str, expected_pixels_per_game_unit: float, expected_baseline_y_pixels: int
) -> None:
    result = calibrate_or_fail(cv2.imread(str(FIXTURES_DIRECTORY / file_name)), template)
    assert result.pixels_per_game_unit == pytest.approx(expected_pixels_per_game_unit, rel=SAME_WINDOW_SCALE_TOLERANCE_FRACTION)
    assert abs(result.ground_baseline_y_pixels - expected_baseline_y_pixels) <= POSITION_TOLERANCE_PIXELS
