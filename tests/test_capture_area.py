from calibration import CalibrationResult, PixelBox, clip_box, combine_boxes
from main import CalibratedView, compute_capture_area_on_screen, convert_to_capture_coordinates

SCREEN = PixelBox(left=0, top=0, width=3440, height=1440)


def make_calibrated_view(origin_left_pixels: int, origin_top_pixels: int) -> CalibratedView:
    calibration = CalibrationResult(
        dino_box=PixelBox(left=278, top=223, width=44, height=47),
        pixels_per_game_unit=1.0,
        ground_baseline_y_pixels=270,
        scan_area=PixelBox(left=278, top=170, width=600, height=100),
        match_confidence=0.99,
    )
    return CalibratedView(calibration=calibration, origin_left_pixels=origin_left_pixels, origin_top_pixels=origin_top_pixels)


def test_capture_area_covers_dino_and_scan_area_with_margin() -> None:
    calibrated_view = make_calibrated_view(origin_left_pixels=122, origin_top_pixels=119)
    capture_area = compute_capture_area_on_screen(calibrated_view, SCREEN)
    assert capture_area == PixelBox(left=122 + 278 - 6, top=119 + 170 - 6, width=612, height=112)


def test_capture_area_is_clipped_to_visible_window() -> None:
    calibrated_view = make_calibrated_view(origin_left_pixels=-278, origin_top_pixels=0)
    visible_window = PixelBox(left=0, top=0, width=400, height=600)
    capture_area = compute_capture_area_on_screen(calibrated_view, visible_window)
    assert capture_area is not None
    assert capture_area.left == visible_window.left
    assert capture_area.right == visible_window.right


def test_boxes_convert_into_capture_coordinates() -> None:
    calibrated_view = make_calibrated_view(origin_left_pixels=122, origin_top_pixels=119)
    capture_area = compute_capture_area_on_screen(calibrated_view, SCREEN)
    assert capture_area is not None
    dino_in_capture = convert_to_capture_coordinates(calibrated_view.calibration.dino_box, calibrated_view, capture_area)
    assert (dino_in_capture.left, dino_in_capture.top) == (6, 53 + 6)


def test_combine_and_clip_boxes() -> None:
    assert combine_boxes(PixelBox(0, 0, 10, 10), PixelBox(5, 5, 10, 10)) == PixelBox(0, 0, 15, 15)
    assert clip_box(PixelBox(-5, -5, 10, 10), PixelBox(0, 0, 100, 100)) == PixelBox(0, 0, 5, 5)
    assert clip_box(PixelBox(200, 200, 10, 10), PixelBox(0, 0, 100, 100)) is None
