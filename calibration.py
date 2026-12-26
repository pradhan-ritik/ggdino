from dataclasses import dataclass

import cv2
import numpy as np

import config


@dataclass(frozen=True)
class PixelBox:
    left: int
    top: int
    width: int
    height: int

    @property
    def right(self) -> int:
        return self.left + self.width

    @property
    def bottom(self) -> int:
        return self.top + self.height


def convert_to_gray(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return image
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def collect_border_pixels(gray_image: np.ndarray) -> np.ndarray:
    return np.concatenate([gray_image[0, :], gray_image[-1, :], gray_image[:, 0], gray_image[:, -1]])


def find_background_level(gray_image: np.ndarray) -> int:
    border_pixels = collect_border_pixels(gray_image)
    pixel_counts = np.bincount(border_pixels, minlength=256)
    return int(np.argmax(pixel_counts))


def build_foreground_mask(gray_image: np.ndarray, background_level: int) -> np.ndarray:
    contrast = cv2.absdiff(gray_image, np.full_like(gray_image, background_level))
    return np.where(contrast > config.FOREGROUND_CONTRAST_THRESHOLD, 255, 0).astype(np.uint8)


def find_foreground_bounds(foreground_mask: np.ndarray) -> PixelBox | None:
    foreground_rows, foreground_columns = np.nonzero(foreground_mask)
    if foreground_rows.size == 0:
        return None
    top = int(foreground_rows.min())
    left = int(foreground_columns.min())
    return PixelBox(
        left=left,
        top=top,
        width=int(foreground_columns.max()) - left + 1,
        height=int(foreground_rows.max()) - top + 1,
    )


def crop(image: np.ndarray, box: PixelBox) -> np.ndarray:
    return image[box.top : box.bottom, box.left : box.right]


def estimate_pixels_per_game_unit(dino_height_pixels: int) -> float:
    return dino_height_pixels / config.STANDING_DINO_HEIGHT_GAME_UNITS


def remove_thin_horizontal_lines(foreground_mask: np.ndarray, pixels_per_game_unit: float) -> np.ndarray:
    line_thickness_pixels = config.GROUND_LINE_THICKNESS_GAME_UNITS * pixels_per_game_unit
    kernel_height_pixels = max(2, round(line_thickness_pixels) + 1)
    vertical_kernel = np.ones((kernel_height_pixels, 1), dtype=np.uint8)
    return cv2.morphologyEx(foreground_mask, cv2.MORPH_OPEN, vertical_kernel)


def find_sprite_bounds(gray_image: np.ndarray) -> PixelBox | None:
    foreground_mask = build_foreground_mask(gray_image, find_background_level(gray_image))
    rough_bounds = find_foreground_bounds(foreground_mask)
    if rough_bounds is None:
        return None
    pixels_per_game_unit = estimate_pixels_per_game_unit(rough_bounds.height)
    sprite_mask = remove_thin_horizontal_lines(foreground_mask, pixels_per_game_unit)
    sprite_bounds = find_foreground_bounds(sprite_mask)
    if sprite_bounds is None:
        return None
    return PixelBox(left=sprite_bounds.left, top=rough_bounds.top, width=sprite_bounds.width, height=rough_bounds.height)


def tighten_to_foreground(image: np.ndarray) -> np.ndarray | None:
    sprite_bounds = find_sprite_bounds(convert_to_gray(image))
    if sprite_bounds is None:
        return None
    return crop(image, sprite_bounds)


@dataclass(frozen=True)
class TemplateMatch:
    box: PixelBox
    confidence: float


@dataclass(frozen=True)
class CalibrationResult:
    dino_box: PixelBox
    pixels_per_game_unit: float
    ground_baseline_y_pixels: int
    scan_area: PixelBox
    match_confidence: float


def load_template(template_path: str = config.DINO_TEMPLATE_PATH) -> np.ndarray:
    template = cv2.imread(template_path, cv2.IMREAD_GRAYSCALE)
    if template is None:
        raise FileNotFoundError(f"Dino template not found at {template_path}. Run capture_template.py first.")
    return template


def list_geometric_steps(start: float, stop: float, step_ratio: float) -> list[float]:
    steps = []
    value = start
    while value <= stop:
        steps.append(value)
        value *= step_ratio
    return steps


def resize_by_factor(image: np.ndarray, resize_factor: float) -> np.ndarray:
    if resize_factor == 1.0:
        return image
    interpolation = cv2.INTER_AREA if resize_factor < 1.0 else cv2.INTER_LINEAR
    return cv2.resize(image, None, fx=resize_factor, fy=resize_factor, interpolation=interpolation)


def resize_template_to_scale(template: np.ndarray, template_pixels_per_game_unit: float, target_pixels_per_game_unit: float) -> np.ndarray:
    resize_factor = target_pixels_per_game_unit / template_pixels_per_game_unit
    target_height_pixels = max(1, round(template.shape[0] * resize_factor))
    target_width_pixels = max(1, round(template.shape[1] * resize_factor))
    interpolation = cv2.INTER_AREA if resize_factor < 1.0 else cv2.INTER_LINEAR
    return cv2.resize(template, (target_width_pixels, target_height_pixels), interpolation=interpolation)


def find_best_match(gray_image: np.ndarray, gray_template: np.ndarray) -> TemplateMatch | None:
    template_height_pixels, template_width_pixels = gray_template.shape
    if template_height_pixels > gray_image.shape[0] or template_width_pixels > gray_image.shape[1]:
        return None
    if float(gray_template.std()) == 0.0:
        return None
    correlation = cv2.matchTemplate(gray_image, gray_template, cv2.TM_CCOEFF_NORMED)
    match_strength = np.abs(np.nan_to_num(correlation, nan=0.0, posinf=0.0, neginf=0.0))
    match_strength[match_strength > 1.0] = 0.0
    _, best_strength, _, best_location = cv2.minMaxLoc(match_strength)
    return TemplateMatch(
        box=PixelBox(left=best_location[0], top=best_location[1], width=template_width_pixels, height=template_height_pixels),
        confidence=float(best_strength),
    )


def scale_box(box: PixelBox, scale_factor: float) -> PixelBox:
    return PixelBox(
        left=round(box.left * scale_factor),
        top=round(box.top * scale_factor),
        width=round(box.width * scale_factor),
        height=round(box.height * scale_factor),
    )


def search_coarse_scale(gray_frame: np.ndarray, template: np.ndarray, template_pixels_per_game_unit: float, pixels_per_game_unit: float) -> TemplateMatch | None:
    dino_height_pixels = pixels_per_game_unit * config.STANDING_DINO_HEIGHT_GAME_UNITS
    frame_resize_factor = min(1.0, config.COARSE_SEARCH_DINO_HEIGHT_PIXELS / dino_height_pixels)
    reduced_frame = resize_by_factor(gray_frame, frame_resize_factor)
    reduced_template = resize_template_to_scale(template, template_pixels_per_game_unit, pixels_per_game_unit * frame_resize_factor)
    reduced_match = find_best_match(reduced_frame, reduced_template)
    if reduced_match is None:
        return None
    return TemplateMatch(box=scale_box(reduced_match.box, 1.0 / frame_resize_factor), confidence=reduced_match.confidence)


def search_all_coarse_scales(gray_frame: np.ndarray, template: np.ndarray, template_pixels_per_game_unit: float) -> tuple[float, TemplateMatch] | None:
    best_scale_and_match: tuple[float, TemplateMatch] | None = None
    candidate_scales = list_geometric_steps(
        config.MINIMUM_PIXELS_PER_GAME_UNIT, config.MAXIMUM_PIXELS_PER_GAME_UNIT, config.COARSE_SCALE_STEP_RATIO
    )
    for pixels_per_game_unit in candidate_scales:
        match = search_coarse_scale(gray_frame, template, template_pixels_per_game_unit, pixels_per_game_unit)
        if match is None:
            continue
        if best_scale_and_match is None or match.confidence > best_scale_and_match[1].confidence:
            best_scale_and_match = (pixels_per_game_unit, match)
    return best_scale_and_match


def expand_box_within_image(box: PixelBox, margin_pixels: int, image_shape: tuple[int, ...]) -> PixelBox:
    image_height_pixels, image_width_pixels = image_shape[:2]
    left = max(0, box.left - margin_pixels)
    top = max(0, box.top - margin_pixels)
    right = min(image_width_pixels, box.right + margin_pixels)
    bottom = min(image_height_pixels, box.bottom + margin_pixels)
    return PixelBox(left=left, top=top, width=right - left, height=bottom - top)


def list_fine_scales(coarse_pixels_per_game_unit: float) -> list[float]:
    step_exponents = range(-config.FINE_SCALE_STEPS_EACH_SIDE, config.FINE_SCALE_STEPS_EACH_SIDE + 1)
    return [coarse_pixels_per_game_unit * config.FINE_SCALE_STEP_RATIO**exponent for exponent in step_exponents]


def refine_match(gray_frame: np.ndarray, template: np.ndarray, template_pixels_per_game_unit: float, coarse_pixels_per_game_unit: float, coarse_match: TemplateMatch) -> TemplateMatch:
    largest_scale = coarse_pixels_per_game_unit * config.FINE_SCALE_STEP_RATIO**config.FINE_SCALE_STEPS_EACH_SIDE
    margin_pixels = round(config.REFINE_SEARCH_MARGIN_GAME_UNITS * largest_scale)
    search_area = expand_box_within_image(coarse_match.box, margin_pixels, gray_frame.shape)
    search_image = crop(gray_frame, search_area)
    best_match = coarse_match
    for pixels_per_game_unit in list_fine_scales(coarse_pixels_per_game_unit):
        scaled_template = resize_template_to_scale(template, template_pixels_per_game_unit, pixels_per_game_unit)
        local_match = find_best_match(search_image, scaled_template)
        if local_match is None or local_match.confidence <= best_match.confidence:
            continue
        frame_box = PixelBox(
            left=search_area.left + local_match.box.left,
            top=search_area.top + local_match.box.top,
            width=local_match.box.width,
            height=local_match.box.height,
        )
        best_match = TemplateMatch(box=frame_box, confidence=local_match.confidence)
    return best_match


def locate_dino(gray_frame: np.ndarray, template: np.ndarray) -> TemplateMatch | None:
    template_pixels_per_game_unit = estimate_pixels_per_game_unit(template.shape[0])
    coarse_result = search_all_coarse_scales(gray_frame, template, template_pixels_per_game_unit)
    if coarse_result is None:
        return None
    coarse_pixels_per_game_unit, coarse_match = coarse_result
    return refine_match(gray_frame, template, template_pixels_per_game_unit, coarse_pixels_per_game_unit, coarse_match)


def compute_scan_area(dino_box: PixelBox, pixels_per_game_unit: float, frame_shape: tuple[int, ...]) -> PixelBox:
    frame_height_pixels, frame_width_pixels = frame_shape[:2]
    scan_height_pixels = round(config.SCAN_AREA_HEIGHT_GAME_UNITS * pixels_per_game_unit)
    scan_width_pixels = round(config.SCAN_AREA_WIDTH_GAME_UNITS * pixels_per_game_unit)
    top = max(0, dino_box.bottom - scan_height_pixels)
    bottom = min(frame_height_pixels, dino_box.bottom)
    right = min(frame_width_pixels, dino_box.left + scan_width_pixels)
    return PixelBox(left=dino_box.left, top=top, width=right - dino_box.left, height=bottom - top)


def compute_ground_line_search_area(dino_box: PixelBox, pixels_per_game_unit: float, frame_shape: tuple[int, ...]) -> PixelBox | None:
    lowest_height_pixels = round(config.GROUND_LINE_SEARCH_LOWEST_GAME_UNITS * pixels_per_game_unit)
    highest_height_pixels = round(config.GROUND_LINE_SEARCH_HIGHEST_GAME_UNITS * pixels_per_game_unit)
    extra_width_pixels = round(config.GROUND_LINE_SEARCH_EXTRA_WIDTH_GAME_UNITS * pixels_per_game_unit)
    search_area = PixelBox(
        left=dino_box.left,
        top=dino_box.bottom - highest_height_pixels,
        width=dino_box.width + extra_width_pixels,
        height=highest_height_pixels - lowest_height_pixels + 1,
    )
    return clip_box(search_area, PixelBox(left=0, top=0, width=frame_shape[1], height=frame_shape[0]))


def is_dino_on_ground(gray_frame: np.ndarray, dino_box: PixelBox, pixels_per_game_unit: float) -> bool:
    search_area = compute_ground_line_search_area(dino_box, pixels_per_game_unit, gray_frame.shape)
    if search_area is None:
        return False
    background_level = find_background_level(gray_frame)
    foreground_mask = build_foreground_mask(crop(gray_frame, search_area), background_level)
    best_row_coverage = float((foreground_mask > 0).mean(axis=1).max())
    return best_row_coverage >= config.MINIMUM_GROUND_LINE_COVERAGE


def find_most_common_level(gray_image: np.ndarray) -> int:
    step_pixels = config.BACKGROUND_SAMPLE_STEP_PIXELS
    return int(np.argmax(np.bincount(gray_image[::step_pixels, ::step_pixels].ravel(), minlength=256)))


def has_template_background(gray_image: np.ndarray, gray_template: np.ndarray) -> bool:
    level_difference = abs(find_most_common_level(gray_image) - find_background_level(gray_template))
    return level_difference <= config.BACKGROUND_LEVEL_TOLERANCE


def repaint_background(gray_image: np.ndarray, gray_template: np.ndarray) -> np.ndarray:
    background_level = np.full_like(gray_image, find_most_common_level(gray_image))
    is_background = cv2.absdiff(gray_image, background_level) <= config.BACKGROUND_LEVEL_TOLERANCE
    return np.where(is_background, find_background_level(gray_template), gray_image).astype(np.uint8)


def calibrate(frame: np.ndarray, template: np.ndarray) -> CalibrationResult | None:
    gray_frame = convert_to_gray(frame)
    gray_template = convert_to_gray(template)
    calibration = calibrate_gray_frame(gray_frame, gray_template)
    if calibration is not None or has_template_background(gray_frame, gray_template):
        return calibration
    return calibrate_gray_frame(repaint_background(gray_frame, gray_template), gray_template)


def calibrate_gray_frame(gray_frame: np.ndarray, gray_template: np.ndarray) -> CalibrationResult | None:
    dino_match = locate_dino(gray_frame, gray_template)
    if dino_match is None or dino_match.confidence < config.MINIMUM_CALIBRATION_CONFIDENCE:
        return None
    pixels_per_game_unit = estimate_pixels_per_game_unit(dino_match.box.height)
    if not is_dino_on_ground(gray_frame, dino_match.box, pixels_per_game_unit):
        return None
    return CalibrationResult(
        dino_box=dino_match.box,
        pixels_per_game_unit=pixels_per_game_unit,
        ground_baseline_y_pixels=dino_match.box.bottom,
        scan_area=compute_scan_area(dino_match.box, pixels_per_game_unit, gray_frame.shape),
        match_confidence=dino_match.confidence,
    )


def translate_box(box: PixelBox, offset_left_pixels: int, offset_top_pixels: int) -> PixelBox:
    return PixelBox(left=box.left + offset_left_pixels, top=box.top + offset_top_pixels, width=box.width, height=box.height)


def combine_boxes(first_box: PixelBox, second_box: PixelBox) -> PixelBox:
    left = min(first_box.left, second_box.left)
    top = min(first_box.top, second_box.top)
    right = max(first_box.right, second_box.right)
    bottom = max(first_box.bottom, second_box.bottom)
    return PixelBox(left=left, top=top, width=right - left, height=bottom - top)


def clip_box(box: PixelBox, bounds: PixelBox) -> PixelBox | None:
    left = max(box.left, bounds.left)
    top = max(box.top, bounds.top)
    right = min(box.right, bounds.right)
    bottom = min(box.bottom, bounds.bottom)
    if right <= left or bottom <= top:
        return None
    return PixelBox(left=left, top=top, width=right - left, height=bottom - top)


def scale_template_to_calibration(template: np.ndarray, calibration: CalibrationResult) -> np.ndarray:
    gray_template = convert_to_gray(template)
    template_pixels_per_game_unit = estimate_pixels_per_game_unit(gray_template.shape[0])
    return resize_template_to_scale(gray_template, template_pixels_per_game_unit, calibration.pixels_per_game_unit)


def measure_dino_presence(image: np.ndarray, expected_dino_box: PixelBox, scaled_template: np.ndarray, pixels_per_game_unit: float) -> float:
    margin_pixels = round(config.DINO_PRESENCE_SEARCH_MARGIN_GAME_UNITS * pixels_per_game_unit)
    image_box = PixelBox(left=0, top=0, width=image.shape[1], height=image.shape[0])
    padded_box = PixelBox(
        left=expected_dino_box.left - margin_pixels,
        top=expected_dino_box.top - margin_pixels,
        width=expected_dino_box.width + 2 * margin_pixels,
        height=expected_dino_box.height + 2 * margin_pixels,
    )
    search_area = clip_box(padded_box, image_box)
    if search_area is None:
        return 0.0
    match = find_best_match(convert_to_gray(crop(image, search_area)), scaled_template)
    if match is None:
        return 0.0
    return match.confidence


def is_dino_present(image: np.ndarray, expected_dino_box: PixelBox, scaled_template: np.ndarray, pixels_per_game_unit: float) -> bool:
    presence_confidence = measure_dino_presence(image, expected_dino_box, scaled_template, pixels_per_game_unit)
    if presence_confidence >= config.MINIMUM_DINO_PRESENCE_CONFIDENCE:
        return True
    gray_image = convert_to_gray(image)
    if has_template_background(gray_image, scaled_template):
        return False
    repainted_image = repaint_background(gray_image, scaled_template)
    repainted_confidence = measure_dino_presence(repainted_image, expected_dino_box, scaled_template, pixels_per_game_unit)
    return repainted_confidence >= config.MINIMUM_DINO_PRESENCE_CONFIDENCE
