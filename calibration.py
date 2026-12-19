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
