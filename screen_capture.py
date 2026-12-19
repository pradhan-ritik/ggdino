import mss
import numpy as np

from window import WindowGeometry


def create_screen_grabber() -> mss.MSS:
    return mss.MSS()


def capture_region(screen_grabber: mss.MSS, region: WindowGeometry) -> np.ndarray:
    monitor_region = {
        "left": region.left_pixels,
        "top": region.top_pixels,
        "width": region.width_pixels,
        "height": region.height_pixels,
    }
    bgra_image = np.asarray(screen_grabber.grab(monitor_region))
    return np.ascontiguousarray(bgra_image[:, :, :3])
