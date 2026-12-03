"""Shared video, optical-flow, and display settings."""

import cv2

APP_VERSION = "1.0.0"

DISPLAY_MAX_WIDTH = 1280
DISPLAY_MAX_HEIGHT = 720

# Shi–Tomasi: corner count, strength relative to the strongest corner,
# separation in pixels, and neighborhood used to assess each corner.
FEATURE_MAX_CORNERS = 150
FEATURE_QUALITY_LEVEL = 0.01
FEATURE_MIN_DISTANCE = 5.0
FEATURE_BLOCK_SIZE = 3

# Lucas–Kanade: local search window, pyramid depth, convergence, and quality gate.
LK_WINDOW_SIZE = (21, 21)
LK_MAX_LEVEL = 3
LK_CRITERIA = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01)
LK_FORWARD_BACKWARD = True
LK_FB_THRESHOLD = 1.5  # Maximum return error in pixels.
MIN_VALID_VECTORS = 3

# Farnebäck: pyramid spacing/depth, local smoothing, iterations, polynomial
# neighborhood/smoothing, and OpenCV flags.
FB_PYR_SCALE = 0.5
FB_LEVELS = 3
FB_WINDOW_SIZE = 21
FB_ITERATIONS = 3
FB_POLY_N = 5
FB_POLY_SIGMA = 1.2
FB_FLAGS = 0

# Motion overlays: grid spacing and vector length multiplier.
VECTOR_SAMPLE_STEP = 12
ARROW_SCALE = 2.0
HSV_MAGNITUDE_SCALE = 5.0  # Pixels mapped to maximum brightness.

# Dense tracking checks a central ROI patch against the next frame.
DENSE_ROI_INSET_FRACTION = 0.1
DENSE_MAX_MEAN_ABS_DIFFERENCE = 30.0  # Intensity levels (uint8).


def algorithm_parameters() -> dict[str, object]:
    """Snapshot fixed CV parameters for reproducible exports."""
    names = (
        "FEATURE_MAX_CORNERS",
        "FEATURE_QUALITY_LEVEL",
        "FEATURE_MIN_DISTANCE",
        "FEATURE_BLOCK_SIZE",
        "LK_WINDOW_SIZE",
        "LK_MAX_LEVEL",
        "LK_CRITERIA",
        "LK_FORWARD_BACKWARD",
        "LK_FB_THRESHOLD",
        "MIN_VALID_VECTORS",
        "FB_PYR_SCALE",
        "FB_LEVELS",
        "FB_WINDOW_SIZE",
        "FB_ITERATIONS",
        "FB_POLY_N",
        "FB_POLY_SIGMA",
        "FB_FLAGS",
        "DENSE_ROI_INSET_FRACTION",
        "DENSE_MAX_MEAN_ABS_DIFFERENCE",
    )
    return {name: globals()[name] for name in names}
