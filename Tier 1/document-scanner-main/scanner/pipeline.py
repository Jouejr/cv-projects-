"""The full scan: detect corners -> homography -> inverse warp -> enhance."""
from dataclasses import dataclass, field

import cv2
import numpy as np

from .detect import detect_page
from .enhance import enhance
from .geometry import homography_dlt, order_corners, output_size


@dataclass
class ScanResult:
    scan: np.ndarray
    corners: np.ndarray | None
    method: str              # contour | hough | manual | none
    H: np.ndarray | None
    debug: dict = field(default_factory=dict)


def rectify(img, corners, paper="auto"):
    """Warp the quad to a flat rectangle. Returns (page, H)."""
    corners = order_corners(corners)
    w, h = output_size(corners, paper)
    dst = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)
    H = homography_dlt(corners, dst)  # our own DLT; equals cv2.getPerspectiveTransform
    # warpPerspective does inverse warping: for each output pixel it samples
    # the input at H^-1 * p with bilinear interpolation, so there are no holes.
    page = cv2.warpPerspective(img, H, (w, h), flags=cv2.INTER_CUBIC,
                               borderMode=cv2.BORDER_REPLICATE)
    return page, H


def draw_corners(img, corners, method):
    vis = img.copy()
    if corners is not None:
        pts = corners.astype(np.int32).reshape(-1, 1, 2)
        t = max(2, img.shape[1] // 300)
        cv2.polylines(vis, [pts], True, (0, 255, 0), t)
        for i, (x, y) in enumerate(corners.astype(int)):
            cv2.circle(vis, (x, y), 4 * t, (0, 0, 255), -1)
            cv2.putText(vis, "TL TR BR BL".split()[i], (x + 5 * t, y - 5 * t),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5 * t, (0, 0, 255), t)
    cv2.putText(vis, f"method: {method}", (10, 30 * max(1, img.shape[1] // 1000)),
                cv2.FONT_HERSHEY_SIMPLEX, max(0.7, img.shape[1] / 1500), (255, 0, 255), 2)
    return vis


def scan(img, mode="color", paper="auto", corners=None, wb="white_patch"):
    """Scan a BGR photo. Pass `corners` (4x2) to skip detection (manual mode)."""
    if corners is not None:
        corners, method, dbg = order_corners(corners), "manual", {}
    else:
        corners, method, dbg = detect_page(img, return_debug=True)
    if corners is None:
        # Nothing found: keep the whole frame rather than fail silently.
        page, H = img, None
    else:
        page, H = rectify(img, corners, paper)
    out = enhance(page, mode=mode, wb=wb)
    if corners is not None:  # trim 1% so no table pixels survive along the border
        m = max(2, int(0.01 * min(out.shape[:2])))
        out = out[m:-m, m:-m]
    dbg["overlay"] = draw_corners(img, corners, method)
    dbg["warped"] = page
    return ScanResult(out, corners, method, H, dbg)
