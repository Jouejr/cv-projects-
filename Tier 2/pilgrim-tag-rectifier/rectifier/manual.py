"""Manual corner selection - fallback when automatic detection fails.

Two ways in:
  * interactive : click 4 corners in an OpenCV window (needs a display)
  * headless    : pass --corners "x1,y1,x2,y2,x3,y3,x4,y4" on the CLI
"""
import cv2
import numpy as np

from .geometry import order_points


def parse_corners(text):
    vals = [float(v) for v in text.replace(";", ",").split(",") if v.strip()]
    if len(vals) != 8:
        raise ValueError("need exactly 8 numbers: x1,y1,x2,y2,x3,y3,x4,y4")
    return order_points(np.array(vals, np.float32).reshape(4, 2))


def select_corners(img, initial=None, window="Select 4 corners"):
    """Click 4 corners; R = reset, ENTER = accept, ESC = cancel (returns None).
    If `initial` is given, it is drawn as a suggestion and ENTER accepts it."""
    scale = min(1.0, 1000.0 / max(img.shape[:2]))
    base = cv2.resize(img, None, fx=scale, fy=scale)
    pts = [] if initial is None else [tuple(p * scale) for p in initial]

    def redraw():
        view = base.copy()
        for p in pts:
            cv2.circle(view, (int(p[0]), int(p[1])), 6, (0, 0, 255), -1, cv2.LINE_AA)
        if len(pts) == 4:
            q = order_points(np.array(pts, np.float32)).astype(np.int32)
            cv2.polylines(view, [q], True, (0, 255, 0), 2, cv2.LINE_AA)
        cv2.putText(view, "click 4 corners | R reset | ENTER accept | ESC cancel",
                    (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2, cv2.LINE_AA)
        cv2.imshow(window, view)

    def on_mouse(ev, x, y, *_):
        if ev == cv2.EVENT_LBUTTONDOWN and len(pts) < 4:
            pts.append((x, y))
            redraw()

    cv2.namedWindow(window)
    cv2.setMouseCallback(window, on_mouse)
    redraw()
    result = None
    while True:
        k = cv2.waitKey(20) & 0xFF
        if k in (ord("r"), ord("R")):
            pts.clear()
            redraw()
        elif k in (13, 10) and len(pts) == 4:
            result = order_points(np.array(pts, np.float32) / scale)
            break
        elif k == 27:
            break
    cv2.destroyWindow(window)
    return result


def display_available():
    try:
        cv2.namedWindow("_probe", cv2.WINDOW_NORMAL)
        cv2.destroyWindow("_probe")
        return True
    except cv2.error:
        return False
