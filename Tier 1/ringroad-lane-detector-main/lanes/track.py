"""Temporal smoothing across frames, and the lane-departure measure.

A single frame is noisy (a dash gap, a shadow, a passing car). Lanes move
slowly, so each side is an exponential moving average of its (a, b), with
a gate that rejects sudden jumps and a short memory when a side is lost.
"""
from dataclasses import dataclass

import numpy as np


@dataclass
class SideState:
    line: tuple | None = None
    missed: int = 0


class LaneTracker:
    def __init__(self, height, alpha=0.4, max_jump_px=60, hold_frames=12, horizon=0.63):
        self.h = height
        self.alpha = alpha                  # weight of the new measurement
        self.max_jump = max_jump_px * height / 540
        self.hold = hold_frames             # frames a lost side is kept (0.5 s at 25 fps)
        self.y_top = horizon * height
        self.sides = {"left": SideState(), "right": SideState()}

    def _x(self, line, y):
        return line[0] * y + line[1]

    def _jump(self, old, new):
        """Largest horizontal disagreement at the bottom and at the top of the lane area."""
        return max(abs(self._x(old, y) - self._x(new, y)) for y in (self.h, self.y_top))

    def update(self, left, right):
        out = {}
        for name, meas in (("left", left), ("right", right)):
            s = self.sides[name]
            if meas is not None and s.line is not None and self._jump(s.line, meas) > self.max_jump:
                meas = None                 # implausible jump: treat as a miss
            if meas is None:
                s.missed += 1
                if s.missed > self.hold:
                    s.line = None
            else:
                s.missed = 0
                s.line = meas if s.line is None else tuple(
                    (1 - self.alpha) * np.array(s.line) + self.alpha * np.array(meas))
            out[name] = s.line
        return out["left"], out["right"]


def departure(left, right, width, height, lane_width_m=3.5, warn_frac=0.25):
    """Offset of the car from the lane centre, measured at the bottom row.

    The camera is assumed to sit on the car's centre line, so the car is at
    x = width / 2. The lane's pixel width at the bottom row gives the metres-
    per-pixel scale (Egyptian / most motorway lanes are ~3.5 m wide).
    Returns (offset_m, warning) or (None, False) if a side is missing.
    Positive offset = car is right of centre.
    """
    if left is None or right is None:
        return None, False
    xl = left[0] * height + left[1]
    xr = right[0] * height + right[1]
    lane_px = xr - xl
    if lane_px <= 0:
        return None, False
    offset_px = width / 2 - (xl + xr) / 2
    offset_m = offset_px * lane_width_m / lane_px
    return float(offset_m), abs(offset_px) > warn_frac * lane_px
