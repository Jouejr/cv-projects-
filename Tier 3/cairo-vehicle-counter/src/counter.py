"""Line-crossing counter with per-class tallies."""
from collections import Counter


def _side(p, a, b):
    """Sign of the cross product: which side of line a->b point p lies on."""
    return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])


def _segments_intersect(p1, p2, a, b):
    """p1 is strictly on one side; p2 strictly on the other; crossing within the line's extent."""
    d1, d2 = _side(p1, a, b), _side(p2, a, b)
    d3, d4 = _side(a, p1, p2), _side(b, p1, p2)
    return (d1 * d2 < 0) and (d3 * d4 <= 0)


class LineCounter:
    def __init__(self, line, direction="both"):
        self.a, self.b = tuple(line[0]), tuple(line[1])
        self.direction = direction
        self.tally = Counter()
        self.events = []   # (frame, track_id, class, direction, speed)

    def check(self, track, frame_idx):
        """Returns direction string if this track just crossed the line, else None."""
        if track.counted:
            return None
        p_now = track.centroid
        if _side(p_now, self.a, self.b) == 0:
            return None          # exactly on the line: wait for the next frame
        # compare with the last point that was strictly off the line, so a
        # centroid landing exactly on the line is never skipped
        p_prev = getattr(track, "_last_off_line", None)
        track._last_off_line = p_now
        if p_prev is None or not _segments_intersect(p_prev, p_now, self.a, self.b):
            return None
        d = "down" if _side(p_now, self.a, self.b) > 0 else "up"
        if self.direction != "both" and d != self.direction:
            return None
        track.counted = True
        return d

    def register(self, track, frame_idx, direction):
        label = track.label or "unknown"
        self.tally[label] += 1
        self.events.append((frame_idx, track.id, label, direction,
                            None if track.speed_kmh is None else round(track.speed_kmh, 1)))

    @property
    def total(self):
        return sum(self.tally.values())
