"""Stretch goal: rough speed from frame-to-frame displacement on the ground plane.

A homography H maps image pixels -> ground-plane metres (calibrated from 4 known
points, e.g. a lane-marking rectangle, as in Week 9). The bottom-centre of the
box is used because it touches the road; the centroid sits above the plane.
"""
import cv2
import numpy as np


class SpeedEstimator:
    def __init__(self, image_points, world_points, fps, smooth_frames=8):
        self.H, _ = cv2.findHomography(np.float32(image_points), np.float32(world_points))
        self.fps = fps
        self.n = smooth_frames

    def to_world(self, pt):
        p = cv2.perspectiveTransform(np.float32([[pt]]), self.H)
        return p[0, 0]

    def update(self, track):
        if len(track.frames) < self.n + 1:
            return track.speed_kmh
        # ground-contact points of the box at the two ends of the window
        pts = list(track.bottoms)
        p0, p1 = pts[-self.n - 1], pts[-1]
        d = np.linalg.norm(self.to_world(p1) - self.to_world(p0))
        dt = (track.frames[-1] - track.frames[-self.n - 1]) / self.fps
        if dt <= 0:
            return track.speed_kmh
        v = d / dt * 3.6
        # exponential smoothing to calm the jitter of blob centroids
        track.speed_kmh = v if track.speed_kmh is None else 0.7 * track.speed_kmh + 0.3 * v
        return track.speed_kmh
