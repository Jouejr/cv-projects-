"""Greedy nearest-centroid tracker with per-track history."""
from collections import deque
import numpy as np


class Track:
    def __init__(self, tid, box, frame_idx):
        self.id = tid
        self.box = box
        self.centroids = deque(maxlen=64)
        self.frames = deque(maxlen=64)
        self.bottoms = deque(maxlen=64)   # bottom-centre = road contact point
        self.add(box, frame_idx)
        self.missed = 0
        self.counted = False
        self.votes = deque(maxlen=15)   # class predictions from crops
        self.label = None
        self.speed_kmh = None

    def add(self, box, frame_idx):
        x, y, w, h = box
        self.box = box
        self.centroids.append((x + w / 2.0, y + h / 2.0))
        self.bottoms.append((x + w / 2.0, float(y + h)))
        self.frames.append(frame_idx)

    @property
    def centroid(self):
        return self.centroids[-1]


class CentroidTracker:
    def __init__(self, max_distance=70, max_missed=12):
        self.max_distance = max_distance
        self.max_missed = max_missed
        self.tracks = {}
        self.next_id = 1

    def update(self, boxes, frame_idx):
        cents = np.array([(x + w / 2.0, y + h / 2.0) for x, y, w, h in boxes]) if boxes else np.zeros((0, 2))
        ids = list(self.tracks.keys())
        used_t, used_d = set(), set()

        if ids and len(cents):
            tc = np.array([self.tracks[i].centroid for i in ids])
            dist = np.linalg.norm(tc[:, None, :] - cents[None, :, :], axis=2)
            # greedy: smallest distances first
            for flat in np.argsort(dist, axis=None):
                ti, di = divmod(int(flat), dist.shape[1])
                if ti in used_t or di in used_d or dist[ti, di] > self.max_distance:
                    continue
                t = self.tracks[ids[ti]]
                t.add(boxes[di], frame_idx)
                t.missed = 0
                used_t.add(ti)
                used_d.add(di)

        for ti, tid in enumerate(ids):
            if ti not in used_t:
                self.tracks[tid].missed += 1
                if self.tracks[tid].missed > self.max_missed:
                    del self.tracks[tid]

        for di, box in enumerate(boxes):
            if di not in used_d:
                self.tracks[self.next_id] = Track(self.next_id, box, frame_idx)
                self.next_id += 1

        return [t for t in self.tracks.values() if t.missed == 0]
