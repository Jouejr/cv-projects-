"""Connected-component segmentation of characters, words and lines.

Arabic letters are often made of several components (a body plus one to
three dots, or a hamza). Plain connected components would therefore return
"dots" as separate characters. We group every small secondary component with
the main body it overlaps horizontally, then order glyphs right-to-left.

Input to every function: binary ink mask, ink = 255.
"""
from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass
class Glyph:
    x: int
    y: int
    w: int
    h: int
    mask: np.ndarray            # crop of the ink mask, ink = 255
    n_parts: int = 1            # body + diacritic components merged in
    split: bool = False         # produced by splitting a wide (connected) blob
    meta: dict = field(default_factory=dict)

    @property
    def bbox(self):
        return self.x, self.y, self.w, self.h

    @property
    def cx(self):
        return self.x + self.w / 2


def _components(ink, min_area):
    n, labels, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    comps = []
    for i in range(1, n):
        x, y, w, h, a = stats[i]
        if a >= min_area:
            comps.append({"id": i, "x": x, "y": y, "w": w, "h": h, "area": a})
    return comps, labels


def _overlap(a0, a1, b0, b1):
    return max(0, min(a1, b1) - max(a0, b0))


def group_components(ink, min_area=None, secondary_ratio=0.18, height_ratio=0.5):
    """Group bodies with their dots/hamzas. Returns glyphs ordered right-to-left."""
    if min_area is None:
        min_area = max(4, int(ink.size * 1e-5))
    comps, labels = _components(ink, min_area)
    if not comps:
        return []

    areas = np.array([c["area"] for c in comps], dtype=float)
    heights = np.array([c["h"] for c in comps], dtype=float)
    big = areas >= np.median(areas)
    ref_area = np.median(areas[big])
    ref_h = np.median(heights[big])

    mains, secondaries = [], []
    for c in sorted(comps, key=lambda c: -c["area"]):
        # Rule 1: small and short compared with typical letter bodies (dots, hamza)
        is_secondary = c["area"] < secondary_ratio * ref_area and c["h"] < height_ratio * ref_h
        # Rule 2: sits horizontally inside a much bigger body (kaf's inner stroke,
        # a blob of three dots on theh/sheen) even if it is not "tiny"
        if not is_secondary:
            for m in mains:
                ov = _overlap(c["x"], c["x"] + c["w"], m["x"], m["x"] + m["w"])
                if ov >= 0.6 * c["w"] and c["area"] <= 0.5 * m["area"] and c["h"] <= 0.75 * m["h"]:
                    is_secondary = True
                    break
        (secondaries if is_secondary else mains).append(c)
    if not mains:                       # e.g. an image of a lone hamza
        mains, secondaries = comps, []

    groups = [[m] for m in mains]
    for s in secondaries:
        s0, s1 = s["x"], s["x"] + s["w"]
        scx = s["x"] + s["w"] / 2
        best, best_key = None, None
        for gi, g in enumerate(groups):
            m = g[0]
            ov = _overlap(s0, s1, m["x"], m["x"] + m["w"])
            dist = abs(scx - (m["x"] + m["w"] / 2))
            key = (-ov, dist)           # most overlap first, then nearest
            if best_key is None or key < best_key:
                best, best_key = gi, key
        groups[best].append(s)

    glyphs = []
    for g in groups:
        x0 = min(c["x"] for c in g)
        y0 = min(c["y"] for c in g)
        x1 = max(c["x"] + c["w"] for c in g)
        y1 = max(c["y"] + c["h"] for c in g)
        ids = [c["id"] for c in g]
        crop = np.isin(labels[y0:y1, x0:x1], ids).astype(np.uint8) * 255
        body = g[0]
        meta = {
            "body": (int(body["x"]), int(body["y"]), int(body["w"]), int(body["h"])),
            "secondaries": [(s["x"] + s["w"] / 2, s["y"] + s["h"] / 2, int(s["area"])) for s in g[1:]],
        }
        glyphs.append(Glyph(int(x0), int(y0), int(x1 - x0), int(y1 - y0), crop,
                            n_parts=len(g), meta=meta))

    glyphs.sort(key=lambda gl: -gl.cx)  # Arabic reads right-to-left
    return glyphs


def split_wide_glyph(glyph, max_aspect=1.3, min_seg_frac=0.35):
    """EXPERIMENTAL: cut a connected sub-word into letters.

    Joined Arabic letters meet along a thin horizontal baseline stroke. We find
    the baseline row (max horizontal projection of the body), then cut at
    columns whose only ink is a thin stroke inside the baseline band. This is a
    classic heuristic and over-segments letters such as seen/sheen.
    """
    m = glyph.mask > 0
    h, w = m.shape
    if w < max_aspect * h or h < 8:
        return [glyph]

    rows = m.sum(axis=1)
    baseline = int(np.argmax(rows))
    col_ink = m.sum(axis=0)
    stroke = max(2, int(np.median(col_ink[col_ink > 0])) if (col_ink > 0).any() else 2)
    band = max(2, int(stroke * 1.5))

    candidates = []
    for xc in range(w):
        ys = np.where(m[:, xc])[0]
        if len(ys) == 0 or len(ys) > band:
            continue
        if ys.min() >= baseline - band and ys.max() <= baseline + band:
            candidates.append(xc)

    min_seg = max(3, int(min_seg_frac * h))
    cuts, run = [], []
    for xc in candidates + [None]:
        if run and (xc is None or xc != run[-1] + 1):
            cuts.append(run[len(run) // 2])
            run = []
        if xc is not None:
            run.append(xc)

    edges = [0]
    for c in cuts:
        if c - edges[-1] >= min_seg and w - c >= min_seg:
            edges.append(c)
    edges.append(w)
    if len(edges) <= 2:
        return [glyph]

    parts = []
    for a, b in zip(edges[:-1], edges[1:]):
        sub = glyph.mask[:, a:b]
        ys = np.where(sub.any(axis=1))[0]
        if len(ys) == 0:
            continue
        sub = sub[ys.min():ys.max() + 1]
        parts.append(Glyph(glyph.x + a, glyph.y + int(ys.min()), b - a, sub.shape[0], sub,
                           n_parts=1, split=True))
    parts.sort(key=lambda gl: -gl.cx)
    return parts


def segment_word(ink, split_connected=False, **kw):
    """Binary image of one word -> list of character glyphs (right-to-left)."""
    glyphs = group_components(ink, **kw)
    if split_connected:
        out = []
        for g in glyphs:
            out.extend(split_wide_glyph(g))
        glyphs = out
    return glyphs


def segment_lines(ink, min_gap=2, min_height_frac=0.25):
    """Split a page into text lines using the horizontal projection profile."""
    rows = (ink > 0).sum(axis=1)
    on = rows > max(1, 0.01 * rows.max()) if rows.max() else rows > 0
    lines, start, gap = [], None, 0
    for y, v in enumerate(on):
        if v:
            if start is None:
                start = y
            gap = 0
        elif start is not None:
            gap += 1
            if gap >= min_gap:
                lines.append((start, y - gap + 1))
                start, gap = None, 0
    if start is not None:
        lines.append((start, len(on)))
    if not lines:
        return []
    heights = np.array([b - a for a, b in lines])
    keep_h = min_height_frac * np.median(heights)
    # Thin bands are usually dots that sit just above/below a line: merge them
    merged = []
    for a, b in lines:
        if b - a < keep_h and merged:
            merged[-1] = (merged[-1][0], b)
        else:
            merged.append((a, b))
    return merged


def group_words(glyphs, gap_factor=2.2):
    """Split a right-to-left list of glyphs into words using gap statistics."""
    if len(glyphs) < 2:
        return [glyphs] if glyphs else []
    gaps = [max(0, glyphs[i].x - (glyphs[i + 1].x + glyphs[i + 1].w)) for i in range(len(glyphs) - 1)]
    med_h = np.median([g.h for g in glyphs])
    thresh = max(gap_factor * np.median(gaps), 0.6 * med_h)
    words, cur = [], [glyphs[0]]
    for gap, g in zip(gaps, glyphs[1:]):
        if gap > thresh:
            words.append(cur)
            cur = []
        cur.append(g)
    words.append(cur)
    return words


def segment_page(ink, split_connected=False):
    """Page -> lines -> words -> glyphs. Coordinates are page coordinates."""
    page = []
    for y0, y1 in segment_lines(ink):
        line_ink = ink[y0:y1]
        glyphs = segment_word(line_ink, split_connected=split_connected)
        for g in glyphs:
            g.y += y0
        page.append(group_words(glyphs))
    return page
