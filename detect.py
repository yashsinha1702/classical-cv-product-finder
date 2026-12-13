#!/usr/bin/env python3
"""
Find every instance of a new product on a fixed camera, from one example photo.
Classical computer vision only: no training, no learned weights.

SETUP, once per camera
  * an empty frame of the line
  * a reference photo with one example of each product, and a box around each example
  From each example the code takes a colour fingerprint (a hue/saturation histogram), its
  size on screen, and how light falls on it (its "dome score"). From the empty frame it
  takes the look of the neutral surfaces (for the colour lock) and the background (for the
  gate). Nothing is trained: this takes milliseconds.

EVERY FRAME
  1 COLOUR LOCK  the grey belt and rails act as a colour chart: per-channel gains bring
                 them back to their setup look, which cancels white-balance drift and
                 coloured light
  2 SEARCH       the empty frame is first shifted onto the scene (phase correlation), so a
                 camera nudged by a few pixels does not make the background look new. Only
                 pixels that changed against it may count, so props that never move drop out
                 (darker but the same colour counts as shadow). Each remaining pixel is scored
                 by how common its colour is in a product fingerprint (back-projection), then
                 thresholded and cleaned up
  3 SPLIT        Hough voting: the visible arcs of each object's outline vote for its
                 centre. The radius range comes from the frame itself: lone round blobs give
                 the object size per image row. Leftover blobs bigger than two objects are
                 piles and are cut at their bright-dome peaks; smaller ones at their necks
  4 DESCRIBE     each region gets its own colour fingerprint, its area, and its dome score:
                 does it get darker from the middle to the rim, like a lit ball?
  5 DECIDE       nearest fingerprint by Bhattacharyya distance. With several examples of a
                 product, each example is a look of its own: the region is compared with
                 every example and with their sum, and the closest counts. Accepted only if
                 close enough, of a plausible size, and on a blob at least 80% as dome-lit as
                 the example (the least dome-lit one, if a product has several). Everything
                 else is reported as "unknown", never force-labelled. A label is marked as a
                 close call ("apple or pomegranate?") when a second product is within 0.10.
                 A small rejected piece that touches an accepted region (a sliver, a stem)
                 joins it
  6 COLOUR CHECK the split works on outlines, so an object with neighbours on every side has
                 none of its own and is shared out among them. If the neighbours are of
                 another colour family (products that colour can tell apart), an
                 object-sized piece of the other family inside their regions is cut out and
                 judged on its own; it stays only if it passes as a product

Usage
  python detect.py --image frame.jpg --empty empty.jpg \\
      --ref apple=reference.jpg:x,y,w,h --ref orange=reference.jpg:x,y,w,h \\
      --out result.jpg --stages stages.jpg --json result.json

  * More than one example of a product: repeat --ref with the same name.
  * --ref name=crop.jpg also works (a ready-made crop), but then the colour lock cannot be
    applied to that example.
  * Without --empty the colour lock and the gate are off.
  * --split neck --no-dome --no-lock --no-gate gives version 1.
  * --texture also rejects regions whose fine texture differs from the example's (a glove,
    a cloth of the product's colour); use it when the examples come from the same camera.
  * --loose adds a ratio test: a colour distance up to 0.60 is accepted when that product is
    clearly the closest. With --texture it finds more fruit and fewer false hits on the
    Blender frames.
  * --blend-examples and --no-colour-check switch off the 13 Dec additions (one averaged
    fingerprint per product; no colour check on the split).
  * Timing: --repeat 50 prints the median time per frame.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import dataclass, field, replace

import cv2
import numpy as np


# --------------------------------------------------------------------------------------
# Settings. Sizes are in pixels for a 960-wide frame and scale with the working width.
# --------------------------------------------------------------------------------------
@dataclass
class Config:
    work_width: int = 960        # frames are resized to this width (CCTV-like and cheap)
    blur: int = 5                # light blur: hides sensor noise and JPEG blocks
    h_bins: int = 36             # hue resolution (10 degrees per bin)
    s_bins: int = 8              # saturation resolution
    s_min: int = 50              # below this a pixel is grey/white: its hue is noise
    v_min: int = 40              # below this a pixel is nearly black: its hue is noise
    hist_floor: float = 0.02     # fingerprint colours rarer than 2% of the top colour = noise
    vote_blur: int = 9           # neighbouring pixels vote together (smooths the map)
    vote_thresh: int = 50        # 0..255, a pixel is "product-like" above this
    open_k: int = 5              # remove specks smaller than this
    close_k: int = 3             # close gaps smaller than this
    hole_ratio: float = 0.45     # a hole can be glare only if it is small next to the blob
    min_area_frac: float = 4e-4  # blobs below this fraction of the frame are noise
    split: str = "hough"         # hough (final), disks (explaining away), neck (version 1)
    peak_win: int = 7            # neck split: window for finding centres in the distance map
    neck_ratio: float = 0.85     # neck split: two centres are ONE object unless the blob
                                 # narrows to under 85% of the smaller centre's radius
    disk_cov: float = 0.80       # disk split: a disk must sit mostly on product
    disk_new: float = 0.30       # disk split: ...and explain this share of new pixels
    match_thresh: float = 0.50   # max Bhattacharyya distance for a match (0 = identical)
    match_loose: float = 0.0     # if above match_thresh: also accept up to this distance when the
    match_ratio: float = 0.7     # ...closest product is clearly closer than the next (ratio test)
    match_looks: str = "both"    # several examples of a product: "blend" = one fingerprint, their sum;
                                 # "each" = the closest single example; "both" = the closer of the two
    close_call: float = 0.10     # a label is marked "?" when another product is within this distance
    colour_cut: float = 0.5      # an object-sized piece of another colour family inside a region is cut
                                 # out and judged on its own; the piece must be at least this share of
                                 # the example's area (0 = off)
    size_check: bool = True      # the product's size on screen is known from the reference,
    size_lo: float = 0.25        # so an accepted object must be between 0.25x and 4x the
    size_hi: float = 4.0         # reference crop's area (covers near and far rows)
    use_lock: bool = True        # colour lock (needs an empty frame from setup)
    use_gate: bool = True        # empty-frame gate (needs an empty frame)
    use_dome: bool = True        # dome check
    align_empty: bool = True     # shift the empty frame onto the scene first (camera shake)
    shape_check: bool = False    # reject a region much longer than it is wide, unless the example is too
    elong_max: float = 2.2       # ...longest/shortest axis allowed (or 1.6x the example's own)
    texture_check: bool = False  # reject a region whose fine texture differs from the example's
    texture_max: float = 0.18    # ...max distance between texture histograms (0 = identical)
    pile_split: float = 2.0      # leftovers bigger than this many objects are cut at bright-dome peaks (0 = off)
    dome_per_piece: int = 0      # blobs with at least this many pieces judge the dome per piece (0 = off)
    bg_weight: bool = False      # no empty frame: colours common around the example count less in the search
    dome_ref: str = "min"        # with several examples of a product, the dome bar comes from the least
                                 # dome-lit one ("mean" = their average, the rule until 12 Dec)
    absorb: bool = True          # a small rejected piece touching an accepted region joins it
    dome_keep: float = 0.80      # a blob must be at least 80% as dome-lit as the reference
    ignore: tuple | None = None  # x, y, w, h of an on-screen timestamp to ignore, if any


@dataclass
class Detection:
    label: str                   # product name, or "unknown"
    score: float                 # 1 - distance to the closest fingerprint
    bbox: tuple                  # x, y, w, h (working-resolution pixels)
    center: tuple
    area: float
    roundness: float             # 1.0 = perfect circle
    solidity: float              # area / convex hull area
    distances: dict              # distance to every enrolled product
    reason: str = ""             # why it was rejected, if it was
    close_to: str = ""           # another product almost as close as the label: a close call
    dome: float | None = None    # dome score, when the dome check ran
    elong: float | None = None   # longest/shortest axis, when the shape check ran
    texture: float | None = None # texture distance to the example, when the texture check ran
    contour: np.ndarray = field(default=None, repr=False)

    def to_json(self):
        return dict(label=self.label, score=round(self.score, 3), bbox=[int(v) for v in self.bbox],
                    center=[round(float(v), 1) for v in self.center], area=round(self.area),
                    roundness=round(self.roundness, 3), solidity=round(self.solidity, 3),
                    dome=None if self.dome is None else round(self.dome, 3),
                    distances={k: round(v, 3) for k, v in self.distances.items()},
                    close_to=self.close_to if self.label != "unknown" else "", reason=self.reason)


def _ellipse(k):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))


def _disk_kernel(r):
    k = int(math.ceil(r))
    yy, xx = np.mgrid[-k:k + 1, -k:k + 1]
    return ((xx * xx + yy * yy) <= r * r).astype(np.float32)


def _blank(mask, box):
    if box:
        x, y, w, h = box
        mask[y:y + h, x:x + w] = 0
    return mask


# --------------------------------------------------------------------------------------
# Building blocks
# --------------------------------------------------------------------------------------
class ColourLock:
    """The belt as a colour checker. At setup, remember how the neutral surfaces (belt,
    rails, shelf) look in the empty frame. For a new frame, find the per-channel gains that
    bring those surfaces back to that look, and apply them."""

    def __init__(self, setup_empty, ignore=None, step=1):
        hsv = cv2.cvtColor(setup_empty, cv2.COLOR_BGR2HSV)
        neutral = _blank(cv2.inRange(hsv, (0, 0, 25), (180, 70, 225)), ignore)
        neutral = cv2.erode(neutral, np.ones((5, 5), np.uint8))
        # step=2 samples every 2nd pixel each way: 4x cheaper (8.7 to 2.5 ms), but the gains move
        # by about 0.03%, which changed a few borderline regions on the Blender frames, so the
        # default stays exact
        self.step = step
        self.ref = np.ascontiguousarray(setup_empty[::step, ::step])
        self.neutral = np.ascontiguousarray(neutral[::step, ::step])
        self.need = 500 // (step * step)

    def gains(self, frame):
        small = np.ascontiguousarray(frame[::self.step, ::self.step])
        if small.shape[:2] != self.neutral.shape:
            return np.ones(3, np.float32)
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        ok = cv2.bitwise_and(self.neutral, cv2.inRange(hsv, (0, 0, 15), (180, 130, 240)))
        idx = ok > 0
        if idx.sum() < self.need:
            return np.ones(3, np.float32)
        f = small[idx].astype(np.float32) + 2.0
        e = self.ref[idx].astype(np.float32) + 2.0
        return np.median(e / f, axis=0).astype(np.float32)

    def apply(self, frame):
        return cv2.transform(frame, np.diag(self.gains(frame)))


def empty_lab(empty):
    """The empty frame as the gate compares it: lightly blurred, in Lab."""
    return cv2.cvtColor(cv2.GaussianBlur(empty, (5, 5), 0), cv2.COLOR_BGR2LAB).astype(np.float32)


def foreground(frame, empty, ignore=None, chroma_t=9.0, light_t=28.0, e=None):
    """Pixels that differ from the empty frame, in Lab colour. Darker with little colour
    change is shadow, not object. Taken on raw frames: brightening a dim frame would also
    brighten its noise. `e` is empty_lab(empty), when the caller already has it."""
    f = cv2.cvtColor(cv2.GaussianBlur(frame, (5, 5), 0), cv2.COLOR_BGR2LAB).astype(np.float32)
    if e is None:
        e = empty_lab(empty)
    d = f - e
    chroma = cv2.magnitude(np.ascontiguousarray(d[..., 1]), np.ascontiguousarray(d[..., 2]))
    dl = d[..., 0]
    fg = (chroma > chroma_t) | (dl > light_t) | ((dl < -light_t) & (chroma > 0.6 * chroma_t))
    m = _blank(fg.astype(np.uint8) * 255, ignore)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, _ellipse(3))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, _ellipse(5))
    return cv2.dilate(m, _ellipse(5))


def align_to(moving, fixed, max_shift=16.0, min_response=0.05):
    """Shift `moving` (an empty frame) so it lines up with `fixed` (the current frame).
    A propped phone or a vibrating mount moves the view by a few pixels, and every edge of
    the background would then look 'new'. Phase correlation finds the shift from the whole
    background at once; objects that are new in `fixed` cover too little to fool it.
    Shift only: a rotation refinement (ECC) was tried and dropped, because on dim, noisy
    frames it reported motion of up to 3 px where the camera had not moved at all.
    Returns the aligned frame and the (dx, dy) applied; no shift if the estimate is weak."""
    g0 = cv2.resize(cv2.cvtColor(moving, cv2.COLOR_BGR2GRAY), None, fx=0.5, fy=0.5,
                    interpolation=cv2.INTER_AREA).astype(np.float32)
    g1 = cv2.resize(cv2.cvtColor(fixed, cv2.COLOR_BGR2GRAY), None, fx=0.5, fy=0.5,
                    interpolation=cv2.INTER_AREA).astype(np.float32)
    win = cv2.createHanningWindow((g0.shape[1], g0.shape[0]), cv2.CV_32F)
    (dx, dy), resp = cv2.phaseCorrelate(g0, g1, win)
    dx, dy = 2.0 * dx, 2.0 * dy
    if resp < min_response or math.hypot(dx, dy) < 0.5 or math.hypot(dx, dy) > max_shift:
        return moving, (0.0, 0.0)
    m = np.float32([[1, 0, dx], [0, 1, dy]])
    out = cv2.warpAffine(moving, m, (moving.shape[1], moving.shape[0]), flags=cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REPLICATE)
    return out, (float(dx), float(dy))


def lbp_hist(value, region):
    """Fine texture: uniform local binary patterns (8 neighbours, radius 1) of a grey image
    inside `region`, as a 10-bin histogram that sums to 1. Codes 0-8 count bright
    neighbours along one unbroken arc (edges, spots, flat patches); 9 is everything else."""
    g = cv2.copyMakeBorder(value, 1, 1, 1, 1, cv2.BORDER_REPLICATE).astype(np.int16)
    c = g[1:-1, 1:-1]
    nb = (g[:-2, :-2], g[:-2, 1:-1], g[:-2, 2:], g[1:-1, 2:], g[2:, 2:], g[2:, 1:-1], g[2:, :-2], g[1:-1, :-2])
    bits = np.stack([n >= c for n in nb]).astype(np.uint8)
    ones = bits.sum(0)
    turns = (bits != np.roll(bits, 1, axis=0)).sum(0)
    code = np.where(turns <= 2, ones, 9)
    h = np.bincount(code[region > 0].ravel(), minlength=10).astype(np.float64)
    return h / max(1.0, h.sum())


def elongation(mask):
    """Longest over shortest axis of a region (1 = round or square, 3 = three times as long)."""
    m = cv2.moments(mask, binaryImage=True)
    if m["m00"] < 5:
        return 1.0
    a, b, c = m["mu20"] / m["m00"], m["mu11"] / m["m00"], m["mu02"] / m["m00"]
    root = math.sqrt(max(0.0, ((a - c) / 2) ** 2 + b * b))
    hi, lo = (a + c) / 2 + root, (a + c) / 2 - root
    return float(math.sqrt(hi / max(lo, 1e-6)))


def dome_score(value, region, centre):
    """How much a region is lit like a dome: correlation between brightness and closeness to
    the centre. A lit ball is brightest near its middle and darkens toward its rim; a flat
    glove, a ring or a printed label is not."""
    ys, xs = np.nonzero(region)
    if len(xs) < 20:
        return 0.0
    v = value[ys, xs].astype(np.float32)
    if v.std() < 1.0:
        return 0.0
    rr = np.hypot(xs - centre[0], ys - centre[1]).astype(np.float32)
    return float(np.corrcoef(v, -rr)[0, 1])


def easy_blob_scale(mask, min_area, fallback_r, extra=()):
    """Object radius as a straight line in the image row, fitted on blobs that look like one
    round object each, plus `extra` (row, radius) samples: the examples given at setup, which
    the same fixed camera saw. A fixed, tilted camera sees nearer rows bigger."""
    n, cc, stats, cent = cv2.connectedComponentsWithStats(mask, connectivity=8)
    ys, rs = [], []
    for i in range(1, n):
        x, y, w, h, a = stats[i]
        if a < min_area:
            continue
        sub = (cc[y:y + h, x:x + w] == i).astype(np.uint8)
        cnts, _ = cv2.findContours(sub, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cnt = max(cnts, key=cv2.contourArea)
        area = cv2.contourArea(cnt)
        per = cv2.arcLength(cnt, True)
        hull = cv2.contourArea(cv2.convexHull(cnt)) + 1e-6
        if per > 0 and 4 * math.pi * area / per ** 2 >= 0.80 and area / hull >= 0.95:
            ys.append(cent[i][1])
            rs.append(math.sqrt(a / math.pi))
    for y, r in extra:
        ys.append(y)
        rs.append(r)
    ys, rs = np.array(ys), np.array(rs)
    if len(rs) >= 4:
        b, a = np.polyfit(ys, rs, 1)
        keep = np.abs(rs - (a + b * ys)) <= 0.2 * rs
        if keep.sum() >= 3:
            b, a = np.polyfit(ys[keep], rs[keep], 1)
        b = float(np.clip(b, 0.0, 0.08))
        a = float(np.median(rs - b * ys))
        return (lambda y: max(3.0, a + b * y)), dict(n=int(len(rs)), a=a, b=b)
    if len(rs):
        r = float(np.median(rs))
        return (lambda y: r), dict(n=int(len(rs)), a=r, b=0.0)
    return (lambda y: fallback_r), dict(n=0, a=fallback_r, b=0.0)


# --------------------------------------------------------------------------------------
# The finder
# --------------------------------------------------------------------------------------
class ProductFinder:
    def __init__(self, cfg: Config | None = None, setup_empty=None):
        self.cfg = cfg or Config()
        self.lock = None
        if self.cfg.use_lock and setup_empty is not None:
            self.lock = ColourLock(self._resize(setup_empty), self.cfg.ignore)
        self._raw = {}           # name -> raw histogram (pixel counts), summed over examples
        self._each = {}          # name -> fingerprint of each example on its own
        self._families = []      # groups of products that colour cannot tell apart (for the colour check)
        self._family_of = {}
        self._areas = {}         # name -> on-screen area of each example crop
        self._ref_dome = {}      # name -> dome score of each example
        self._ref_lbp = {}       # name -> texture histogram of each example
        self._ref_elong = {}     # name -> elongation of each example
        self._ring = {}          # name -> colours seen around the example boxes (no-empty-frame search)
        self._bp_bw = []
        self._scale_samples = [] # (row, radius) of each example placed by box: size calibration
        self.names = []
        self._bp = []            # per product: histogram scaled 0..255 for back-projection
        self._fp = []            # per product: fingerprint (sums to 1) for matching
        self._gate = None
        self._centre_of = {}
        self.scale_info = None
        self._grey = None
        self._empty_cache = None

    # ------------------------------------------------------------------ shared helpers
    def _resize(self, img):
        sc = self.cfg.work_width / img.shape[1]
        return cv2.resize(img, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA) if sc < 1 else img

    def _prep(self, bgr):
        """Light blur, convert to HSV, and mark the pixels whose hue can be trusted (and, when
        the gate is on, that are new against the empty frame)."""
        c = self.cfg
        if c.blur > 1:
            bgr = cv2.GaussianBlur(bgr, (c.blur, c.blur), 0)
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        valid = cv2.inRange(hsv, (0, c.s_min, c.v_min), (180, 255, 255))
        if self._gate is not None and self._gate.shape == valid.shape:
            valid = cv2.bitwise_and(valid, self._gate)
        return bgr, hsv, valid

    def _hist(self, hsv, mask):
        """2-D hue/saturation histogram. Brightness (V) is left out on purpose so that
        shadows and lighting changes matter less."""
        c = self.cfg
        h = cv2.calcHist([np.ascontiguousarray(hsv)], [0, 1], np.ascontiguousarray(mask),
                         [c.h_bins, c.s_bins], [0, 180, 0, 256])
        # Smooth slightly so a small colour shift between two photos still overlaps.
        # Hue is a circle (red sits at both ends), so wrap around before blurring.
        h = np.vstack([h[-1:], h, h[:1]])
        return cv2.GaussianBlur(h, (3, 3), 0)[1:-1]

    # --------------------------------------------------------------------------- ENROLL
    def enroll(self, name, crop_bgr):
        """Add one example crop of a product. Only the central ellipse is used, so
        background in the corners of the crop does not leak into the fingerprint."""
        _, hsv, valid = self._prep(crop_bgr)
        h, w = valid.shape
        ell = np.zeros((h, w), np.uint8)
        cv2.ellipse(ell, (w // 2, h // 2), (int(w * 0.45), int(h * 0.45)), 0, 0, 360, 255, -1)
        inside = cv2.bitwise_and(valid, ell)
        hist = self._hist(hsv, inside)
        if hist.sum() < 50:
            raise ValueError(f"example of '{name}' has almost no coloured pixels")
        self._raw[name] = self._raw.get(name, 0) + hist
        self._each.setdefault(name, []).append((hist / hist.sum()).astype(np.float32))
        self._areas.setdefault(name, []).append(np.pi / 4 * w * h)
        self._ref_dome.setdefault(name, []).append(
            dome_score(cv2.extractChannel(hsv, 2), inside > 0, (w / 2, h / 2)))
        grey = cv2.cvtColor(cv2.GaussianBlur(crop_bgr, (5, 5), 0), cv2.COLOR_BGR2GRAY)
        self._ref_lbp.setdefault(name, []).append(lbp_hist(grey, ell))
        self._ref_elong.setdefault(name, []).append(elongation(inside))
        self.names = list(self._raw)
        self._rebuild()

    def separation(self):
        """How far apart the enrolled products are, pair by pair: the setup-time check of
        whether a new product can be told from the ones already known. `colour` is the same
        distance the decide step uses (0 = identical fingerprints, 1 = nothing shared). A
        region is accepted within match_thresh of a product, so two products closer than
        that will be mixed up. `size_ratio` (second over first, width of the example boxes)
        only means something when the examples sit at the same distance from the camera."""
        out = []
        for i, a in enumerate(self.names):
            for j in range(i + 1, len(self.names)):
                b = self.names[j]
                # the same candidates the decide step compares a region with: every example on
                # its own (numbered from 1) and all of a product's examples together (0)
                la, lb = self._looks(a, self._fp[i]), self._looks(b, self._fp[j])
                colour, ka, kb = min((float(cv2.compareHist(fa, fb, cv2.HISTCMP_BHATTACHARYYA)), ka, kb)
                                     for ka, fa in la for kb, fb in lb)
                # from the example boxes as drawn: across, not area (1.2 = a fifth wider)
                size = float(math.sqrt(np.mean(self._areas[b]) / np.mean(self._areas[a])))
                ta, tb = np.mean(self._ref_lbp[a], axis=0), np.mean(self._ref_lbp[b], axis=0)
                texture = float(math.sqrt(max(0.0, 1.0 - float(np.sum(np.sqrt(ta * tb))))))
                verdict = ("well apart" if colour >= 0.70 else
                           "fairly close: some mix-ups possible" if colour >= self.cfg.match_thresh else
                           "close: expect mix-ups")
                out.append(dict(a=a, b=b, colour=colour, size_ratio=size, texture=texture, verdict=verdict,
                                closest=(ka, kb)))
        return out

    def _looks(self, name, blend):
        """The fingerprints a region is compared with for one product, as (number, fingerprint):
        0 is all its examples together, 1.. are the examples on their own."""
        mode = self.cfg.match_looks
        looks = [] if mode == "each" else [(0, blend)]
        if mode == "each" or (mode == "both" and len(self._each[name]) > 1):
            looks += [(k + 1, fp) for k, fp in enumerate(self._each[name])]
        return looks

    def separation_report(self):
        """The same as text, one line per pair, for the setup log."""
        lines = []
        if self.cfg.use_dome and self._ref_dome:
            bits = []
            for n in self.names:
                ref = self._ref_dome.get(n, [])
                if ref:
                    bar = self.cfg.dome_keep * max(0.0, float(min(ref) if self.cfg.dome_ref == "min" else np.mean(ref)))
                    bits.append(f"{n} x{len(ref)} (dome {', '.join(f'{v:.2f}' for v in ref)}; a region needs {bar:.2f})")
            lines.append("examples: " + "; ".join(bits))
        pairs = self.separation()
        if not pairs:
            return lines
        lines.append(f"products pair by pair (colour distance: 0 = same, 1 = nothing shared; "
                     f"a match needs {self.cfg.match_thresh:.2f} or less):")
        for p in pairs:
            ka, kb = p["closest"]
            which = ""
            if ka or kb:                                    # single examples, not the sums, are the closest pair
                which = (f"; closest looks: {p['a']} {'example ' + str(ka) if ka else 'all together'}"
                         f" and {p['b']} {'example ' + str(kb) if kb else 'all together'}")
            lines.append(f"  {p['a']} vs {p['b']}: colour {p['colour']:.2f}, {p['verdict']}"
                         f"  (texture {p['texture']:.2f}; {p['b']} box is {p['size_ratio']:.2f}x as wide as {p['a']}{which})")
        return lines

    def _colour_families(self):
        """Products that colour cannot tell apart (closer than the match threshold) form one
        family; the colour check on the split only trusts boundaries between families."""
        fam = list(range(len(self.names)))
        for p in self.separation():
            if p["colour"] < self.cfg.match_thresh:
                a, b = fam[self.names.index(p["a"])], fam[self.names.index(p["b"])]
                fam = [a if f == b else f for f in fam]
        ids = sorted(set(fam))
        self._family_of = {n: ids.index(f) for n, f in zip(self.names, fam)}
        return [[i for i, f in enumerate(fam) if f == k] for k in ids]

    def _rebuild(self):
        self._bp, self._fp, self._bp_bw = [], [], []
        for n in self.names:
            raw = self._raw[n]
            rel = raw / raw.max()
            rel[rel < self.cfg.hist_floor] = 0
            # square root: less common colours of the product (an apple's yellow
            # streaks) still count, instead of only its single most common colour
            self._bp.append((np.sqrt(rel) * 255).astype(np.float32))
            self._fp.append((raw / raw.sum()).astype(np.float32))
            # without an empty frame: a colour seen as much around the example as on it is
            # probably background (a wooden board, leaves), so it counts less. Weight = share
            # of that colour that sits on the example: on-example / (on-example + around).
            ring = self._ring.get(n)
            if ring is not None and ring.sum() > 0:
                on, around = raw / raw.sum(), ring / ring.sum()
                w = on / (on + around + 1e-9)
                self._bp_bw.append((np.sqrt(rel * w) * 255).astype(np.float32))
            else:
                self._bp_bw.append(self._bp[-1])
        self._families = self._colour_families() if self.cfg.colour_cut > 0 and len(self.names) > 1 else []

    def enroll_from(self, name, photo_bgr, box):
        """Add an example from a box (x, y, w, h, in the photo's own pixels) in a setup photo
        taken by the same camera. The colour lock is applied to the photo first."""
        sc = min(1.0, self.cfg.work_width / photo_bgr.shape[1])
        img = self._resize(photo_bgr)
        if self.lock is not None:
            img = self.lock.apply(img)
        x, y, w, h = (int(round(v * sc)) for v in box)
        crop = img[max(0, y):y + h, max(0, x):x + w]
        self.enroll(name, crop)
        # the same fixed camera saw this example: its row and size calibrate the scale
        _, _, valid = self._prep(crop)
        ell = np.zeros(valid.shape, np.uint8)
        cv2.ellipse(ell, (valid.shape[1] // 2, valid.shape[0] // 2),
                    (int(valid.shape[1] * 0.5), int(valid.shape[0] * 0.5)), 0, 0, 360, 255, -1)
        area = float(cv2.countNonZero(cv2.bitwise_and(valid, ell)))
        if area > 20:
            self._scale_samples.append((y + h / 2.0, math.sqrt(area / math.pi)))
        # the colours around the box, out to half its size again on each side
        _, hsv_all, valid_all = self._prep(img)
        m = int(round(0.5 * max(w, h)))
        ring = np.zeros(valid_all.shape, np.uint8)
        ring[max(0, y - m):y + h + m, max(0, x - m):x + w + m] = 255
        ring[max(0, y):y + h, max(0, x):x + w] = 0
        self._ring[name] = self._ring.get(name, 0) + self._hist(hsv_all, cv2.bitwise_and(ring, valid_all))
        self._rebuild()

    # ----------------------------------------------------------------------------- FIND
    def find(self, frame_bgr, empty=None, debug=False):
        """Return (detections, info). `empty` is an empty frame of the same camera; without
        it the gate is off. info holds the working frame, timings and, if debug=True, the
        images of every stage."""
        if not self.names:
            raise RuntimeError("enroll at least one product first")
        c = self.cfg
        t = [time.perf_counter()]
        frame = self._resize(frame_bgr)
        H, W = frame.shape[:2]
        u = W / 960.0

        def odd(v):
            return max(3, int(round(v * u)) | 1)

        self._gate = None
        shift = (0.0, 0.0)
        if c.use_gate and empty is not None:
            empty = self._resize(empty)
            if c.align_empty:
                empty, shift = align_to(empty, frame)
            # the same empty frame usually comes back frame after frame: convert it once
            if self._empty_cache is None or not np.array_equal(self._empty_cache[0], empty):
                self._empty_cache = (empty.copy(), empty_lab(empty))
            self._gate = foreground(frame, empty, c.ignore, e=self._empty_cache[1])     # raw frames
        work = self.lock.apply(frame) if self.lock is not None else frame
        # texture is read on the raw frame: the colour lock's gains would only add noise
        self._grey = (cv2.cvtColor(cv2.GaussianBlur(frame, (5, 5), 0), cv2.COLOR_BGR2GRAY)
                      if c.texture_check else None)
        self._centre_of = {}
        try:
            _, hsv, valid = self._prep(work)
            t.append(time.perf_counter())

            # ---- SEARCH: which pixels look like ANY enrolled product? ----
            like = np.zeros((H, W), np.uint8)
            per_product = []
            for bp in (self._bp_bw if c.bg_weight and self._gate is None else self._bp):
                per_product.append(cv2.calcBackProject([hsv], [0, 1], bp, [0, 180, 0, 256], 1))
                like = cv2.max(like, per_product[-1])
            like = cv2.bitwise_and(like, valid)                  # untrusted or old pixels never vote
            like = cv2.GaussianBlur(like, (odd(c.vote_blur), odd(c.vote_blur)), 0)
            mask = cv2.threshold(like, c.vote_thresh, 255, cv2.THRESH_BINARY)[1]
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, _ellipse(odd(c.open_k)))
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, _ellipse(odd(c.close_k)))
            mask = self._fill_holes(mask, cv2.extractChannel(hsv, 2), c.min_area_frac * H * W)
            t.append(time.perf_counter())

            # ---- SPLIT: one region per object, even when objects touch ----
            self._last_mask = mask
            self._value = cv2.extractChannel(hsv, 2)
            regions, centres, dist = self._split(mask, u)
            t.append(time.perf_counter())

            # ---- DESCRIBE + DECIDE ----
            described = [self._describe_and_decide(r, off, hsv, valid) for r, off in regions]
            dets = [replace(d) for d in described]              # the checks below change labels in place
            self._size_check(dets)
            self._dome_check(dets)
            if c.colour_cut > 0 and len(self._families) > 1:
                for piece, box in self._other_colour_pieces(regions, dets, per_product, hsv, valid, mask, odd(c.vote_blur)):
                    trial, made = self._cut_out(regions, piece, box)
                    after = None
                    if trial is not None:
                        # only the regions the cut touched, and the piece, are described again
                        fresh = [described[k] if k < len(regions) and r is regions[k][0]
                                 else self._describe_and_decide(r, off, hsv, valid) for k, (r, off) in enumerate(trial)]
                        after = [replace(d) for d in fresh]
                        self._size_check(after)
                        self._dome_check(after)
                    # do no harm: the piece must pass, and so must every region that passed before
                    if after is not None and after[-1].label != "unknown" and all(
                            a.label != "unknown" for d, a in zip(dets, after) if d.label != "unknown"):
                        regions, dets, described = trial, after, fresh
                    else:
                        for r in made:
                            self._centre_of.pop(id(r), None)
            dets = self._absorb_fragments(dets, mask.shape)
            dets.sort(key=lambda d: (d.label == "unknown", d.center[1], d.center[0]))
            t.append(time.perf_counter())
        finally:
            self._gate = None

        ms = dict(prepare=(t[1] - t[0]) * 1e3, search=(t[2] - t[1]) * 1e3,
                  split=(t[3] - t[2]) * 1e3, decide=(t[4] - t[3]) * 1e3, total=(t[4] - t[0]) * 1e3)
        info = dict(frame=frame, ms=ms, scale=min(1.0, c.work_width / frame_bgr.shape[1]), shift=shift)
        if debug:
            reg = np.zeros((H, W), np.int32)
            for i, (r, (ox, oy)) in enumerate(regions):
                reg[oy:oy + r.shape[0], ox:ox + r.shape[1]][r] = i + 1
            info.update(locked=work, like=like, mask=mask, dist=dist, centres=centres, regions=reg)
        return dets, info

    def _fill_holes(self, mask, value, min_area):
        """Close holes that belong to an object, keep holes that are gaps between objects.
        A hole is filled only if it is small next to the blob's thickness AND brighter
        than the blob itself. Glare and white labels are bright. The gap between touching
        objects is in shadow, so it stays open, and that keeps the 'neck' between the
        objects visible for the split step."""
        cnts, hier = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        if hier is None:
            return mask
        holes = [i for i in range(len(cnts)) if hier[0][i][3] != -1]
        if not holes:
            return mask
        out = mask.copy()
        solid = mask.copy()                                              # blobs with every hole closed,
        cv2.drawContours(solid, [cnts[i] for i in holes], -1, 255, -1)   # only to measure thickness
        dist = cv2.distanceTransform(solid, cv2.DIST_L2, 3)
        blob_info = {}      # per blob, worked out once: its thickness and its own brightness
        for i in holes:
            p = int(hier[0][i][3])                                       # the blob around the hole
            if p not in blob_info:
                x, y, w, h = cv2.boundingRect(cnts[p])
                roi = np.s_[y:y + h, x:x + w]
                blob_info[p] = (dist[roi].max(), cv2.mean(value[roi], mask=mask[roi])[0])   # same types as before
            thick, blob_v = blob_info[p]
            hole_area = cv2.contourArea(cnts[i])
            if np.sqrt(hole_area / np.pi) > self.cfg.hole_ratio * thick:
                continue                                                 # too big to be glare
            x, y, w, h = cv2.boundingRect(cnts[i])                       # the hole's own box only
            roi = np.s_[y:y + h, x:x + w]
            hole = np.zeros((h, w), np.uint8)
            cv2.drawContours(hole, cnts, i, 255, -1, offset=(-x, -y))
            hole = cv2.bitwise_and(hole, cv2.bitwise_not(mask[roi]))
            pinhole = hole_area <= 0.1 * min_area
            if pinhole or cv2.mean(value[roi], mask=hole)[0] > blob_v:
                cv2.drawContours(out, cnts, i, 255, -1)
        return out

    # ---------------------------------------------------------------------------- SPLIT
    def _split(self, mask, u):
        if self.cfg.split == "hough":
            return self._split_hough(mask)
        if self.cfg.split == "disks":
            return self._split_disks(mask)
        return self._split_neck(mask, u)

    def _fallback_r(self):
        if self._areas:
            area = float(np.mean([np.mean(v) for v in self._areas.values()]))
            return math.sqrt(area / math.pi) / 1.24          # example crops carry a margin
        return 15.0

    def _split_hough(self, mask):
        """Circle centres by Hough voting on the edges of the product mask. Each circle
        claims the product pixels inside it; blobs no circle explains are kept whole."""
        H, W = mask.shape
        min_area = self.cfg.min_area_frac * H * W
        scale, self.scale_info = easy_blob_scale(mask, min_area, self._fallback_r(), self._scale_samples)
        rows = np.nonzero(mask.any(axis=1))[0]
        if len(rows) == 0:
            return [], [], np.zeros(mask.shape, np.float32)
        r_lo, r_hi = scale(float(rows.min())), scale(float(rows.max()))
        src = cv2.GaussianBlur(mask, (0, 0), 1.5)
        circles = cv2.HoughCircles(src, cv2.HOUGH_GRADIENT, dp=1.0, minDist=max(4.0, 1.1 * r_lo),
                                   param1=120, param2=max(6.0, 0.45 * r_lo),
                                   minRadius=max(2, int(0.75 * r_lo)), maxRadius=int(1.3 * r_hi) + 1)
        regions, centres = [], []
        taken = np.zeros(mask.shape, bool)
        yy, xx = np.mgrid[0:H, 0:W]
        if circles is not None:
            for cx, cy, rr in circles[0]:
                rp = scale(cy)
                if not (0.7 * rp <= rr <= 1.35 * rp):
                    continue
                x0, y0 = int(max(0, cx - rr - 2)), int(max(0, cy - rr - 2))
                x1, y1 = int(min(W, cx + rr + 3)), int(min(H, cy + rr + 3))
                sub = ((xx[y0:y1, x0:x1] - cx) ** 2 + (yy[y0:y1, x0:x1] - cy) ** 2 <= rr * rr)
                claimed = sub & (mask[y0:y1, x0:x1] > 0) & ~taken[y0:y1, x0:x1]
                if claimed.sum() < 0.45 * math.pi * rr * rr:
                    continue
                taken[y0:y1, x0:x1] |= claimed
                regions.append((claimed, (x0, y0)))
                self._centre_of[id(claimed)] = (float(cx), float(cy))
                centres.append((int(cx), int(cy), float(rr), True))
        # blobs no circle explained (no clear arcs, or a size the scale did not expect) are
        # split by version 1's neck test instead of being kept whole
        rest = ((mask > 0) & ~taken).astype(np.uint8) * 255
        n, cc, stats, _ = cv2.connectedComponentsWithStats(rest, connectivity=8)
        keep = np.zeros_like(rest)
        for i in range(1, n):
            if stats[i][4] >= min_area:
                keep[cc == i] = 255
        if keep.any() and self.cfg.pile_split > 0:
            # what is left and is far bigger than one object is a pile the circles could not
            # read: cut it at the bright-dome peaks instead of at necks
            keep, piles, pile_centres = self._split_piles(keep, scale, min_area)
            regions += piles
            centres += pile_centres
        if keep.any():
            more, more_centres, _ = self._split_neck(keep, W / 960.0)
            regions += more
            centres += more_centres
        return regions, centres, cv2.distanceTransform(mask, cv2.DIST_L2, 5)

    def _split_piles(self, mask, scale, min_area):
        """Leftover blobs far bigger than one object are piles: their outline says nothing about
        where one object ends. Inside them, each lit object is a bright dome, so the centres are the
        peaks of a difference of Gaussians on brightness at the object's size; each pixel then
        goes to the nearest centre. Returns the mask without the piles, and the piles' pieces."""
        n, cc, stats, cent = cv2.connectedComponentsWithStats(mask, connectivity=8)
        rest = mask.copy()
        regions, centres = [], []
        H, W = mask.shape
        for i in range(1, n):
            x0, y0, w, h, a = stats[i]
            r = float(scale(cent[i][1]))
            if a < self.cfg.pile_split * math.pi * r * r:
                continue
            pad = int(2 * r) + 2
            xa, ya, xb, yb = max(0, x0 - pad), max(0, y0 - pad), min(W, x0 + w + pad), min(H, y0 + h + pad)
            blob = cc[ya:yb, xa:xb] == i
            v = self._value[ya:yb, xa:xb].astype(np.float32) * blob
            # work at a size where an object is about 8 px across its radius: wide blurs on a
            # full-size pile would cost far more than the rest of the frame
            f = min(1.0, 8.0 / r)
            vs = cv2.resize(v, None, fx=f, fy=f, interpolation=cv2.INTER_AREA) if f < 1 else v
            bs = (cv2.resize(blob.astype(np.uint8), (vs.shape[1], vs.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
                  if f < 1 else blob)
            rs = r * f
            dog = cv2.GaussianBlur(vs, (0, 0), 0.5 * rs) - cv2.GaussianBlur(vs, (0, 0), 1.0 * rs)
            win = max(3, int(1.6 * rs) | 1)
            peak = (dog >= cv2.dilate(dog, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (win, win)))) & bs & (dog > 2.0)
            k, lab, st, pc = cv2.connectedComponentsWithStats(peak.astype(np.uint8))
            peaks = []
            for j in range(1, k):
                px, py = int(round(pc[j][0] / f)), int(round(pc[j][1] / f))
                if 0 <= py < blob.shape[0] and 0 <= px < blob.shape[1] and blob[py, px]:
                    peaks.append((px + xa, py + ya, r))
            if len(peaks) < 2:
                continue                                  # leave it to the usual split
            rest[ya:yb, xa:xb][blob] = 0
            owner = self._nearest_centre(blob, peaks, list(range(len(peaks))), xa, ya)
            for g, (px, py, pr) in enumerate(peaks):
                part = (owner == g + 1) & blob
                if part.sum() >= min_area:
                    regions.append((part, (xa, ya)))
                    self._centre_of[id(part)] = (float(px), float(py))
                    centres.append((px, py, pr, True))
        return rest, regions, centres

    def _split_disks(self, mask):
        """Greedy explaining away. Inside each blob, object-sized disks are placed one at a
        time where they explain the most product pixels not yet explained. A disk may sit
        partly on objects already found, so a partly hidden fruit still counts."""
        c = self.cfg
        H, W = mask.shape
        min_area = c.min_area_frac * H * W
        scale, self.scale_info = easy_blob_scale(mask, min_area, self._fallback_r(), self._scale_samples)
        n, cc, stats, cent = cv2.connectedComponentsWithStats(mask, connectivity=8)
        regions, centres = [], []
        for i in range(1, n):
            x0, y0, w, h, a = stats[i]
            if a < min_area:
                continue
            r = float(scale(cent[i][1]))
            pad = int(2 * r) + 2
            xa, ya = max(0, x0 - pad), max(0, y0 - pad)
            xb, yb = min(W, x0 + w + pad), min(H, y0 + h + pad)
            P = (cc[ya:yb, xa:xb] == i).astype(np.float32)
            ks = _disk_kernel(max(2.0, 0.85 * r))
            ka = float(ks.sum())
            cov = cv2.filter2D(P, -1, ks, borderType=cv2.BORDER_CONSTANT) / ka
            depth = np.minimum(cv2.distanceTransform((P > 0).astype(np.uint8), cv2.DIST_L2, 5) / r, 1.0)
            yy, xx = np.mgrid[0:P.shape[0], 0:P.shape[1]]
            E = np.zeros_like(P)
            picks = []
            for _ in range(int(3 * a / (math.pi * r * r)) + 3):
                new = cv2.filter2D(P * (1 - E), -1, ks, borderType=cv2.BORDER_CONSTANT) / ka
                score = np.where((cov >= c.disk_cov) & (P > 0), new + 0.15 * depth, -1.0)
                j = int(np.argmax(score))
                py, px = divmod(j, score.shape[1])
                if score[py, px] < 0 or new[py, px] < c.disk_new:
                    break
                disk = (xx - px) ** 2 + (yy - py) ** 2 <= (1.05 * r) ** 2
                claimed = disk & (P > 0) & (E == 0)
                E[disk & (P > 0)] = 1
                if claimed.sum() >= 0.5 * min_area:
                    picks.append(((px + xa, py + ya), claimed))
            if not picks:
                regions.append((cc[ya:yb, xa:xb] == i, (xa, ya)))
                continue
            for (px, py), claimed in picks:
                regions.append((claimed, (xa, ya)))
                self._centre_of[id(claimed)] = (float(px), float(py))
                centres.append((px, py, r, True))
        return regions, centres, cv2.distanceTransform(mask, cv2.DIST_L2, 5)

    def _split_neck(self, mask, u):
        """Version 1. Distance transform: the middle of each object becomes a peak. Neck
        test: two peaks are separate objects only if the blob narrows between them. Each
        pixel goes to the centre whose circle is closest."""
        c = self.cfg
        H, W = mask.shape
        min_area = c.min_area_frac * H * W
        dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
        dist = cv2.GaussianBlur(dist, (0, 0), 1.5 * u)
        win = max(3, int(round(c.peak_win * u)) | 1)
        is_peak = ((dist >= cv2.dilate(dist, np.ones((win, win), np.uint8))) & (dist >= 2.0))
        n_cc, cc, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        n_pk, pk_lab = cv2.connectedComponents(is_peak.astype(np.uint8), connectivity=8)
        peaks_of = {}                                        # blob id -> [(x, y, radius)]
        if n_pk > 1:
            ys, xs = np.nonzero(pk_lab)
            _, first = np.unique(pk_lab[ys, xs], return_index=True)
            for i in first:
                x, y = int(xs[i]), int(ys[i])
                peaks_of.setdefault(int(cc[y, x]), []).append((x, y, float(dist[y, x])))
        regions, centres = [], []
        for i in range(1, n_cc):
            x0, y0, w, h, area = stats[i]
            if area < min_area:
                continue
            xa, ya, xb, yb = max(0, x0 - 2), max(0, y0 - 2), min(W, x0 + w + 2), min(H, y0 + h + 2)
            blob = cc[ya:yb, xa:xb] == i
            peaks, group, n_groups = self._group_peaks(peaks_of.get(i, []), dist)
            seen = set()
            for (px, py, pr), g in zip(peaks, group):
                centres.append((px, py, pr, g not in seen))
                seen.add(g)
            if n_groups <= 1:
                regions.append((blob, (xa, ya)))
                continue
            owner = self._nearest_centre(blob, peaks, group, xa, ya)
            for g in range(n_groups):
                part = (owner == g + 1) & blob
                if part.sum() >= min_area:
                    regions.append((part, (xa, ya)))
        return regions, centres, dist

    @staticmethod
    def _nearest_centre(blob, peaks, group, xa, ya):
        """Give each pixel to the centre whose circle edge is closest (distance minus radius).
        Each centre is first tried only in a window of its own radius plus a margin, so a big
        blob with many centres costs about its own area, not area x centres. A pixel whose best
        windowed answer is not clearly inside the margin is redone against every centre, so
        the result is exactly the full search."""
        bh, bw = blob.shape
        nearest = np.full((bh, bw), np.inf, np.float32)
        owner = np.zeros((bh, bw), np.int32)
        margin = 2.0 * float(np.median([pr for _, _, pr in peaks])) + 8.0
        for (px, py, pr), g in zip(peaks, group):
            half = int(math.ceil(pr + margin))
            lx, ly = px - xa, py - ya
            x0, x1 = max(0, lx - half), min(bw, lx + half + 1)
            y0, y1 = max(0, ly - half), min(bh, ly + half + 1)
            if x0 >= x1 or y0 >= y1:
                continue
            gx = np.arange(x0, x1) - lx
            gy = np.arange(y0, y1) - ly
            gap = (np.hypot(gx[None, :], gy[:, None]) - pr).astype(np.float32)
            sub_n, sub_o = nearest[y0:y1, x0:x1], owner[y0:y1, x0:x1]
            closer = gap < sub_n
            sub_n[closer] = gap[closer]
            sub_o[closer] = g + 1
        # a centre whose window missed a pixel is at least half + 1 >= radius + margin + 1
        # away from it, so its gap there is more than the margin: it cannot beat a gap below it
        ys, xs = np.nonzero(blob & ~(nearest < np.float32(margin)))
        if len(ys):
            best = np.full(len(ys), np.inf, np.float32)
            who = np.zeros(len(ys), np.int32)
            for (px, py, pr), g in zip(peaks, group):
                gap = (np.hypot(xs - (px - xa), ys - (py - ya)) - pr).astype(np.float32)
                closer = gap < best
                best[closer] = gap[closer]
                who[closer] = g + 1
            owner[ys, xs] = who
        return owner

    def _group_peaks(self, peaks, dist):
        """Go from the biggest centre to the smallest. A smaller centre joins a bigger one if
        the blob stays thick along the straight line between them; otherwise it starts a new
        object."""
        peaks = sorted(peaks, key=lambda p: -p[2])
        group, n_groups = [], 0
        for a, (xa, ya, ra) in enumerate(peaks):
            best, best_neck = -1, 0.0
            for b in range(a):
                xb, yb, rb = peaks[b]
                n = max(abs(xa - xb), abs(ya - yb)) + 1
                if n > 4 * (ra + rb):
                    continue
                lx = np.linspace(xa, xb, n).round().astype(int)
                ly = np.linspace(ya, yb, n).round().astype(int)
                neck = float(dist[ly, lx].min())
                if neck >= self.cfg.neck_ratio * ra and neck > best_neck:
                    best, best_neck = b, neck
            if best >= 0:
                group.append(group[best])
            else:
                group.append(n_groups)
                n_groups += 1
        return peaks, group, n_groups

    # ------------------------------------------------------------------ DESCRIBE + DECIDE
    def _distance(self, name, blend, hist):
        """Colour distance from a region to a product. A product with several examples can be
        one fingerprint (their sum) or several looks, each compared on its own."""
        return min(float(cv2.compareHist(fp, hist, cv2.HISTCMP_BHATTACHARYYA)) for _, fp in self._looks(name, blend))

    def _describe_and_decide(self, region, off, hsv, valid):
        c = self.cfg
        m = region.astype(np.uint8) * 255
        ys = slice(off[1], off[1] + m.shape[0])
        xs = slice(off[0], off[0] + m.shape[1])
        # DESCRIBE: shape numbers
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cnt = max(cnts, key=cv2.contourArea)
        area = float(cv2.contourArea(cnt))
        per = cv2.arcLength(cnt, True)
        roundness = 4 * np.pi * area / (per * per + 1e-6)
        solidity = area / (cv2.contourArea(cv2.convexHull(cnt)) + 1e-6)
        x, y, w, h = cv2.boundingRect(cnt)
        given = self._centre_of.get(id(region))              # a circle or disk knows its centre
        if given is not None:
            cx, cy = given[0] - off[0], given[1] - off[1]
        else:
            mom = cv2.moments(cnt)
            cx, cy = ((mom["m10"] / mom["m00"], mom["m01"] / mom["m00"]) if mom["m00"] > 0
                      else (x + w / 2, y + h / 2))
        # DESCRIBE: the region's own colour fingerprint
        hist = self._hist(hsv[ys, xs], cv2.bitwise_and(m, valid[ys, xs]))
        total = float(hist.sum())
        # DECIDE: closest enrolled fingerprint, with the right to say "none of them"
        if total < 20:
            dists = {n: 1.0 for n in self.names}
        else:
            hist = (hist / total).astype(np.float32)
            dists = {n: self._distance(n, fp, hist) for n, fp in zip(self.names, self._fp)}
        best = min(dists, key=dists.get)
        second = min((v for k, v in dists.items() if k != best), default=1.0)
        loose_ok = (c.match_loose > c.match_thresh and dists[best] <= c.match_loose
                    and dists[best] <= c.match_ratio * second)
        if dists[best] <= c.match_thresh or loose_ok:
            label, reason = best, ""
        else:
            label, reason = "unknown", f"closest is {best} at distance {dists[best]:.2f}"
        # a close call: another product would also have been accepted, and is almost as close
        close = ""
        if label != "unknown" and len(dists) > 1:
            runner = min((k for k in dists if k != best), key=dists.get)
            if dists[runner] <= c.match_thresh and dists[runner] - dists[best] < c.close_call:
                close = runner
        elong = texture = None
        if c.shape_check and label != "unknown":
            elong = elongation(m)
            need = max(c.elong_max, 1.6 * float(np.mean(self._ref_elong[label])))
            if elong > need:
                label, reason = "unknown", f"colour of {best}, but {elong:.1f}x longer than wide (max {need:.1f})"
        if c.texture_check and label != "unknown":
            ref = np.mean(self._ref_lbp[label], axis=0)
            # one extra pixel of the real frame around the region, so no pixel of the region
            # sees a made-up border as its neighbour
            H, W = valid.shape
            y0, x0 = max(0, off[1] - 1), max(0, off[0] - 1)
            y1, x1 = min(H, off[1] + m.shape[0] + 1), min(W, off[0] + m.shape[1] + 1)
            reg = np.zeros((y1 - y0, x1 - x0), np.uint8)
            reg[off[1] - y0:off[1] - y0 + m.shape[0], off[0] - x0:off[0] - x0 + m.shape[1]] = m
            mine = lbp_hist(self._grey[y0:y1, x0:x1], reg)
            texture = float(math.sqrt(max(0.0, 1.0 - float(np.sum(np.sqrt(ref * mine))))))
            if texture > c.texture_max:
                label, reason = "unknown", f"colour of {best}, but texture distance {texture:.2f} > {c.texture_max:.2f}"
        dome = None
        if c.use_dome and label != "unknown":
            dome = dome_score(cv2.extractChannel(np.ascontiguousarray(hsv[ys, xs]), 2), region, (cx, cy))
        return Detection(label=label, score=1.0 - dists[best],
                         bbox=(x + off[0], y + off[1], w, h), center=(cx + off[0], cy + off[1]),
                         area=area, roundness=float(roundness), solidity=float(solidity),
                         distances=dists, reason=reason, close_to=close, dome=dome, elong=elong,
                         texture=texture, contour=cnt + np.array([off[0], off[1]], np.int32))

    def _size_check(self, dets):
        """The example crop tells us how big the product looks on screen. A region with the
        right colours but a very different size is not that product."""
        c = self.cfg
        if not c.size_check:
            return
        for d in dets:
            if d.label == "unknown":
                continue
            ref = float(np.mean(self._areas[d.label]))
            if not (c.size_lo * ref <= d.area <= c.size_hi * ref):
                d.reason = f"colour of {d.label}, but size {d.area:.0f}px vs reference {ref:.0f}px"
                d.label = "unknown"

    def _dome_check(self, dets):
        """Made per blob: every piece cut from one blob shares the blob's median dome score.
        A cluster of fruit passes together even when a neighbour's contact shadow spoils one
        piece; a glove or a tape roll fails together. The bar comes from the example, so a
        flat product (a carton) switches the check off by itself."""
        c = self.cfg
        if not c.use_dome:
            return
        _, cc = cv2.connectedComponents(self._last_mask, connectivity=8)
        groups = {}
        for d in dets:
            if d.label == "unknown" or d.dome is None:
                continue
            px, py = d.contour[0][0]
            groups.setdefault(int(cc[py, px]), []).append(d)
        for members in groups.values():
            med = float(np.median([d.dome for d in members]))
            alone = 0 < c.dome_per_piece <= len(members)       # a big pile: each piece answers for itself
            for d in members:
                ref = self._ref_dome[d.label]
                # two examples can be lit very differently (a centred yellow patch, a highlight to
                # one side): a region only has to do as well as the least dome-lit real example
                need = c.dome_keep * max(0.0, float(min(ref) if c.dome_ref == "min" else np.mean(ref)))
                if (d.dome if alone else med) < need:
                    d.reason = f"colour of {d.label}, but its blob is not lit like solid domes ({med:.2f} < {need:.2f})"
                    d.label = "unknown"


    def _other_colour_pieces(self, regions, dets, per_product, hsv, valid, mask, blur):
        """Colour check on the split. The split works on the outline of the product mask, so an
        object with neighbours on every side has no outline of its own and is shared out among
        them. If those neighbours are of another colour family, the object still shows as one
        piece in the map of which family each pixel looks like. Returns such pieces as
        (mask, (x, y, w, h)): the size of an object (at least `colour_cut` of an example's
        area), lying mostly in accepted regions of another family, and passing as a product of
        their own family when judged alone."""
        c = self.cfg
        families = self._families
        H, W = mask.shape
        refs = [min(float(np.mean(self._areas[self.names[i]])) for i in fam) for fam in families]
        # The family map is searched on a shrunk copy; only a piece that passes the cheap tests
        # there is redrawn at full size. q: an object stays >= ~12 px wide
        ks = [0.5 * math.sqrt(ref / math.pi) for ref in refs]          # a quarter of an object's width
        q = int(min(8, max(1, min(ks) // 3)))
        Ws, Hs = max(1, W // q), max(1, H // q)
        fam_like = []
        for fam in families:
            sc = per_product[fam[0]]
            for i in fam[1:]:
                sc = cv2.max(sc, per_product[i])
            fam_like.append(cv2.GaussianBlur(cv2.bitwise_and(sc, valid), (blur, blur), 0))
        small = [cv2.resize(sc, (Ws, Hs), interpolation=cv2.INTER_AREA) if q > 1 else sc for sc in fam_like]
        top = small[0]                                      # the best family score at each pixel
        for sc in small[1:]:
            top = cv2.max(top, sc)
        mask_s = cv2.threshold(cv2.resize(mask, (Ws, Hs), interpolation=cv2.INTER_AREA), 127, 255, cv2.THRESH_BINARY)[1] if q > 1 else mask
        live = cv2.bitwise_and(mask_s, cv2.threshold(top, c.vote_thresh - 1, 255, cv2.THRESH_BINARY)[1])
        owner = np.zeros((Hs, Ws), np.uint8)                # family of the accepted region at each pixel, +1
        for d in dets:
            if d.label != "unknown":
                cv2.drawContours(owner, [d.contour // q], -1, self._family_of[d.label] + 1, -1)
        pieces = []
        for f, fam in enumerate(families):
            own = cv2.bitwise_and(live, cv2.compare(small[f], top, cv2.CMP_EQ))    # pixels that look most like this family
            # open by a quarter of the object's width: streaks and patches on another product go
            own = cv2.morphologyEx(own, cv2.MORPH_OPEN, _ellipse(max(3, int(round(ks[f] / q)) | 1)))
            n, cc, st, _ = cv2.connectedComponentsWithStats(own, connectivity=8)
            for i in range(1, n):
                xs, ys, ws, hs, area = (int(v) for v in st[i])
                if area * q * q < c.colour_cut * refs[f]:
                    continue
                core = cc[ys:ys + hs, xs:xs + ws] == i
                held = owner[ys:ys + hs, xs:xs + ws][core]
                # only a piece that accepted regions of ANOTHER family have shared out among them:
                # not one its own family already holds, and not one lying in rejected regions
                if float(((held != 0) & (held != f + 1)).mean()) < 0.5:
                    continue
                # redraw the piece at full size, inside its box plus a margin
                m = 2 * q + 1
                x0, y0, x1, y1 = max(0, xs * q - m), max(0, ys * q - m), min(W, (xs + ws) * q + m), min(H, (ys + hs) * q + m)
                full = [sc[y0:y1, x0:x1] for sc in fam_like]
                best = full[0]
                for sc in full[1:]:
                    best = cv2.max(best, sc)
                mine = cv2.bitwise_and(cv2.compare(full[f], best, cv2.CMP_EQ), cv2.threshold(best, c.vote_thresh - 1, 255, cv2.THRESH_BINARY)[1])
                mine = cv2.bitwise_and(mine, mask[y0:y1, x0:x1])
                near = np.zeros((y1 - y0, x1 - x0), np.uint8)
                near[ys * q - y0:(ys + hs) * q - y0, xs * q - x0:(xs + ws) * q - x0] = cv2.resize(
                    core.astype(np.uint8) * 255, (ws * q, hs * q), interpolation=cv2.INTER_NEAREST)[:y1 - ys * q, :x1 - xs * q]
                mine = cv2.bitwise_and(mine, cv2.dilate(near, np.ones((2 * q + 1, 2 * q + 1), np.uint8)))
                if cv2.countNonZero(mine) == 0:
                    continue
                bx, by, bw, bh = cv2.boundingRect(mine)
                piece = mine[by:by + bh, bx:bx + bw] > 0
                x, y, w, h = x0 + bx, y0 + by, bw, bh
                cand = self._describe_and_decide(piece, (x, y), hsv, valid)
                self._size_check([cand])
                if cand.label != "unknown" and cand.dome is not None:
                    lit = self._ref_dome[cand.label]
                    if cand.dome < c.dome_keep * max(0.0, float(min(lit) if c.dome_ref == "min" else np.mean(lit))):
                        continue
                if cand.label == "unknown" or self._family_of[cand.label] != f:
                    continue
                pieces.append((piece, (x, y, w, h)))
        return pieces

    def _cut_out(self, regions, piece, box):
        """The regions with `piece` cut out of every region it overlaps and added as a region of
        its own (last). Returns (new list, the arrays it made), or (None, ...) if a region would
        be left with next to nothing."""
        x, y, w, h = box
        least = self.cfg.min_area_frac * self._last_mask.shape[0] * self._last_mask.shape[1]
        out, made = [], []
        for r, (ox, oy) in regions:
            x0, y0, x1, y1 = max(x, ox), max(y, oy), min(x + w, ox + r.shape[1]), min(y + h, oy + r.shape[0])
            if x1 <= x0 or y1 <= y0 or not (r[y0 - oy:y1 - oy, x0 - ox:x1 - ox] & piece[y0 - y:y1 - y, x0 - x:x1 - x]).any():
                out.append((r, (ox, oy)))
                continue
            cut = r.copy()
            cut[y0 - oy:y1 - oy, x0 - ox:x1 - ox] &= ~piece[y0 - y:y1 - y, x0 - x:x1 - x]
            made.append(cut)
            if id(r) in self._centre_of:
                self._centre_of[id(cut)] = self._centre_of[id(r)]
            if int(cut.sum()) < least:
                return None, made
            out.append((cut, (ox, oy)))
        out.append((piece, (x, y)))
        return out, made

    def _absorb_fragments(self, dets, shape):
        """A real fruit is not a perfect circle: the circle found for it can leave slivers of
        the same fruit outside it, and its stem. A rejected piece that touches an accepted
        region and is under a quarter of its size is part of that fruit: it joins the region's
        outline and area. Labels, centres and the number of accepted regions do not change."""
        acc = [d for d in dets if d.label != "unknown"]
        if not self.cfg.absorb or not acc or len(acc) == len(dets):
            return dets
        H, W = shape
        owner = np.zeros((H, W), np.int32)
        for i, d in enumerate(acc):
            cv2.drawContours(owner, [d.contour], -1, i + 1, -1)
        k = np.ones((5, 5), np.uint8)
        keep, grown = [], {}
        for d in dets:
            if d.label != "unknown":
                keep.append(d)
                continue
            x, y, w, h = d.bbox
            x0, y0, x1, y1 = max(0, x - 3), max(0, y - 3), min(W, x + w + 3), min(H, y + h + 3)
            m = np.zeros((y1 - y0, x1 - x0), np.uint8)
            cv2.drawContours(m, [d.contour], -1, 255, -1, offset=(-x0, -y0))
            near = owner[y0:y1, x0:x1][cv2.dilate(m, k) > 0]
            near = near[near > 0]
            if len(near) == 0:
                keep.append(d)
                continue
            j = int(np.bincount(near).argmax()) - 1
            if d.area >= self.cfg.size_lo * acc[j].area:
                keep.append(d)                               # big enough to be something of its own
                continue
            grown.setdefault(j, []).append(d)
        for j, parts in grown.items():
            d = acc[j]
            m = np.zeros((H, W), np.uint8)
            cv2.drawContours(m, [d.contour] + [p.contour for p in parts], -1, 255, -1)
            m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k)      # close the one-pixel seams
            cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            d.contour = max(cnts, key=cv2.contourArea)
            d.bbox = tuple(int(v) for v in cv2.boundingRect(d.contour))
            d.area = float(d.area + sum(p.area for p in parts))
        return keep


# --------------------------------------------------------------------------------------
# Drawing
# --------------------------------------------------------------------------------------
PALETTE = [(255, 220, 0), (60, 255, 60), (255, 60, 255), (255, 255, 255), (0, 200, 255)]
GREY = (165, 165, 165)


def draw_result(frame, dets, names, ms=None, show_unknown=True):
    out = frame.copy()
    colour = {n: PALETTE[i % len(PALETTE)] for i, n in enumerate(names)}
    for d in dets:
        if d.label == "unknown":                             # rejected regions stay visible
            if show_unknown:
                cv2.drawContours(out, [d.contour], -1, GREY, 1, cv2.LINE_AA)
                text = f"unknown {d.score:.2f}"
                (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
                x, y, w, h = d.bbox
                x = min(x, out.shape[1] - tw - 6)
                ty = y - 4 if y - th - 6 > 0 else y + h + th + 4
                cv2.rectangle(out, (x, ty - th - 3), (x + tw + 4, ty + 3), (40, 40, 40), -1)
                cv2.putText(out, text, (x + 2, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (230, 230, 230), 1, cv2.LINE_AA)
            continue
        col = colour[d.label]
        cv2.drawContours(out, [d.contour], -1, col, 2, cv2.LINE_AA)
        x, y, w, h = d.bbox
        cv2.rectangle(out, (x, y), (x + w, y + h), col, 1)
        text = f"{d.label} or {d.close_to}?" if d.close_to else f"{d.label} {d.score:.2f}"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
        x = max(0, min(x, out.shape[1] - tw - 6))
        ty = y - 4 if y - th - 6 > 32 else max(y, 32) + th + 5      # clear of the counts bar at the top
        cv2.rectangle(out, (x, ty - th - 3), (x + tw + 4, ty + 3), col, -1)
        cv2.putText(out, text, (x + 2, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1, cv2.LINE_AA)
    parts = [f"{n}: {sum(d.label == n for d in dets)}" for n in names]
    parts.append(f"unknown: {sum(d.label == 'unknown' for d in dets)}")
    calls = sum(1 for d in dets if d.label != "unknown" and d.close_to)
    if calls:
        parts.append(f"close calls: {calls}")
    if ms:
        parts.append(f"{ms['total']:.1f} ms")
    text = "   ".join(parts)
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
    cv2.rectangle(out, (0, 0), (tw + 16, th + 14), (0, 0, 0), -1)
    cv2.putText(out, text, (8, th + 7), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def stage_figure(info, dets, names):
    """Six panels showing what every stage produced."""
    frame = info["frame"]
    H, W = frame.shape[:2]

    def titled(img, text):
        out = img.copy()
        cv2.rectangle(out, (0, H - 30), (W, H), (0, 0, 0), -1)
        cv2.putText(out, text, (10, H - 9), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 1, cv2.LINE_AA)
        return out

    p1 = titled(info["locked"], "1  input after the colour lock")
    p2 = titled(cv2.applyColorMap(info["like"], cv2.COLORMAP_INFERNO),
                "2  SEARCH: new, product-like pixels")
    p3 = titled(cv2.cvtColor(info["mask"], cv2.COLOR_GRAY2BGR), "3  SEARCH: mask after clean-up")
    d8 = cv2.normalize(info["dist"], None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    p4 = cv2.applyColorMap(d8, cv2.COLORMAP_VIRIDIS)
    for x, y, r, main in info["centres"]:
        if main:
            cv2.circle(p4, (int(x), int(y)), 5, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(p4, (int(x), int(y)), 5, (0, 0, 0), 1, cv2.LINE_AA)
        else:
            cv2.circle(p4, (int(x), int(y)), 2, (0, 0, 255), -1, cv2.LINE_AA)
    p4 = titled(p4, "4  SPLIT: object centres found")
    rng = np.random.default_rng(5)
    lut = rng.integers(60, 255, (int(info["regions"].max()) + 1, 3)).astype(np.uint8)
    lut[0] = 0
    tint = lut[info["regions"]]
    p5 = np.where(info["regions"][..., None] > 0, cv2.addWeighted(frame, 0.35, tint, 0.65, 0), frame // 3)
    p5 = titled(p5.astype(np.uint8), "5  SPLIT: one region per object")
    p6 = titled(draw_result(frame, dets, names), "6  DESCRIBE + DECIDE: labelled result")
    grid = np.vstack([np.hstack([p1, p2, p3]), np.hstack([p4, p5, p6])])
    return cv2.resize(grid, None, fx=2 / 3, fy=2 / 3, interpolation=cv2.INTER_AREA)


# --------------------------------------------------------------------------------------
# Command line
# --------------------------------------------------------------------------------------
def parse_ref(spec):
    """'name=crop.jpg'  or  'name=photo.jpg:x,y,w,h'"""
    name, _, rest = spec.partition("=")
    if not name or not rest:
        raise SystemExit(f"bad --ref '{spec}', expected name=path or name=path:x,y,w,h")
    path, box = rest, None
    if ":" in rest and rest.rsplit(":", 1)[1].count(",") == 3:
        path, b = rest.rsplit(":", 1)
        box = [int(v) for v in b.split(",")]
    img = cv2.imread(path)
    if img is None:
        raise SystemExit(f"cannot read reference image: {path}")
    return name, img, box


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--image", required=True, help="frame to search")
    ap.add_argument("--ref", action="append", required=True,
                    help="name=photo.jpg:x,y,w,h or name=crop.jpg (repeat per example)")
    ap.add_argument("--empty", help="empty frame of the same camera, current lighting")
    ap.add_argument("--setup-empty", help="empty frame from setup time, for the colour lock "
                                          "(default: --empty)")
    ap.add_argument("--out", default="result.jpg", help="annotated image")
    ap.add_argument("--stages", help="optional: six-panel figure of every stage")
    ap.add_argument("--json", help="optional: detections as JSON")
    ap.add_argument("--width", type=int, default=960, help="working width in pixels")
    ap.add_argument("--split", choices=("hough", "disks", "neck"), default="hough")
    ap.add_argument("--no-lock", action="store_true")
    ap.add_argument("--no-gate", action="store_true")
    ap.add_argument("--no-dome", action="store_true")
    ap.add_argument("--no-size-check", action="store_true",
                    help="use when the examples were NOT taken by the same camera view")
    ap.add_argument("--texture", action="store_true",
                    help="also reject regions whose fine texture differs from the example's (a glove, a cloth); "
                         "only when the examples come from the same camera and distance")
    ap.add_argument("--loose", action="store_true",
                    help="ratio test: also accept a colour distance up to 0.60 when that product is clearly "
                         "the closest (at most 0.7x the next); pair it with --texture")
    ap.add_argument("--no-pile-split", action="store_true")
    ap.add_argument("--no-align", action="store_true", help="do not shift the empty frame onto the scene")
    ap.add_argument("--blend-examples", action="store_true",
                    help="one fingerprint per product (the sum of its examples) instead of every example as its own look")
    ap.add_argument("--no-colour-check", action="store_true",
                    help="do not cut out objects of another colour family that neighbours have shared out")
    ap.add_argument("--match-thresh", type=float, default=None)
    ap.add_argument("--ignore", help="x,y,w,h of an on-screen timestamp to ignore")
    ap.add_argument("--threads", type=int, default=1, help="OpenCV threads (1 = small edge CPU)")
    ap.add_argument("--repeat", type=int, default=20, help="runs to average for timing")
    args = ap.parse_args()

    cv2.setNumThreads(args.threads)
    cfg = Config(work_width=args.width, split=args.split, use_lock=not args.no_lock,
                 use_gate=not args.no_gate, use_dome=not args.no_dome,
                 size_check=not args.no_size_check, texture_check=args.texture,
                 pile_split=0.0 if args.no_pile_split else Config.pile_split, align_empty=not args.no_align,
                 ignore=tuple(int(v) for v in args.ignore.split(",")) if args.ignore else None)
    if args.match_thresh is not None:
        cfg.match_thresh = args.match_thresh
    if args.loose:
        cfg.match_loose = 0.60
    if args.blend_examples:
        cfg.match_looks = "blend"
    if args.no_colour_check:
        cfg.colour_cut = 0.0
    empty = cv2.imread(args.empty) if args.empty else None
    if args.empty and empty is None:
        raise SystemExit(f"cannot read empty frame: {args.empty}")
    setup_empty = cv2.imread(args.setup_empty) if args.setup_empty else empty
    finder = ProductFinder(cfg, setup_empty)
    for spec in args.ref:
        name, img, box = parse_ref(spec)
        if box:
            finder.enroll_from(name, img, box)
        else:
            finder.enroll(name, finder._resize(img))

    frame = cv2.imread(args.image)
    if frame is None:
        raise SystemExit(f"cannot read image: {args.image}")
    dets, info = finder.find(frame, empty, debug=True)
    runs = [finder.find(frame, empty)[1]["ms"] for _ in range(max(1, args.repeat))]
    ms = {k: float(np.median([r[k] for r in runs])) for k in runs[0]}

    cv2.imwrite(args.out, draw_result(info["frame"], dets, finder.names, ms))
    if args.stages:
        cv2.imwrite(args.stages, stage_figure(info, dets, finder.names), [cv2.IMWRITE_JPEG_QUALITY, 90])
    if args.json:
        with open(args.json, "w") as f:
            json.dump(dict(image=args.image, frame_size=[info["frame"].shape[1], info["frame"].shape[0]],
                           counts={n: sum(d.label == n for d in dets) for n in finder.names},
                           ms=ms, scale_fit=finder.scale_info,
                           detections=[d.to_json() for d in dets]), f, indent=2)

    h, w = info["frame"].shape[:2]
    on = [k for k, v in (("colour lock", finder.lock is not None), ("gate", cfg.use_gate and empty is not None),
                         ("dome check", cfg.use_dome)) if v]
    print(f"frame {w}x{h}, split: {cfg.split}, add-ons: {', '.join(on) or 'none'}, "
          f"products: {', '.join(finder.names)}")
    for d in dets:
        ds = "  ".join(f"{k}={v:.2f}" for k, v in d.distances.items())
        print(f"  {d.label:8s} at ({d.center[0]:5.0f},{d.center[1]:5.0f})  area {d.area:6.0f}  "
              f"dist: {ds}  {d.reason}")
    for line in finder.separation_report():
        print(line)
    print("counts: " + ", ".join(f"{n}={sum(d.label == n for d in dets)}" for n in finder.names)
          + f", unknown={sum(d.label == 'unknown' for d in dets)}")
    print(f"time per frame ({args.threads} thread, median of {len(runs)}): {ms['total']:.1f} ms  "
          f"[prepare {ms['prepare']:.1f} | search {ms['search']:.1f} | split {ms['split']:.1f} | "
          f"decide {ms['decide']:.1f}]")


if __name__ == "__main__":
    main()
