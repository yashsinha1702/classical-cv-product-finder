#!/usr/bin/env python3
"""
Synthetic CCTV-style test scene with known answers.

This is ONLY a stand-in for checking the logic before real photos exist. Because the
scene is drawn by this script, we know exactly where every fruit is, so the detector can
be scored automatically. Thresholds that work here do NOT automatically transfer to a
real camera.

What it draws
  * "apples":  red with yellow-green patches and streaks, glossy highlight
  * "oranges": orange with a pitted peel, soft highlight
  * a grey conveyor seen from a fixed, slightly off-angle camera (far fruit look smaller)
  * shadows, uneven lighting, fruit that touch or slightly overlap
  * distractors: yellow hazard tape, a cardboard box (same hue as an orange, but duller),
    an amber bin (a hue right next to orange) and a blue crate
Then the picture is degraded the way a cheap camera does it: half resolution, blur,
sensor noise and heavy JPEG compression.

Usage:
  python make_synthetic_scene.py --seed 3 --out-dir synthetic
"""
import argparse
import json
import os
from functools import lru_cache

import cv2
import numpy as np

RW, RH = 1920, 1080            # render size; the saved frame is 960 x 540
X_LO, X_HI = 0.20, 0.86        # where fruit may sit on the belt (fractions of the frame)
Y_LO, Y_HI = 0.34, 0.90


@lru_cache(maxsize=1)
def static_background():
    """Everything that never changes: belt, machine frame, tape, boxes, uneven light."""
    img = np.empty((RH, RW, 3), np.float32)
    img[:] = (92, 99, 94)                                          # belt: dull grey-green
    for y in range(60, RH, 90):                                    # faint seams on the belt
        cv2.line(img, (0, y), (RW, y - 8), (84, 90, 86), 2, cv2.LINE_AA)
    far_l, far_r = int(RH * 0.20), int(RH * 0.13)                  # far belt edge (slanted)
    cv2.fillPoly(img, [np.array([[0, 0], [RW, 0], [RW, far_r], [0, far_l]], np.int32)],
                 (58, 60, 63))                                     # machine frame
    cv2.fillPoly(img, [np.array([[0, far_l], [RW, far_r], [RW, far_r + 46], [0, far_l + 46]],
                                np.int32)], (40, 200, 225))        # yellow hazard tape
    cv2.rectangle(img, (int(RW * 0.02), int(RH * 0.74)), (int(RW * 0.13), int(RH * 0.98)),
                  (95, 140, 178), -1)                              # cardboard box
    cv2.rectangle(img, (int(RW * 0.86), 0), (RW, int(RH * 0.11)), (170, 90, 30), -1)  # blue crate
    cv2.rectangle(img, (int(RW * 0.945), int(RH * 0.46)), (RW, int(RH * 0.70)),
                  (30, 170, 235), -1)                              # amber bin: close to orange
    yy, xx = np.mgrid[0:RH, 0:RW].astype(np.float32)
    light = 1.12 - 0.28 * (0.6 * xx / RW + 0.4 * yy / RH)          # brighter top-left
    img *= light[..., None]
    return np.clip(img, 0, 255).astype(np.uint8)


def render_fruit(kind, r, rng):
    """Return (colour patch, alpha) for one fruit of radius r pixels."""
    s = 2 * r + 1
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1].astype(np.float32) / r
    rr = np.sqrt(xx ** 2 + yy ** 2)
    z = np.sqrt(np.clip(1 - rr ** 2, 0, 1))                        # sphere height
    light = np.array([-0.45, -0.55, 0.70], np.float32)
    light /= np.linalg.norm(light)                                 # lamp: upper-left, in front
    shade = 0.50 + 0.55 * np.clip(xx * light[0] + yy * light[1] + z * light[2], 0, 1)

    if kind == "orange":
        base = np.array([28, 140, 238], np.float32) + rng.normal(0, 6, 3)
        col = np.ones((s, s, 3), np.float32) * base
        pores = cv2.GaussianBlur(rng.normal(0, 1, (s, s)).astype(np.float32), (0, 0), 1.2)
        col *= (1 + 0.10 * pores)[..., None]                       # pitted peel
        gloss, gloss_size = 0.35, 0.22
    else:                                                          # apple
        red = np.array([48, 38, 178], np.float32) + rng.normal(0, 6, 3)
        yel = np.array([75, 195, 210], np.float32) + rng.normal(0, 8, 3)
        patch = cv2.resize(rng.random((4, 4)).astype(np.float32), (s, s),
                           interpolation=cv2.INTER_CUBIC)          # big soft patches
        streak = cv2.resize(rng.random((3, 14)).astype(np.float32), (s, s),
                            interpolation=cv2.INTER_CUBIC)         # top-to-bottom streaks
        a = np.clip((0.55 * patch + 0.45 * streak - 0.50) * 4.0, 0, 1) * rng.uniform(0.5, 0.95)
        col = red * (1 - a[..., None]) + yel * a[..., None]        # red blends into yellow
        gloss, gloss_size = 0.85, 0.10

    col *= shade[..., None]
    spec = np.exp(-((xx + 0.35) ** 2 + (yy + 0.42) ** 2) / (2 * gloss_size ** 2)) * gloss
    col = col * (1 - spec[..., None]) + 255.0 * spec[..., None]    # glare spot
    alpha = np.clip((1.0 - rr) * r / 1.5, 0, 1)                    # soft edge
    return np.clip(col, 0, 255), alpha


def paste(img, patch, alpha, cx, cy):
    r = patch.shape[0] // 2
    x0, y0 = cx - r, cy - r
    xa, ya = max(0, x0), max(0, y0)
    xb, yb = min(img.shape[1], x0 + patch.shape[1]), min(img.shape[0], y0 + patch.shape[0])
    if xa >= xb or ya >= yb:
        return
    a = alpha[ya - y0:yb - y0, xa - x0:xb - x0, None]
    roi = img[ya:yb, xa:xb].astype(np.float32)
    img[ya:yb, xa:xb] = (roi * (1 - a) + patch[ya - y0:yb - y0, xa - x0:xb - x0] * a).astype(np.uint8)


def add_shadow(img, cx, cy, r):
    reach = int(r * 2.2)
    sx, sy = int(cx + 0.38 * r), int(cy + 0.42 * r)
    x0, y0 = max(0, sx - reach), max(0, sy - reach)
    x1, y1 = min(img.shape[1], sx + reach), min(img.shape[0], sy + reach)
    if x0 >= x1 or y0 >= y1:
        return
    sh = np.zeros((y1 - y0, x1 - x0), np.float32)
    cv2.ellipse(sh, (sx - x0, sy - y0), (int(r), int(0.72 * r)), 20, 0, 360, 1.0, -1, cv2.LINE_AA)
    sh = cv2.GaussianBlur(sh, (0, 0), r * 0.18)
    img[y0:y1, x0:x1] = (img[y0:y1, x0:x1].astype(np.float32) * (1 - 0.5 * sh)[..., None]).astype(np.uint8)


def radius_at(y):
    """Fixed off-angle camera: lower in the frame = nearer = bigger."""
    t = (y - Y_LO * RH) / ((Y_HI - Y_LO) * RH)
    return 60 + 40 * float(np.clip(t, 0, 1))


def layout(rng, n_apple=5, n_orange=5, p_touch=0.5):
    """Random positions; with probability p_touch a fruit is placed touching an earlier one."""
    kinds = ["apple"] * n_apple + ["orange"] * n_orange
    rng.shuffle(kinds)
    placed = []
    for kind in kinds:
        shrink = 0.95 if kind == "orange" else 1.0
        for _ in range(500):
            if placed and rng.random() < p_touch:
                bx, by, br, _ = placed[rng.integers(len(placed))]
                ang = rng.uniform(0, 2 * np.pi)
                guess = radius_at(by) * shrink
                d = (br + guess) * rng.uniform(0.93, 1.0)          # touching / slight overlap
                x, y = bx + d * np.cos(ang), by + d * np.sin(ang)
            else:
                x, y = rng.uniform(X_LO * RW, X_HI * RW), rng.uniform(Y_LO * RH, Y_HI * RH)
            if not (X_LO * RW < x < X_HI * RW and Y_LO * RH < y < Y_HI * RH):
                continue
            r = radius_at(y) * rng.uniform(0.93, 1.07) * shrink
            if all(np.hypot(x - px, y - py) >= 0.90 * (pr + r) for px, py, pr, _ in placed):
                placed.append((float(x), float(y), float(r), kind))
                break
    return placed


def render_scene(rng, items):
    img = static_background().copy()
    for x, y, r, _ in items:
        add_shadow(img, x, y, r)
    for x, y, r, kind in sorted(items, key=lambda t: t[1]):        # far first, near on top
        patch, alpha = render_fruit(kind, int(round(r)), rng)
        paste(img, patch, alpha, int(round(x)), int(round(y)))
    return img


def cctv_degrade(img, out_w=960, brightness=1.0, gains=(1.0, 1.0, 1.0), noise=4.0, jpeg_q=45):
    """Make a clean render look like a cheap camera frame.
    gains = (blue, green, red) multipliers, to imitate a white-balance drift."""
    out_h = int(round(img.shape[0] * out_w / img.shape[1]))
    small = cv2.resize(img, (out_w, out_h), interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (0, 0), 0.8)
    small = cv2.multiply(small, np.full(small.shape, 1.0, np.float32) * np.float32(gains) * brightness,
                         dtype=cv2.CV_8U)
    grain = np.empty(small.shape, np.int16)
    cv2.randn(grain, 0, noise)
    small = cv2.add(small, grain, dtype=cv2.CV_8U)
    ok, enc = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, jpeg_q])
    return cv2.imdecode(enc, cv2.IMREAD_COLOR)


def generate(seed, out_w=960, brightness=1.0, gains=(1.0, 1.0, 1.0), n_apple=5, n_orange=5,
             p_touch=0.5, extras=True):
    """One test case: scene + answers, the empty belt, and a SEPARATE reference photo.
    brightness and gains only change the scene, never the reference photo."""
    rng = np.random.default_rng(seed)
    cv2.setRNGSeed(int(seed) + 1)
    s = out_w / RW
    items = layout(rng, n_apple, n_orange, p_touch)
    scene = cctv_degrade(render_scene(rng, items), out_w, brightness, gains)
    truth = [dict(label=k, cx=x * s, cy=y * s, r=r * s) for x, y, r, k in items]
    if not extras:
        return dict(scene=scene, truth=truth)
    empty = cctv_degrade(static_background(), out_w, brightness, gains)
    # reference photo: one apple and one orange alone, different fruit, slightly dimmer
    ref_items = [(0.40 * RW, 0.62 * RH, 84.0, "apple"), (0.62 * RW, 0.62 * RH, 80.0, "orange")]
    reference = cctv_degrade(render_scene(rng, ref_items), out_w, 0.93)
    boxes = {k: [int((x - r) * s), int((y - r) * s), int(2 * r * s), int(2 * r * s)]
             for x, y, r, k in ref_items}
    return dict(scene=scene, empty=empty, truth=truth, reference=reference, ref_boxes=boxes)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--out-dir", default="synthetic")
    ap.add_argument("--brightness", type=float, default=1.0)
    ap.add_argument("--p-touch", type=float, default=0.5)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    data = generate(args.seed, brightness=args.brightness, p_touch=args.p_touch)
    q = [cv2.IMWRITE_JPEG_QUALITY, 95]
    cv2.imwrite(os.path.join(args.out_dir, "scene.jpg"), data["scene"], q)
    cv2.imwrite(os.path.join(args.out_dir, "empty.jpg"), data["empty"], q)
    cv2.imwrite(os.path.join(args.out_dir, "reference.jpg"), data["reference"], q)
    for name, (x, y, w, h) in data["ref_boxes"].items():
        cv2.imwrite(os.path.join(args.out_dir, f"ref_{name}.jpg"), data["reference"][y:y + h, x:x + w], q)
    with open(os.path.join(args.out_dir, "ground_truth.json"), "w") as f:
        json.dump(dict(truth=data["truth"], ref_boxes=data["ref_boxes"]), f, indent=2)
    n = {k: sum(t["label"] == k for t in data["truth"]) for k in ("apple", "orange")}
    print(f"wrote {args.out_dir}/  ({n['apple']} apples, {n['orange']} oranges, frame {data['scene'].shape[1]}x{data['scene'].shape[0]})")


if __name__ == "__main__":
    main()
