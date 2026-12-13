#!/usr/bin/env python3
"""
Would a printed cloth work as the surface?

Drawn fruit (the synthetic generator's apples and oranges) are placed on a photo of the cloth.
The empty frame is the bare cloth. In each scene the cloth is also moved a little, by a
smooth random stretch of up to N pixels, because a soft cloth shifts when fruit is put on
it. Scored like stress_test.py. One run has no empty frame at all.

Usage: python cloth_test.py --cloth cloth.jpg [--scenes 40] [--save DIR]
"""
import argparse
import os

import cv2
import numpy as np

import make_synthetic_scene as mss
import stress_test
from detect import Config, ProductFinder, draw_result


def cloth_background(path, scale):
    """The cloth photo, shrunk so its print is about fruit-sized, mirror-tiled to the frame."""
    im = cv2.imread(path)
    im = cv2.resize(im, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    full = im
    while full.shape[1] < mss.RW:
        full = np.hstack([full, full[:, ::-1]])
    while full.shape[0] < mss.RH:
        full = np.vstack([full, full[::-1]])
    return np.ascontiguousarray(full[:mss.RH, :mss.RW])


def stretch(img, amp, rng):
    """Move the cloth by up to `amp` pixels, varying smoothly across the frame."""
    if amp <= 0:
        return img
    h, w = img.shape[:2]

    def field():
        f = cv2.GaussianBlur(rng.normal(0, 1, (h // 8, w // 8)).astype(np.float32), (0, 0), 12)
        f = cv2.resize(f, (w, h), interpolation=cv2.INTER_CUBIC)
        return f / (np.abs(f).max() + 1e-6) * amp

    xx, yy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    return cv2.remap(img, xx + field(), yy + field(), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


def on(bg, fn):
    """Run fn() with `bg` as the generator's background."""
    keep = mss.static_background
    mss.static_background = lambda: bg
    try:
        return fn()
    finally:
        mss.static_background = keep


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cloth", required=True)
    ap.add_argument("--scale", type=float, default=0.45, help="shrink factor for the cloth photo")
    ap.add_argument("--scenes", type=int, default=40)
    ap.add_argument("--save", help="folder for a few labelled example frames")
    a = ap.parse_args()
    cv2.setNumThreads(1)
    cloth = cloth_background(a.cloth, a.scale)
    s = 960 / mss.RW
    # setup: the bare cloth, and a reference photo with one apple and one orange on it
    rng0 = np.random.default_rng(3)
    ref_items = [(0.40 * mss.RW, 0.62 * mss.RH, 84.0, "apple"), (0.62 * mss.RW, 0.62 * mss.RH, 80.0, "orange")]
    reference = mss.cctv_degrade(on(cloth, lambda: mss.render_scene(rng0, ref_items)), 960, 0.93)
    boxes = {k: [int((x - r) * s), int((y - r) * s), int(2 * r * s), int(2 * r * s)] for x, y, r, k in ref_items}
    setup_empty = mss.cctv_degrade(cloth, 960, 0.93)
    if a.save:
        os.makedirs(a.save, exist_ok=True)
        cv2.imwrite(os.path.join(a.save, "reference.jpg"), reference)

    print(f"{'cloth moved by':>16s} {'empty frame':>12s} {'found':>7s} {'wrong':>6s} {'missed':>7s} {'extra per scene':>16s} {'all right':>10s}")
    for amp, use_empty in ((0, True), (2, True), (5, True), (10, True), (20, True), (0, False)):
        cfg = Config() if use_empty else Config(use_lock=False, use_gate=False)
        f = ProductFinder(cfg, setup_empty if use_empty else None)
        for name, box in boxes.items():
            f.enroll_from(name, reference, box)
        rng = np.random.default_rng(2026)
        tot = dict(fruit=0, correct=0, wrong=0, missed=0, extra=0, perfect=0)
        for i in range(a.scenes):
            seed = 1000 + i
            brightness = float(rng.uniform(0.8, 1.15))
            r = np.random.default_rng(seed)
            cv2.setRNGSeed(seed + 1)
            items = mss.layout(r, 5, 5, 0.5)
            moved = stretch(cloth, amp / s, np.random.default_rng(seed + 7))       # amp is in 960-wide pixels
            scene = mss.cctv_degrade(on(moved, lambda: mss.render_scene(r, items)), 960, brightness)
            truth = [dict(label=k, cx=x * s, cy=y * s, r=rr * s) for x, y, rr, k in items]
            empty = mss.cctv_degrade(cloth, 960, brightness) if use_empty else None
            dets, info = f.find(scene, empty)
            c, w, m, e, _ = stress_test.score(dets, truth, info["scale"])
            tot["fruit"] += len(truth)
            tot["correct"] += c
            tot["wrong"] += w
            tot["missed"] += m
            tot["extra"] += e
            tot["perfect"] += int(w == 0 and m == 0 and e == 0)
            if a.save and i < 2:
                tag = f"moved{amp}" if use_empty else "no_empty"
                cv2.imwrite(os.path.join(a.save, f"{tag}_seed{seed}.jpg"), draw_result(info["frame"], dets, f.names))
        print(f"{str(amp) + ' px':>16s} {'yes' if use_empty else 'NO':>12s} {100 * tot['correct'] / tot['fruit']:6.1f}% "
              f"{tot['wrong']:6d} {tot['missed']:7d} {tot['extra'] / a.scenes:16.2f} {tot['perfect']:7d}/{a.scenes}", flush=True)


if __name__ == "__main__":
    main()
