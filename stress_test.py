#!/usr/bin/env python3
"""
Score the detector on many random synthetic scenes, where the right answer is known.

The products are enrolled ONCE from one reference photo. Every test scene then has new
fruit, a new layout (about half of the fruit are placed touching another one) and a
different brightness, like frames arriving on a line during a shift.

The final method (Hough split, dome check, colour lock and gate) needs an empty frame of
the belt; --with-empty provides one per scene, at that scene's brightness and colour.

Usage:
  python stress_test.py --scenes 300 --with-empty                # the final method
  python stress_test.py --scenes 300 --v1                        # version 1, as first built
  python stress_test.py --scenes 300 --with-empty --wb 0.04      # add white-balance drift
  python stress_test.py --scenes 300 --save-failures failures
"""
import argparse
import os

import cv2
import numpy as np

from detect import Config, ProductFinder, draw_result
from make_synthetic_scene import cctv_degrade, generate, static_background


def score(dets, truth, scale=1.0):
    """Match accepted detections to true fruit (centre must fall well inside the fruit)."""
    truth = [dict(label=g["label"], cx=g["cx"] * scale, cy=g["cy"] * scale, r=g["r"] * scale) for g in truth]
    acc = [d for d in dets if d.label != "unknown"]
    used, correct, wrong_label = set(), 0, 0
    for g in truth:
        best, best_d = None, 1e9
        for i, d in enumerate(acc):
            if i in used:
                continue
            dd = float(np.hypot(d.center[0] - g["cx"], d.center[1] - g["cy"]))
            if dd < 0.6 * g["r"] and dd < best_d:
                best, best_d = i, dd
        if best is None:
            continue
        used.add(best)
        if acc[best].label == g["label"]:
            correct += 1
        else:
            wrong_label += 1
    missed = len(truth) - correct - wrong_label
    extra = len(acc) - len(used)
    return correct, wrong_label, missed, extra, [acc[i] for i in used]


def run(args, cfg, verbose=True):
    ref = generate(args.ref_seed)
    # the setup empty frame is taken under the same light as the reference photo (x0.93)
    setup_empty = cctv_degrade(static_background(), 960, 0.93) if args.with_empty else None
    finder = ProductFinder(cfg, setup_empty)
    for name, box in ref["ref_boxes"].items():
        finder.enroll_from(name, ref["reference"], box)

    rng = np.random.default_rng(2026)
    tot = dict(fruit=0, correct=0, wrong_label=0, missed=0, extra=0, perfect=0, unknown=0)
    true_d, other_d, unknown_d, times, bad = [], [], [], [], []
    for s in range(args.scenes):
        brightness = float(rng.uniform(args.bright_lo, args.bright_hi))
        gains = tuple(float(v) for v in rng.uniform(1 - args.wb, 1 + args.wb, 3))
        data = generate(1000 + s, brightness=brightness, gains=gains, p_touch=args.p_touch, extras=False)
        empty = cctv_degrade(static_background(), 960, brightness, gains) if args.with_empty else None
        dets, info = finder.find(data["scene"], empty)
        c, w, m, e, matched = score(dets, data["truth"], info["scale"])
        tot["fruit"] += len(data["truth"])
        tot["correct"] += c
        tot["wrong_label"] += w
        tot["missed"] += m
        tot["extra"] += e
        tot["perfect"] += int(w == 0 and m == 0 and e == 0)
        tot["unknown"] += sum(d.label == "unknown" for d in dets)
        times.append(info["ms"]["total"])
        for d in matched:
            true_d.append(d.distances[d.label])
            other_d.append(min(v for k, v in d.distances.items() if k != d.label))
        unknown_d += [min(d.distances.values()) for d in dets if d.label == "unknown"]
        if w or m or e:
            bad.append((1000 + s, brightness, w, m, e))
            if args.save_failures:
                os.makedirs(args.save_failures, exist_ok=True)
                cv2.imwrite(os.path.join(args.save_failures, f"seed{1000 + s}.jpg"),
                            draw_result(info["frame"], dets, finder.names))

    # the empty belt must give zero detections
    empty_hits, empty_frames = 0, 40
    for _ in range(empty_frames):
        brightness = float(rng.uniform(args.bright_lo, args.bright_hi))
        gains = tuple(float(v) for v in rng.uniform(1 - args.wb, 1 + args.wb, 3))
        empty_frame = generate(args.ref_seed, brightness=brightness, gains=gains)["empty"]
        empty = cctv_degrade(static_background(), 960, brightness, gains) if args.with_empty else None
        dets, _ = finder.find(empty_frame, empty)
        empty_hits += sum(d.label != "unknown" for d in dets)

    if verbose:
        n = tot["fruit"]
        found = tot["correct"] + tot["wrong_label"]
        print(f"method: split={cfg.split}, dome={'on' if cfg.use_dome else 'off'}, "
              f"lock+gate={'on' if args.with_empty else 'off'}")
        print(f"scenes: {args.scenes}   fruit: {n}   brightness x{args.bright_lo}-{args.bright_hi}   "
              f"white-balance drift +-{100 * args.wb:.0f}%   touching probability {args.p_touch}")
        print(f"  found and correctly labelled : {tot['correct']:5d}  ({100 * tot['correct'] / n:.1f}%)")
        print(f"  found but wrong label        : {tot['wrong_label']:5d}")
        print(f"  missed (incl. merged pairs)  : {tot['missed']:5d}")
        print(f"  extra detections             : {tot['extra']:5d}")
        print(f"  scenes with everything right : {tot['perfect']:5d}  ({100 * tot['perfect'] / args.scenes:.1f}%)")
        print(f"  regions rejected as unknown  : {tot['unknown']:5d}")
        print(f"  detections on the EMPTY belt : {empty_hits:5d}  (in {empty_frames} empty frames)")
        if true_d:
            print(f"  distance to the right product: median {np.median(true_d):.2f}, worst {np.max(true_d):.2f}")
            print(f"  distance to the wrong product: closest {np.min(other_d):.2f}")
        if unknown_d:
            print(f"  rejected regions, distance   : closest {np.min(unknown_d):.2f} "
                  f"(threshold {cfg.match_thresh:.2f})")
        print(f"  time per frame, 1 thread     : median {np.median(times):.1f} ms, "
              f"95th pct {np.percentile(times, 95):.1f} ms")
        if bad:
            print("  failing scenes (seed, brightness, wrong, missed, extra): "
                  + ", ".join(f"{s}:{b:.2f}:{w}/{m}/{e}" for s, b, w, m, e in bad[:12])
                  + (" ..." if len(bad) > 12 else ""))
    return tot, empty_hits


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenes", type=int, default=300)
    ap.add_argument("--ref-seed", type=int, default=3)
    ap.add_argument("--p-touch", type=float, default=0.5)
    ap.add_argument("--bright-lo", type=float, default=0.8)
    ap.add_argument("--bright-hi", type=float, default=1.15)
    ap.add_argument("--wb", type=float, default=0.0,
                    help="white-balance drift: each colour channel is scaled by 1 +- this")
    ap.add_argument("--save-failures", default=None)
    ap.add_argument("--with-empty", action="store_true", help="give the finder empty frames (gate and lock)")
    ap.add_argument("--v1", action="store_true", help="version 1: neck split, no dome check")
    ap.add_argument("--split", choices=("hough", "disks", "neck"), default=None)
    ap.add_argument("--no-dome", action="store_true")
    for name in ("neck_ratio", "match_thresh", "hole_ratio"):
        ap.add_argument("--" + name.replace("_", "-"), type=float, default=None)
    for name in ("work_width", "close_k", "vote_thresh", "h_bins", "s_bins"):
        ap.add_argument("--" + name.replace("_", "-"), type=int, default=None)
    args = ap.parse_args()
    cv2.setNumThreads(1)
    cfg = Config()
    if args.v1:
        cfg.split, cfg.use_dome, args.with_empty = "neck", False, False
    if args.split:
        cfg.split = args.split
    if args.no_dome:
        cfg.use_dome = False
    for name in ("neck_ratio", "match_thresh", "hole_ratio", "work_width", "close_k", "vote_thresh", "h_bins", "s_bins"):
        if getattr(args, name) is not None:
            setattr(cfg, name, getattr(args, name))
    run(args, cfg)


if __name__ == "__main__":
    main()
