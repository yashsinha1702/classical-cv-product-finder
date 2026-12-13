#!/usr/bin/env python3
"""
Camera shake: the empty frame and the scene are taken a few pixels apart, as with a propped
phone or a vibrating CCTV mount. Each scored Blender frame's empty frame is shifted by a
random direction of the given size; the scene and its ground truth stay put. The final method
is scored with and without lining the empty frame up first (Config.align_empty).

Usage: python shake_test.py --shifts 0,1,2,4
"""
import argparse
import dataclasses
import json
import math
import os
from collections import Counter

import cv2
import numpy as np

import eval_real
import methods
from detect import Config

DATA = "blender/data"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shifts", default="0,1,2,4")
    ap.add_argument("--rotate", type=float, default=0.0, help="also rotate by up to this many degrees")
    a = ap.parse_args()
    cv2.setNumThreads(1)
    idx = json.load(open(os.path.join(DATA, "index.json")))
    skip = {n for names in eval_real.CORRECTION_FRAMES.values() for n in names}
    scenes = [r for r in idx["scenes"] if r["name"].replace("_wb", "") not in skip]
    frames = {r["name"]: (cv2.imread(os.path.join(DATA, r["image"])),
                          cv2.imread(os.path.join(DATA, r["mask"]), cv2.IMREAD_GRAYSCALE),
                          cv2.imread(os.path.join(DATA, idx["empty"][f"{r['cam']}_{r['light']}"]))) for r in scenes}
    for s in [float(v) for v in a.shifts.split(",")]:
        for align in (False, True):
            finders = {}
            for cam, ref in idx["reference"].items():
                lock = methods.ColourLock(cv2.imread(os.path.join(DATA, idx["empty"][f"{cam}_L1"])))
                f = methods.HoughFinder(cfg=dataclasses.replace(Config(), align_empty=align), lock=lock, gate=True, dome=True)
                img = cv2.imread(os.path.join(DATA, ref["image"]))
                for label, box in ref["boxes"].items():
                    f.enroll_from(label, img, box)
                finders[cam] = f
            rng = np.random.default_rng(7)
            tot, errs = Counter(), []
            for r in scenes:
                frame, mask, empty = frames[r["name"]]
                ang = rng.uniform(0, 2 * math.pi)
                dx, dy = s * math.cos(ang), s * math.sin(ang)
                rot = rng.uniform(-a.rotate, a.rotate)
                h, w = empty.shape[:2]
                m = cv2.getRotationMatrix2D((w / 2, h / 2), rot, 1.0)
                m[0, 2] += dx
                m[1, 2] += dy
                moved = cv2.warpAffine(empty, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                dets, info = finders[r["cam"]].run(frame, moved)
                if align:
                    errs.append(info["ms"]["prepare"])
                tot.update(eval_real.score(r, dets, mask))
            n = len(scenes)
            print(f"shift {s:3.1f} px  rotate<={a.rotate:.1f} deg  align {'on ' if align else 'off'}  found {100 * tot['found'] / tot['must']:5.1f}%  "
                  f"wrong {tot['wrong']:3d}  extra/frame {tot['extra'] / n:5.2f}  belt hits {tot['extra_belt']:3d}  "
                  + (f"prepare median {np.median(errs):.1f} ms" if errs else ""), flush=True)


if __name__ == "__main__":
    main()
