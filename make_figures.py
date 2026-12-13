#!/usr/bin/env python3
"""
Figures for the write-up: what the Blender test frames look like, and version 1 against the
best variant on hard frames.

Usage:
  python make_figures.py --renders blender/renders --data blender/data --out blender/figures
"""
import argparse
import json
import os

import cv2
import numpy as np

from detect import draw_result
from eval_real import build_methods


def label(img, text):
    out = img.copy()
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
    y = out.shape[0] - 12
    cv2.rectangle(out, (0, y - th - 12), (tw + 20, out.shape[0]), (0, 0, 0), -1)
    cv2.putText(out, text, (10, y - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--renders", default="blender/renders")
    ap.add_argument("--data", default="blender/data")
    ap.add_argument("--out", default="blender/figures")
    ap.add_argument("--best", default="disks + lock + gate + dome")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    idx = json.load(open(os.path.join(args.data, "index.json")))
    q = [cv2.IMWRITE_JPEG_QUALITY, 88]

    # 1. clean render next to the CCTV version of the same frame
    name = "A_touch_L1_s1"
    clean = cv2.imread(os.path.join(args.renders, name + ".png"))
    cctv = cv2.imread(os.path.join(args.data, name + ".jpg"))
    fig = np.hstack([label(clean, "Blender render"), label(cctv, "same frame after the CCTV step")])
    cv2.imwrite(os.path.join(args.out, "render_vs_cctv.jpg"), cv2.resize(fig, None, fx=0.75, fy=0.75,
                interpolation=cv2.INTER_AREA), q)

    # 2. the test conditions
    tiles = [("A_pile_L2_s1", "near camera, pile, warm side light"),
             ("A_touch_L3_s1", "near camera, touching, dim spotlight"),
             ("B_touch_L1_s1", "far camera, touching, cool overhead"),
             ("A_spread_L1_s1_wb", "near camera, white-balance drift")]
    imgs = [label(cv2.imread(os.path.join(args.data, n + ".jpg")), t) for n, t in tiles]
    grid = np.vstack([np.hstack(imgs[:2]), np.hstack(imgs[2:])])
    cv2.imwrite(os.path.join(args.out, "conditions.jpg"), cv2.resize(grid, None, fx=0.75, fy=0.75,
                interpolation=cv2.INTER_AREA), q)

    # 3. version 1 against the best variant on hard frames
    methods = {cam: build_methods(idx, args.data, cam) for cam in idx["reference"]}
    for name in ("A_pile_L2_s1", "A_touch_L3_s1", "B_pile_L1_s1"):
        rec = next(r for r in idx["scenes"] if r["name"] == name)
        frame = cv2.imread(os.path.join(args.data, rec["image"]))
        empty = cv2.imread(os.path.join(args.data, idx["empty"][f"{rec['cam']}_{rec['light']}"]))
        row = []
        for m, title in (("v1", "version 1"), (args.best, "best variant")):
            dets, info = methods[rec["cam"]][m].run(frame, empty)
            row.append(label(draw_result(frame, dets, ["apple", "orange"]), title))
        n_true = {k: sum(o["label"] == k for o in rec["objects"]) for k in ("apple", "orange")}
        both = np.hstack(row)
        cv2.putText(both, f"truth: apple {n_true['apple']}, orange {n_true['orange']}", (both.shape[1] // 2 + 10, 58),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.imwrite(os.path.join(args.out, f"compare_{name}.jpg"), cv2.resize(both, None, fx=0.75, fy=0.75,
                    interpolation=cv2.INTER_AREA), q)
    print("figures in", args.out)


if __name__ == "__main__":
    main()
