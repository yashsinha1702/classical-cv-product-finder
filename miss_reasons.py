#!/usr/bin/env python3
"""Why was each must-find fruit missed? For one method, over the Blender test frames."""
import argparse, json, math, os, collections
import cv2, numpy as np
from eval_real import build_methods, FRUIT, MUST_VISIBLE

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="blender/data")
ap.add_argument("--method", default="disks + lock + gate + dome")
args = ap.parse_args()
idx = json.load(open(os.path.join(args.data, "index.json")))
ms = {cam: build_methods(idx, args.data, cam)[args.method] for cam in idx["reference"]}
why = collections.Counter()
examples = collections.defaultdict(list)
from eval_real import CORRECTION_FRAMES
skip = {n for v in CORRECTION_FRAMES.values() for n in v}
for rec in idx["scenes"]:
    if rec["name"].replace("_wb", "") in skip:
        continue
    frame = cv2.imread(os.path.join(args.data, rec["image"]))
    empty = cv2.imread(os.path.join(args.data, idx["empty"][f"{rec['cam']}_{rec['light']}"]))
    dets, info = ms[rec["cam"]].run(frame, empty)
    for g in rec["objects"]:
        if g["label"] not in FRUIT or g.get("visible", 1) < MUST_VISIBLE:
            continue
        near = sorted(dets, key=lambda d: math.hypot(d.center[0] - g["cx"], d.center[1] - g["cy"]))
        hit = [d for d in near if math.hypot(d.center[0] - g["cx"], d.center[1] - g["cy"]) <= 0.6 * g["r"]]
        if hit and hit[0].label == g["label"]:
            continue
        if hit and hit[0].label in FRUIT:
            k = f"labelled {hit[0].label} (it is {g['label']})"
        elif hit:
            r = hit[0].reason
            k = ("rejected: colour" if r.startswith("closest") else "rejected: dome" if "dome" in r
                 else "rejected: size" if "size" in r else "rejected: " + r[:30])
        else:
            inside = [d for d in dets if cv2.pointPolygonTest(d.contour, (float(g["cx"]), float(g["cy"])), False) >= 0]
            k = "inside another detection (merged)" if inside else "not found by the search"
        why[k] += 1
        examples[k].append((rec["name"], g["label"], g.get("visible"), round(g["r"], 1)))
for k, n in why.most_common():
    print(f"{n:4d}  {k}   e.g. {examples[k][:3]}")
