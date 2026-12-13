#!/usr/bin/env python3
"""Where does each annotated FSC-147 object get lost? Search, split or decide."""
import json, math, sys, collections
import cv2, numpy as np
from detect import Config, ProductFinder
from eval_fsc147 import boxes_of

imgdir, anndir, listfile, variant = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
opts = dict(final=dict(split="hough", use_dome=True), v1=dict(split="neck", use_dome=False),
            disks=dict(split="disks", use_dome=True))[variant]
ann = json.load(open(f"{anndir}/annotation_FSC147_384.json"))
items = [l.rstrip("\n").split("\t") for l in open(listfile) if l.strip()]
why = collections.Counter(); per_cls = collections.defaultdict(collections.Counter)
blob_share = []
for name, cls, kind in items:
    if kind != "main":
        continue
    img = cv2.imread(f"{imgdir}/{name}"); a = ann[name]
    f = ProductFinder(Config(use_lock=False, use_gate=False, **opts))
    try:
        for b in boxes_of(a): f.enroll_from(cls, img, b)
    except ValueError:
        why["example has no colour"] += len(a["points"]); continue
    dets, info = f.find(img, debug=True)
    sc = info["scale"]; mask = info["mask"]; H, W = mask.shape
    blob_share.append(float((mask > 0).mean()))
    size = float(np.mean([(w + h) / 2 for _, _, w, h in boxes_of(a)])) * sc
    acc = [d for d in dets if d.label == cls]
    used = set()
    for x, y in a["points"]:
        x, y = x * sc, y * sc
        best = None
        for i, d in enumerate(acc):
            dist = math.hypot(d.center[0] - x, d.center[1] - y)
            if dist <= 0.5 * size and i not in used and (best is None or dist < best[0]):
                best = (dist, i)
        if best:
            used.add(best[1]); k = "found"
        elif mask[min(H - 1, int(y)), min(W - 1, int(x))] == 0:
            k = "not in the search mask"
        else:
            inside = [d for d in dets if cv2.pointPolygonTest(d.contour, (float(x), float(y)), False) >= 0]
            if not inside:
                k = "in mask, no region"
            elif inside[0].label == cls:
                k = "merged into another detection"
            else:
                r = inside[0].reason
                k = ("rejected: size (region too big or small)" if "size" in r else
                     "rejected: dome" if "dome" in r else "rejected: colour")
        why[k] += 1; per_cls[cls][k] += 1
tot = sum(why.values())
for k, n in why.most_common():
    print(f"{n:6d}  {100 * n / tot:5.1f}%  {k}")
print("share of the image covered by the product mask: median", round(float(np.median(blob_share)), 2))
for c, cnt in per_cls.items():
    t = sum(cnt.values())
    print(f"  {c:14s} " + ", ".join(f"{k} {100 * v / t:.0f}%" for k, v in cnt.most_common(3)))
