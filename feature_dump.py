#!/usr/bin/env python3
"""
For every region the final method labels as a product, record shape and texture numbers
and what the region really is (the product, a look-alike, a distractor, the background).
Used to see which cue, if any, separates real products from look-alikes, on the design
splits only (kitchen dev locations, Blender design frames).

Usage: python feature_dump.py --out features_dev.json
"""
import argparse
import json
import math
import os

import cv2
import numpy as np

import eval_real
import methods
from detect import Config, ProductFinder
from dev_eval import KITCHEN_DEV, KITCHEN_IMG, KITCHEN_META, blender_split
from eval_kitchen import inside, load as load_kitchen, pick_references

DATA = "blender/data"


def lbp_codes(grey):
    """Uniform local binary patterns, 8 neighbours at radius 1: 0..8 = uniform codes by number
    of bright neighbours, 9 = everything else."""
    g = grey.astype(np.int16)
    c = g[1:-1, 1:-1]
    nb = [g[0:-2, 0:-2], g[0:-2, 1:-1], g[0:-2, 2:], g[1:-1, 2:], g[2:, 2:], g[2:, 1:-1], g[2:, 0:-2], g[1:-1, 0:-2]]
    bits = np.stack([(n >= c) for n in nb], 0).astype(np.uint8)
    ones = bits.sum(0)
    trans = (bits != np.roll(bits, 1, axis=0)).sum(0)
    code = np.where(trans <= 2, ones, 9).astype(np.uint8)
    return cv2.copyMakeBorder(code, 1, 1, 1, 1, cv2.BORDER_REPLICATE)


def lbp_hist(codes, mask):
    h = np.bincount(codes[mask > 0].ravel(), minlength=10).astype(np.float64)
    return h / max(1.0, h.sum())


def bhatt(a, b):
    return float(math.sqrt(max(0.0, 1.0 - float(np.sum(np.sqrt(a * b))))))


def features(d, frame, codes, ref_lbp, ref_area):
    H, W = frame.shape[:2]
    m = np.zeros((H, W), np.uint8)
    cv2.drawContours(m, [d.contour], -1, 255, -1)
    ys, xs = np.nonzero(m)
    if len(xs) < 10:
        return None
    cov = np.cov(np.vstack([xs, ys]).astype(np.float64))
    ev = np.sort(np.linalg.eigvalsh(cov))
    elong = float(math.sqrt(ev[1] / max(ev[0], 1e-6)))
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    v, s = hsv[..., 2][m > 0], hsv[..., 1][m > 0]
    spec = float(np.mean((v > 230) & (s < 70)))
    lbp = lbp_hist(codes, m)
    return dict(colour=float(d.distances[d.label]), roundness=d.roundness, solidity=d.solidity,
                elong=elong, size=float(d.area / ref_area), dome=d.dome, spec=spec,
                texture=bhatt(lbp, ref_lbp[d.label]), ent=float(-(lbp[lbp > 0] * np.log(lbp[lbp > 0])).sum()))


def example_lbp(photo, boxes, finder):
    out = {}
    for name, (x, y, w, h) in boxes:
        sc = min(1.0, finder.cfg.work_width / photo.shape[1])
        img = finder._resize(photo)
        if finder.lock is not None:
            img = finder.lock.apply(img)
        x, y, w, h = (int(round(v * sc)) for v in (x, y, w, h))
        crop = img[max(0, y):y + h, max(0, x):x + w]
        codes = lbp_codes(cv2.cvtColor(cv2.GaussianBlur(crop, (finder.cfg.blur, finder.cfg.blur), 0), cv2.COLOR_BGR2GRAY))
        ell = np.zeros(codes.shape, np.uint8)
        cv2.ellipse(ell, (codes.shape[1] // 2, codes.shape[0] // 2), (int(codes.shape[1] * 0.45), int(codes.shape[0] * 0.45)), 0, 0, 360, 255, -1)
        out.setdefault(name, []).append(lbp_hist(codes, ell))
    return {k: np.mean(v, axis=0) for k, v in out.items()}


def kitchen(rows, which):
    photos = load_kitchen(KITCHEN_IMG, KITCHEN_META)
    refs = pick_references(photos)
    for loc, ref in refs.items():
        if (loc in KITCHEN_DEV) != (which == "dev"):
            continue
        f = ProductFinder(Config(use_lock=False, use_gate=False, shape_check=True, texture_check=True, elong_max=99.0, texture_max=9.0))
        boxes = [(n, b) for n, b in ref["boxes"] if n in ("apple", "orange")]
        for n, b in boxes:
            f.enroll_from(n, ref["img"], b)
        ref_lbp = example_lbp(ref["img"], boxes, f)
        for p in photos:
            if p["location"] != loc or p is ref:
                continue
            dets, info = f.find(p["img"])
            frame = info["frame"]
            codes = lbp_codes(cv2.cvtColor(cv2.GaussianBlur(frame, (5, 5), 0), cv2.COLOR_BGR2GRAY))
            sc = info["scale"]
            gts = [(n, tuple(v * sc for v in b)) for n, b in p["boxes"]]
            for d in dets:
                if d.label not in ("apple", "orange"):
                    continue
                fe = features(d, frame, codes, ref_lbp, float(np.mean(f._areas[d.label])))
                if fe is None:
                    continue
                hit = [n for n, b in gts if inside(d.center, b)]
                truth = "product" if d.label in hit else (hit[0] if hit else "background")
                rows.append(dict(set="kitchen", image=p["name"], label=d.label, truth=truth, tex_v=d.texture, elong_v=d.elong, **fe))


def blender(rows, which):
    idx = json.load(open(os.path.join(DATA, "index.json")))
    skip = {n for names in eval_real.CORRECTION_FRAMES.values() for n in names}
    finders = {}
    for cam, ref in idx["reference"].items():
        lock = methods.ColourLock(cv2.imread(os.path.join(DATA, idx["empty"][f"{cam}_L1"])))
        f = methods.HoughFinder(cfg=Config(shape_check=True, texture_check=True, elong_max=99.0, texture_max=9.0), lock=lock, gate=True, dome=True)
        img = cv2.imread(os.path.join(DATA, ref["image"]))
        boxes = list(ref["boxes"].items())
        for n, b in boxes:
            f.enroll_from(n, img, b)
        finders[cam] = (f, example_lbp(img, boxes, f))
    for rec in idx["scenes"]:
        if rec["name"].replace("_wb", "") in skip or blender_split(rec["name"]) != which:
            continue
        frame = cv2.imread(os.path.join(DATA, rec["image"]))
        mask = cv2.imread(os.path.join(DATA, rec["mask"]), cv2.IMREAD_GRAYSCALE)
        empty = cv2.imread(os.path.join(DATA, idx["empty"][f"{rec['cam']}_{rec['light']}"]))
        f, ref_lbp = finders[rec["cam"]]
        dets, info = f.run(frame, empty)
        work = info["frame"]
        codes = lbp_codes(cv2.cvtColor(cv2.GaussianBlur(work, (5, 5), 0), cv2.COLOR_BGR2GRAY))
        gts = {i + 1: o for i, o in enumerate(rec["objects"])}
        for d in dets:
            if d.label not in ("apple", "orange"):
                continue
            fe = features(d, work, codes, ref_lbp, float(np.mean(f._areas[d.label])))
            if fe is None:
                continue
            oid = eval_real.object_at(mask, *d.center)
            if oid in eval_real.DYNAMIC:
                truth = eval_real.DYNAMIC[oid]
            elif oid in eval_real.STATIC:
                truth = "static prop"
            elif oid == 0:
                truth = "belt"
            else:
                g = next((o for o in rec["objects"] if o.get("id") == oid), None)
                lab = g["label"] if g else None
                truth = "product" if lab == d.label else (f"other fruit ({lab})" if lab else "fruit?")
            rows.append(dict(set="blender", image=rec["name"], label=d.label, truth=truth, tex_v=d.texture, elong_v=d.elong, **fe))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="features_dev.json")
    ap.add_argument("--which", default="dev", help="dev (kitchen dev + Blender design) or test")
    a = ap.parse_args()
    cv2.setNumThreads(1)
    rows = []
    kitchen(rows, "dev" if a.which == "dev" else "test")
    blender(rows, "design" if a.which == "dev" else "check")
    json.dump(rows, open(a.out, "w"))
    print(len(rows), "regions")


if __name__ == "__main__":
    main()
