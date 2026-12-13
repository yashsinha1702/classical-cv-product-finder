#!/usr/bin/env python3
"""
Score the one-shot finder on real photos from FSC-147, a public counting dataset.

FSC-147 fits the task's setup: every image comes with three example boxes drawn around
instances of one object class, and a dot on every instance of that class. The finder
enrols that class from the three boxes, exactly like the setup examples on a real camera,
and searches the same image. Only one class per image is annotated, so other objects of
the same colour count as false hits.

Differences from a factory camera: these are internet photos (varied angles and
backgrounds), and there is no empty frame, so the colour lock and the gate are off.

Metrics
  * count error per image (FSC-147's usual measure): mean absolute error (MAE) and root
    mean square error (RMSE)
  * localisation: a detection is a hit when its centre lies within half the mean example
    size of an annotated dot not matched yet; precision and recall follow
  * a naive baseline for the counts: predict the average count of the other images of the
    same class (shows whether the finder's counts carry information)

Usage:
  python eval_fsc147.py --images /path/to/images_384_VarV2 --ann fsc147_ann \\
      --list fsc147_subset.txt --out fsc_results
"""
import argparse
import json
import math
import os
import time
from collections import defaultdict

import cv2
import numpy as np

from detect import Config, ProductFinder, draw_result

# the rules before 13 Dec, pinned so old rows reproduce
OLD = dict(dome_ref="mean", absorb=False, match_looks="blend", colour_cut=0.0)
VARIANTS = {
    "version 1": dict(split="neck", use_dome=False, texture_check=False, pile_split=0.0, **OLD),
    "final, 11 Dec": dict(split="hough", use_dome=True, texture_check=False, pile_split=0.0, **OLD),
    "final, 12 Dec": dict(split="hough", use_dome=True, texture_check=False, pile_split=2.0, **OLD),
    "13 Dec, afternoon": dict(match_looks="blend", colour_cut=0.0),   # dome bar from the least dome-lit example, leftover pieces
    "final, 13 Dec": dict(),                       # today's defaults: + each example its own look, colour check
    "13 Dec + texture + loose": dict(texture_check=True, match_loose=0.60),
}


def boxes_of(a):
    out = []
    for b in a["box_examples_coordinates"]:
        xs, ys = [p[0] for p in b], [p[1] for p in b]
        x0, y0 = int(round(min(xs))), int(round(min(ys)))
        out.append((x0, y0, int(round(max(xs))) - x0, int(round(max(ys))) - y0))
    return out


def match(dets, points, radius):
    """Greedy one-to-one matching of detection centres to annotated dots."""
    pairs = []
    for i, d in enumerate(dets):
        for j, (px, py) in enumerate(points):
            dist = math.hypot(d.center[0] - px, d.center[1] - py)
            if dist <= radius:
                pairs.append((dist, i, j))
    used_d, used_p = set(), set()
    for _, i, j in sorted(pairs):
        if i not in used_d and j not in used_p:
            used_d.add(i)
            used_p.add(j)
    return len(used_d)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", required=True, help="folder with FSC-147 images (images_384_VarV2)")
    ap.add_argument("--ann", default="fsc147_ann", help="folder with annotation_FSC147_384.json")
    ap.add_argument("--list", default="fsc147_subset.txt", help="image<TAB>class<TAB>main|dense")
    ap.add_argument("--out", default="fsc_results")
    ap.add_argument("--save-images", type=int, default=12, help="labelled examples to save per variant")
    args = ap.parse_args()
    cv2.setNumThreads(1)
    os.makedirs(args.out, exist_ok=True)
    ann = json.load(open(os.path.join(args.ann, "annotation_FSC147_384.json")))
    items = [l.rstrip("\n").split("\t") for l in open(args.list) if l.strip()]
    rows, saved = [], defaultdict(int)
    skipped = 0
    for name, cls, kind in items:
        path = os.path.join(args.images, name)
        img = cv2.imread(path)
        if img is None or name not in ann:
            skipped += 1
            continue
        a = ann[name]
        boxes = boxes_of(a)
        size = float(np.mean([(w + h) / 2 for _, _, w, h in boxes]))
        for var, opts in VARIANTS.items():
            cfg = Config(use_lock=False, use_gate=False, **opts)
            f = ProductFinder(cfg)
            try:
                for b in boxes:
                    f.enroll_from(cls, img, b)
            except ValueError:                               # an example with almost no colour
                rows.append(dict(image=name, cls=cls, kind=kind, variant=var, true=len(a["points"]),
                                 pred=0, hits=0, ms=0.0, colourless=True))
                continue
            t0 = time.perf_counter()
            dets, info = f.find(img)
            ms = (time.perf_counter() - t0) * 1e3
            acc = [d for d in dets if d.label == cls]
            sc = info["scale"]
            pts = [(x * sc, y * sc) for x, y in a["points"]]
            hits = match(acc, pts, 0.5 * size * sc)
            rows.append(dict(image=name, cls=cls, kind=kind, variant=var, true=len(pts), pred=len(acc),
                             hits=hits, ms=round(ms, 1), colourless=False))
            if saved[var] < args.save_images and kind == "main":
                out = draw_result(info["frame"], dets, [cls])
                for x, y in pts:
                    cv2.circle(out, (int(x), int(y)), 2, (0, 0, 255), -1)
                cv2.imwrite(os.path.join(args.out, f"{cls.replace(' ', '_')}_{name[:-4]}__{var.replace(' ', '_')}.jpg"),
                            out, [cv2.IMWRITE_JPEG_QUALITY, 88])
                saved[var] += 1
    with open(os.path.join(args.out, "rows.json"), "w") as fh:
        json.dump(rows, fh)
    print(f"{len(items) - skipped} images scored, {skipped} missing")
    report(rows)


def report(rows):
    def stats(sel):
        err = [r["pred"] - r["true"] for r in sel]
        tp = sum(r["hits"] for r in sel)
        pred = sum(r["pred"] for r in sel)
        true = sum(r["true"] for r in sel)
        return dict(n=len(sel), mae=float(np.mean(np.abs(err))), rmse=float(np.sqrt(np.mean(np.square(err)))),
                    prec=tp / max(1, pred), rec=tp / max(1, true), ms=float(np.median([r["ms"] for r in sel])))

    def baseline(sel):
        """Predict the mean count of the other images of the same class."""
        by = defaultdict(list)
        for r in sel:
            by[r["cls"]].append(r)
        errs = []
        for rs in by.values():
            for r in rs:
                others = [o["true"] for o in rs if o is not r]
                if others:
                    errs.append(abs(np.mean(others) - r["true"]))
        return float(np.mean(errs)) if errs else float("nan")

    variants = list(dict.fromkeys(r["variant"] for r in rows))
    for kind in ("main", "dense"):
        sel_k = [r for r in rows if r["kind"] == kind]
        if not sel_k:
            continue
        print(f"\n== {kind} images ({'8-60' if kind == 'main' else '61-200'} objects) ==")
        print(f"{'class':14s} {'variant':14s} {'images':>6s} {'MAE':>7s} {'RMSE':>7s} {'precision':>9s} {'recall':>7s} {'ms':>5s}")
        classes = list(dict.fromkeys(r["cls"] for r in sel_k)) + ["ALL"]
        for c in classes:
            for v in variants:
                sel = [r for r in sel_k if r["variant"] == v and (c == "ALL" or r["cls"] == c)]
                if not sel:
                    continue
                s = stats(sel)
                print(f"{c:14s} {v:14s} {s['n']:6d} {s['mae']:7.1f} {s['rmse']:7.1f} {s['prec']:9.2f} {s['rec']:7.2f} {s['ms']:5.0f}")
            base = [r for r in sel_k if r["variant"] == variants[0] and (c == "ALL" or r["cls"] == c)]
            print(f"{c:14s} {'mean baseline':14s} {len(base):6d} {baseline(base):7.1f}")


if __name__ == "__main__":
    main()
