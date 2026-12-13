#!/usr/bin/env python3
"""
Score one set of Config options on the design and check splits of every test set.

Splits, fixed on 12 Dec 2026 before any of the new options were tried:
  blender:design   near camera seeds s0-s1, far camera seed s0      (27 scored frames)
  blender:check    near camera seeds s2-s3, far camera seed s1      (33 scored frames)
  fsc:dev          FSC-147 train + val photos of the subset, ordinary kind (176)
  fsc:test         FSC-147 test photos of the subset, ordinary kind (104)
  fsc:dense-dev / fsc:dense-test   the same for the dense photos
  kitchen:dev      Kitchen Counter and Wooden Table (46 test photos)
  kitchen:test     Fridge or Shelf, Grocery Bag or Basket, Chopping Board or Plate (69)
  synth            synthetic scenes with empty frames (--synth-scenes, default 100)

The final method was chosen earlier on all 60 Blender frames, so blender:check is held out
only for the options tried from 12 Dec on. New options are designed on the design/dev
splits; the check/test splits are run once per finished option.

Usage:
  python dev_eval.py --name pile-edges --opts '{"hough_src": "image"}' \
      --sets blender:design,fsc:dev,kitchen:dev,synth
Each set appends one JSON line to dev_log.jsonl and prints a one-line summary.
"""
import argparse
import dataclasses
import json
import math
import os
import time
from argparse import Namespace
from collections import Counter

import cv2
import numpy as np

import eval_real
import methods
import stress_test
from detect import Config, ProductFinder
from eval_fsc147 import boxes_of, match
from eval_kitchen import load as load_kitchen, pick_references, score as score_kitchen

BLENDER = "blender/data"
FSC_IMG, FSC_ANN, FSC_LIST = "data/fsc147_img", "data/fsc147_ann", "fsc147_subset.txt"
KITCHEN_IMG, KITCHEN_META = "data/kitchen_img", "data/kitchen_ann/metadata.jsonl"
KITCHEN_DEV = ("Kitchen Counter", "Wooden Table")


def blender_split(name):
    cam, seed = name[0], name.split("_")[3]
    if cam == "A":
        return "design" if seed in ("s0", "s1") else "check"
    return "design" if seed == "s0" else "check"


def finder_class(split):
    return type("Finder", (methods.GatedFinder,), {"split": split})


def run_blender(opts, which):
    idx = json.load(open(os.path.join(BLENDER, "index.json")))
    split = opts.get("split", "hough")
    base = {k: v for k, v in opts.items() if k != "split"}
    finders = {}
    for cam, ref in idx["reference"].items():
        img = cv2.imread(os.path.join(BLENDER, ref["image"]))
        lock = methods.ColourLock(cv2.imread(os.path.join(BLENDER, idx["empty"][f"{cam}_L1"])))
        f = finder_class(split)(cfg=dataclasses.replace(Config(), **base), lock=lock, gate=True,
                                dome=opts.get("use_dome", True))
        for label, box in ref["boxes"].items():
            f.enroll_from(label, img, box)
        finders[cam] = f
    skip = {n for names in eval_real.CORRECTION_FRAMES.values() for n in names}
    tot, ms, n = Counter(), [], 0
    for rec in idx["scenes"]:
        if rec["name"].replace("_wb", "") in skip or (which != "all" and blender_split(rec["name"]) != which):
            continue
        frame = cv2.imread(os.path.join(BLENDER, rec["image"]))
        mask = cv2.imread(os.path.join(BLENDER, rec["mask"]), cv2.IMREAD_GRAYSCALE)
        empty = cv2.imread(os.path.join(BLENDER, idx["empty"][f"{rec['cam']}_{rec['light']}"]))
        t0 = time.perf_counter()
        dets, _ = finders[rec["cam"]].run(frame, empty)
        ms.append((time.perf_counter() - t0) * 1e3)
        tot.update(eval_real.score(rec, dets, mask))
        n += 1
    return dict(frames=n, found=round(100 * tot["found"] / tot["must"], 1), found_n=tot["found"], must=tot["must"], wrong=tot["wrong"],
                extra_per_frame=round(tot["extra"] / n, 2), distractor=tot["extra_distractor"],
                duplicate=tot["extra_duplicate"], perfect=tot["perfect"], ms=round(float(np.median(ms)), 1))


def run_fsc(opts, which):
    ann = json.load(open(os.path.join(FSC_ANN, "annotation_FSC147_384.json")))
    sp = json.load(open(os.path.join(FSC_ANN, "Train_Test_Val_FSC_147.json")))
    where = {n: k for k, v in sp.items() for n in v}
    want_kind = "dense" if which.startswith("dense") else "main"
    want_test = which.endswith("test")
    items = [l.rstrip("\n").split("\t") for l in open(FSC_LIST) if l.strip()]
    err, sq, hits, true, pred, ms, n = [], [], 0, 0, 0, [], 0
    for name, cls, kind in items:
        if kind != want_kind or where[name].startswith("test") != want_test:
            continue
        img = cv2.imread(os.path.join(FSC_IMG, name))
        a = ann[name]
        boxes = boxes_of(a)
        size = float(np.mean([(w + h) / 2 for _, _, w, h in boxes]))
        f = ProductFinder(dataclasses.replace(Config(use_lock=False, use_gate=False), **opts))
        n += 1
        true += len(a["points"])
        try:
            for b in boxes:
                f.enroll_from(cls, img, b)
        except ValueError:
            err.append(len(a["points"]))
            continue
        t0 = time.perf_counter()
        dets, info = f.find(img)
        ms.append((time.perf_counter() - t0) * 1e3)
        acc = [d for d in dets if d.label == cls]
        sc = info["scale"]
        pts = [(x * sc, y * sc) for x, y in a["points"]]
        hits += match(acc, pts, 0.5 * size * sc)
        pred += len(acc)
        err.append(abs(len(acc) - len(pts)))
        sq.append((len(acc) - len(pts)) ** 2)
    return dict(images=n, mae=round(float(np.mean(err)), 2), recall=round(hits / true, 3),
                precision=round(hits / max(1, pred), 3), ms=round(float(np.median(ms)), 1))


_KITCHEN = None


def run_kitchen(opts, which):
    global _KITCHEN
    if _KITCHEN is None:
        photos = load_kitchen(KITCHEN_IMG, KITCHEN_META)
        _KITCHEN = (photos, pick_references(photos))
    photos, refs = _KITCHEN
    found, total, wrong, ms, n = Counter(), Counter(), Counter(), [], 0
    for loc, ref in refs.items():
        if (loc in KITCHEN_DEV) != (which == "dev"):
            continue
        f = ProductFinder(dataclasses.replace(Config(use_lock=False, use_gate=False), **opts))
        for name, b in ref["boxes"]:
            if name in ("apple", "orange"):
                f.enroll_from(name, ref["img"], b)
        for p in photos:
            if p["location"] != loc or p is ref:
                continue
            t0 = time.perf_counter()
            dets, info = f.find(p["img"])
            ms.append((time.perf_counter() - t0) * 1e3)
            fo, to, wr = score_kitchen(dets, p["boxes"], info["scale"])
            found.update(fo)
            total.update(to)
            for (lab, what), k in wr.items():
                wrong[what] += k
            n += 1
    lookalike = sum(v for k, v in wrong.items() if k not in ("background", "second hit on the same fruit"))
    return dict(photos=n, apples=f"{found['apple']}/{total['apple']}", oranges=f"{found['orange']}/{total['orange']}",
                found=round(100 * (found["apple"] + found["orange"]) / (total["apple"] + total["orange"]), 1),
                wrong_per_photo=round(sum(wrong.values()) / n, 2), lookalike=lookalike,
                ms=round(float(np.median(ms)), 1))


def run_synth(opts, scenes):
    args = Namespace(ref_seed=3, scenes=scenes, bright_lo=0.8, bright_hi=1.15, wb=0.0, p_touch=0.5,
                     with_empty=True, save_failures=None)
    tot, empty_hits = stress_test.run(args, dataclasses.replace(Config(), **opts), verbose=False)
    return dict(scenes=scenes, found=round(100 * tot["correct"] / tot["fruit"], 1), wrong=tot["wrong_label"],
                missed=tot["missed"], extra=tot["extra"], perfect=tot["perfect"], empty_hits=empty_hits)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True)
    ap.add_argument("--opts", default="{}")
    ap.add_argument("--sets", default="blender:design,fsc:dev,kitchen:dev,synth")
    ap.add_argument("--synth-scenes", type=int, default=100)
    ap.add_argument("--log", default="dev_log.jsonl")
    a = ap.parse_args()
    cv2.setNumThreads(1)
    opts = json.loads(a.opts)
    for s in a.sets.split(","):
        t0 = time.time()
        kind, _, which = s.partition(":")
        if kind == "blender":
            r = run_blender(opts, which)
        elif kind == "fsc":
            r = run_fsc(opts, which)
        elif kind == "kitchen":
            r = run_kitchen(opts, which)
        elif kind == "synth":
            r = run_synth(opts, a.synth_scenes)
        else:
            raise SystemExit(f"unknown set {s}")
        line = dict(name=a.name, opts=opts, set=s, secs=round(time.time() - t0), **r)
        with open(a.log, "a") as fh:
            fh.write(json.dumps(line) + "\n")
        print(f"{a.name:28s} {s:16s} " + "  ".join(f"{k}={v}" for k, v in r.items()), flush=True)


if __name__ == "__main__":
    main()
