#!/usr/bin/env python3
"""
Score detector variants on the CCTV-style Blender frames against their ground truth.

Protocol, as a real deployment would run:
  * setup, once per camera: one empty frame and one reference photo (one apple, one orange)
    taken under the setup lighting (L1). The reference crops are the only product input.
  * every test frame is then searched with no further help. Gated methods also get an
    empty frame under the current lighting: a background model that keeps itself up to date.

A detection counts as a find when its centre lies within 60% of a fruit's radius from the
fruit's true centre. Fruit with less than 35% visible (hidden behind others) are "hard":
finding them is a bonus, missing them is not penalised. Every extra detection is traced to
what it landed on: part of a fruit (duplicate), a dynamic distractor (glove, tape roll), a
static prop (tote, box, extinguisher, crate, tape), or the bare belt.

Usage:
  python eval_real.py --data blender/data --out blender/results
"""
import argparse
import json
import math
import os
import time
from collections import Counter, defaultdict

import cv2
import numpy as np

from detect import draw_result
from methods import ColourLock, DiskFinder, Discovery, GatedFinder, HoughFinder

FRUIT = ("apple", "orange")
MUST_VISIBLE = 0.35
DYNAMIC = {31: "glove", 32: "tape roll"}
STATIC = {41: "tote", 42: "cardboard", 43: "extinguisher", 44: "crate", 45: "hazard tape"}
METHODS = ("v1", "v1 + colour lock", "v1 + empty-frame gate", "v1 + lock + gate", "v1 + lock + gate + dome",
           "disks + lock + gate", "disks + lock + gate + dome", "hough + lock + gate + dome",
           "discovery (no reference)", "disks + lock + gate + dome + corrections",
           "hough + lock + gate + dome + corrections")
# frames where a person corrects the system once at setup; excluded from every score
CORRECTION_FRAMES = {"A": ("A_spread_L1_s0", "A_touch_L1_s0"), "B": ("B_spread_L1_s0",)}


def build_methods(idx, data, cam):
    ref = idx["reference"][cam]
    img = cv2.imread(os.path.join(data, ref["image"]))
    setup_empty = cv2.imread(os.path.join(data, idx["empty"][f"{cam}_L1"]))
    lock = ColourLock(setup_empty)

    def enrol(f):
        for label, box in ref["boxes"].items():
            f.enroll_from(label, img, box)              # applies the finder's colour lock, if any
        return f
    def corrected(cls):
        """Run the variant on the setup frames; every fruit it missed or mislabelled is
        clicked by a person and added as one more example of its true product."""
        f = enrol(cls(lock=lock, gate=True, dome=True))
        added = 0
        for name in CORRECTION_FRAMES[cam]:
            rec = next(r for r in idx["scenes"] if r["name"] == name)
            frame = cv2.imread(os.path.join(data, rec["image"]))
            empty = cv2.imread(os.path.join(data, idx["empty"][f"{cam}_{rec['light']}"]))
            dets, _ = f.run(frame, empty)
            for g in rec["objects"]:
                if g["label"] not in FRUIT or g.get("visible", 1) < 0.8:
                    continue
                ok = any(d.label == g["label"] and math.hypot(d.center[0] - g["cx"], d.center[1] - g["cy"])
                         <= 0.6 * g["r"] for d in dets)
                if not ok:
                    x, y, w, h = g["bbox"]
                    m = int(round(0.12 * max(w, h)))
                    f.enroll_from(g["label"], frame, (max(0, x - m), max(0, y - m), w + 2 * m, h + 2 * m))
                    added += 1
        f.corrections = added
        return f

    return {
        "disks + lock + gate + dome + corrections": corrected(DiskFinder),
        "hough + lock + gate + dome + corrections": corrected(HoughFinder),
        "v1": enrol(GatedFinder()),
        "v1 + colour lock": enrol(GatedFinder(lock=lock)),
        "v1 + empty-frame gate": enrol(GatedFinder(gate=True)),
        "v1 + lock + gate": enrol(GatedFinder(lock=lock, gate=True)),
        "v1 + lock + gate + dome": enrol(GatedFinder(lock=lock, gate=True, dome=True)),
        "disks + lock + gate": enrol(DiskFinder(lock=lock, gate=True)),
        "disks + lock + gate + dome": enrol(DiskFinder(lock=lock, gate=True, dome=True)),
        "hough + lock + gate + dome": enrol(HoughFinder(lock=lock, gate=True, dome=True)),
        "discovery (no reference)": Discovery(lock=lock),
    }


def object_at(mask, x, y):
    h, w = mask.shape
    x, y = int(round(min(max(x, 0), w - 1))), int(round(min(max(y, 0), h - 1)))
    if mask[y, x]:
        return int(mask[y, x])
    win = mask[max(0, y - 3):y + 4, max(0, x - 3):x + 4].ravel()
    win = win[win > 0]
    return int(Counter(win.tolist()).most_common(1)[0][0]) if len(win) else 0


def name_types(dets, gts):
    """Discovery outputs 'type0', 'type1'...: a person names each type once. Simulated by
    the majority true label of the fruit each type's members sit on."""
    votes = defaultdict(Counter)
    for d in dets:
        if d.label.startswith("type"):
            best = min(gts, key=lambda g: math.hypot(d.center[0] - g["cx"], d.center[1] - g["cy"]), default=None)
            if best and math.hypot(d.center[0] - best["cx"], d.center[1] - best["cy"]) <= 0.6 * best["r"]:
                votes[d.label][best["label"]] += 1
            else:
                votes[d.label]["unknown"] += 1
    names = {t: c.most_common(1)[0][0] for t, c in votes.items()}
    for d in dets:
        if d.label.startswith("type"):
            d.label = names.get(d.label, "unknown")
    return len(names)


def score(rec, dets, mask):
    gts = [o for o in rec["objects"] if o["label"] in FRUIT]
    acc = [d for d in dets if d.label in FRUIT]
    pairs = []
    for i, d in enumerate(acc):
        for j, g in enumerate(gts):
            dist = math.hypot(d.center[0] - g["cx"], d.center[1] - g["cy"])
            if dist <= 0.6 * g["r"]:
                pairs.append((dist, i, j))
    used_d, match = set(), {}
    for dist, i, j in sorted(pairs):
        if i in used_d or j in match:
            continue
        used_d.add(i)
        match[j] = i
    r = Counter()
    for j, g in enumerate(gts):
        must = g.get("visible", 1.0) >= MUST_VISIBLE
        r["must" if must else "hard"] += 1
        if j in match:
            if acc[match[j]].label != g["label"]:
                r["wrong"] += 1
            elif must:
                r["found"] += 1
            else:
                r["hard_found"] += 1
        elif must:
            r["missed"] += 1
    for i, d in enumerate(acc):
        if i in used_d:
            continue
        oid = object_at(mask, *d.center)
        kind = ("duplicate" if 1 <= oid <= 16 else "distractor" if oid in DYNAMIC
                else "static prop" if oid in STATIC else "belt")
        r["extra"] += 1
        r["extra_" + kind] += 1
    exact = all(sum(g["label"] == lab for g in gts) == sum(d.label == lab for d in acc) for lab in FRUIT)
    r["count_exact"] = int(exact)
    r["perfect"] = int(r["wrong"] == 0 and r["missed"] == 0 and r["extra"] == 0)
    return r


def subsets(rec):
    s = ["all"]
    if rec["wb_drift"]:
        s.append("white-balance drift")
    else:
        s.append(f"camera {rec['cam']}" if rec["cam"] == "B" else f"near camera, {rec['layout']}")
        s.append({"L1": "cool overhead light", "L2": "warm side light", "L3": "dim spotlight"}[rec["light"]])
    if rec["distractors"]:
        s.append("with glove and tape roll")
    return s


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="blender/data")
    ap.add_argument("--out", default="blender/results")
    ap.add_argument("--methods", default=",".join(METHODS))
    ap.add_argument("--save-images", action="store_true")
    args = ap.parse_args()
    cv2.setNumThreads(1)
    os.makedirs(args.out, exist_ok=True)
    idx = json.load(open(os.path.join(args.data, "index.json")))
    wanted = args.methods.split(",")
    per_cam = {cam: build_methods(idx, args.data, cam) for cam in idx["reference"]}
    for cam, ms in per_cam.items():
        for name in ("disks + lock + gate + dome + corrections", "hough + lock + gate + dome + corrections"):
            print(f"camera {cam}, {name}: {ms[name].corrections} fruit corrected by hand on the setup frames")
    skip = {n for names in CORRECTION_FRAMES.values() for n in names}
    rows = []
    for rec in idx["scenes"]:
        if rec["name"].replace("_wb", "") in skip:
            continue
        frame = cv2.imread(os.path.join(args.data, rec["image"]))
        mask = cv2.imread(os.path.join(args.data, rec["mask"]), cv2.IMREAD_GRAYSCALE)
        empty_now = cv2.imread(os.path.join(args.data, idx["empty"][f"{rec['cam']}_{rec['light']}"]))
        for name in wanted:
            m = per_cam[rec["cam"]][name]
            t0 = time.perf_counter()
            dets, info = m.run(frame, empty_now)
            ms = (time.perf_counter() - t0) * 1e3
            types = name_types(dets, [o for o in rec["objects"] if o["label"] in FRUIT]) \
                if name.startswith("discovery") else None
            r = score(rec, dets, mask)
            rows.append(dict(scene=rec["name"], method=name, ms=round(ms, 1), types=types,
                             subsets=subsets(rec), **r))
            if args.save_images:
                img = draw_result(info["frame"], dets, list(FRUIT))
                cv2.imwrite(os.path.join(args.out, f"{rec['name']}__{name.replace(' ', '_')}.jpg"), img,
                            [cv2.IMWRITE_JPEG_QUALITY, 88])
    with open(os.path.join(args.out, "rows.json"), "w") as f:
        json.dump(rows, f)
    report(rows, wanted)


def report(rows, wanted):
    groups = []
    for r in rows:
        for s in r["subsets"]:
            if s not in groups:
                groups.append(s)
    for g in groups:
        print(f"\n== {g} ==")
        print(f"{'method':26s} {'frames':>6s} {'found':>11s} {'wrong':>5s} {'missed':>6s} {'extra':>5s} "
              f"{'(dup/distr/prop/belt)':>21s} {'perfect':>8s} {'count ok':>8s} {'ms':>6s}")
        for name in wanted:
            sel = [r for r in rows if r["method"] == name and g in r["subsets"]]
            if not sel:
                continue
            t = Counter()
            for r in sel:
                t.update({k: v for k, v in r.items() if isinstance(v, int) and not isinstance(v, bool)})
            n = len(sel)
            ex = f"{t['extra_duplicate']}/{t['extra_distractor']}/{t['extra_static prop']}/{t['extra_belt']}"
            print(f"{name:26s} {n:6d} {t['found']:4d}/{t['must']:<4d}{100 * t['found'] / max(1, t['must']):3.0f}% "
                  f"{t['wrong']:5d} {t['missed']:6d} {t['extra']:5d} {ex:>21s} "
                  f"{100 * t['perfect'] / n:7.0f}% {100 * t['count_exact'] / n:7.0f}% "
                  f"{np.median([r['ms'] for r in sel]):6.0f}")


if __name__ == "__main__":
    main()
