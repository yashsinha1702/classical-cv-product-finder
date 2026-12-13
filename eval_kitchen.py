#!/usr/bin/env python3
"""Edge-case test on real kitchen photos with look-alike fruit.

Data: "Kitchen Fruit & Vegetable Detection" by Oriol Morros Vilaseca (CC BY 4.0),
https://huggingface.co/datasets/omorros/kitchen-fruit-vegetable-detection
120 phone photos in one home, 5 locations x 24 photos, 2 to 8 items per photo, 14 classes,
with look-alike pairs on purpose (lemon/orange, peach/orange, tomato/apple, ...).

Protocol (fixed before running, no tuning):
  * Products: apple and orange, as in the brief.
  * Per location, the reference photo is the FIRST photo (by number) that holds both an
    apple and an orange. Every apple and orange box in it is enrolled, the way an operator
    would click the examples once. The other 23 photos of that location are the test.
  * The camera moves between photos (top-down, 45 degrees, side) and there is no empty
    frame, so the colour lock and the gate are off. That is harsher than a fixed CCTV camera.
  * A detection counts if its centre falls inside a box of the same class (one-to-one).
    A wrong hit is sorted by what it landed on: the other product, a look-alike fruit or
    vegetable (by class), the background, or a second hit on an already found fruit.

Usage:
  python3 eval_kitchen.py --images DIR --meta metadata.jsonl --out kitchen_results
"""
import argparse
import collections
import json
import os
import time

import cv2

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
PRODUCTS = ("apple", "orange")


def load(images, meta_path):
    meta = [json.loads(line) for line in open(meta_path)]
    photos = []
    for m in meta:
        img = cv2.imread(os.path.join(images, m["file_name"]))
        if max(img.shape[:2]) > 1280:                          # 12 MP originals: keep memory small
            k = 1280 / max(img.shape[:2])
            img = cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
        s = img.shape[1] / m["width"]                          # boxes are in the original pixels
        boxes = [(name, tuple(v * s for v in b))
                 for name, b in zip(m["objects"]["category_names"], m["objects"]["bbox"])]
        photos.append(dict(name=m["file_name"], img=img, boxes=boxes, location=m["location"],
                           tier=m["tier"], angle=m["angle"]))
    return photos


def pick_references(photos):
    refs = {}
    for p in sorted(photos, key=lambda p: p["name"]):
        names = [n for n, _ in p["boxes"]]
        if p["location"] not in refs and all(k in names for k in PRODUCTS):
            refs[p["location"]] = p
    return refs


def inside(pt, box):
    x, y, w, h = box
    return x <= pt[0] <= x + w and y <= pt[1] <= y + h


def score(dets, boxes, sc):
    """sc maps photo pixels to the finder's working pixels."""
    boxes = [(n, tuple(v * sc for v in b)) for n, b in boxes]
    found = {k: 0 for k in PRODUCTS}
    total = {k: sum(1 for n, _ in boxes if n == k) for k in PRODUCTS}
    wrong = collections.Counter()
    used = set()
    for d in sorted((d for d in dets if d.label in PRODUCTS), key=lambda d: -d.score):
        own = [(i, b) for i, (n, b) in enumerate(boxes) if n == d.label and inside(d.center, b)]
        free = [(i, b) for i, b in own if i not in used]
        if free:
            cx, cy = d.center
            i, _ = min(free, key=lambda ib: (ib[1][0] + ib[1][2] / 2 - cx) ** 2 + (ib[1][1] + ib[1][3] / 2 - cy) ** 2)
            used.add(i)
            found[d.label] += 1
            continue
        if own:
            wrong[(d.label, "second hit on the same fruit")] += 1
            continue
        other = [n for n, b in boxes if inside(d.center, b)]
        if other:
            wrong[(d.label, other[0])] += 1
        else:
            wrong[(d.label, "background")] += 1
    return found, total, wrong


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    ap.add_argument("--meta", required=True)
    ap.add_argument("--out", default="kitchen_results")
    ap.add_argument("--save", default="final, 13 Dec", help="variant whose labelled photos are saved")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    photos = load(a.images, a.meta)
    refs = pick_references(photos)
    print("reference photo per location:", {k: v["name"] for k, v in refs.items()})
    rows = []
    for vname, opts in VARIANTS.items():
        for loc, ref in refs.items():
            f = ProductFinder(Config(use_lock=False, use_gate=False, **opts))
            for n, b in ref["boxes"]:
                if n in PRODUCTS:
                    f.enroll_from(n, ref["img"], b)
            for p in photos:
                if p["location"] != loc or p is ref:
                    continue
                t0 = time.perf_counter()
                dets, info = f.find(p["img"])
                ms = 1000 * (time.perf_counter() - t0)
                sc = info["scale"]
                found, total, wrong = score(dets, p["boxes"], sc)
                rows.append(dict(variant=vname, image=p["name"], location=loc, tier=p["tier"],
                                 angle=p["angle"], found=found, total=total, ms=round(ms, 1),
                                 wrong=[[k[0], k[1], v] for k, v in wrong.items()],
                                 others=sorted({n for n, _ in p["boxes"] if n not in PRODUCTS})))
                if vname == a.save:
                    out = draw_result(info["frame"], dets, f.names, info["ms"])
                    for n, b in p["boxes"]:                     # thin grey truth boxes
                        x, y, w, h = (int(round(v * sc)) for v in b)
                        cv2.rectangle(out, (x, y), (x + w, y + h), (150, 150, 150), 1)
                        cv2.putText(out, n, (x + 3, y + h - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
                    cv2.imwrite(os.path.join(a.out, p["name"]), out, [cv2.IMWRITE_JPEG_QUALITY, 85])
        print("done:", vname)
    json.dump(dict(references={k: v["name"] for k, v in refs.items()}, rows=rows),
              open(os.path.join(a.out, "rows.json"), "w"), indent=1)
    report(rows)


def report(rows):
    def summ(rs):
        f = collections.Counter(); t = collections.Counter(); w = collections.Counter()
        for r in rs:
            f.update(r["found"]); t.update(r["total"])
            for lab, what, n in r["wrong"]:
                w[(lab, what)] += n
        return f, t, w
    print(f"\n{'variant':14s} {'photos':>6s} {'apples found':>13s} {'oranges found':>14s} {'wrong hits':>11s} {'per photo':>9s} {'ms':>5s}")
    for v in VARIANTS:
        rs = [r for r in rows if r["variant"] == v]
        f, t, w = summ(rs)
        nw = sum(w.values())
        ms = sorted(r["ms"] for r in rs)[len(rs) // 2]
        print(f"{v:14s} {len(rs):6d} {f['apple']:5d}/{t['apple']:<3d} {100*f['apple']/t['apple']:3.0f}%"
              f" {f['orange']:5d}/{t['orange']:<3d} {100*f['orange']/t['orange']:3.0f}% {nw:11d} {nw/len(rs):9.2f} {ms:5.0f}")
    for v in VARIANTS:
        _, _, w = summ([r for r in rows if r["variant"] == v])
        print(f"\nwrong hits, {v}:")
        for (lab, what), n in w.most_common(12):
            print(f"  labelled {lab:6s} on {what:28s} {n:3d}")
    v = "final, 13 Dec"
    for key in ("tier", "angle", "location"):
        print(f"\n{v} by {key}:")
        groups = collections.defaultdict(list)
        for r in rows:
            if r["variant"] == v:
                groups[r[key]].append(r)
        for g, rs in groups.items():
            f, t, w = summ(rs)
            tot = t["apple"] + t["orange"]
            print(f"  {g:24s} photos {len(rs):3d}  found {f['apple'] + f['orange']:3d}/{tot:<3d} "
                  f"({100 * (f['apple'] + f['orange']) / max(1, tot):3.0f}%)  wrong hits {sum(w.values()):3d}")
    # how often each look-alike class gets mistaken, per photo that contains it
    print(f"\n{v}: share of photos where a look-alike got a product label")
    has = collections.Counter(); hit = collections.Counter()
    for r in rows:
        if r["variant"] != v:
            continue
        for o in r["others"]:
            has[o] += 1
        for o in {what for _, what, _ in r["wrong"]}:
            if o in r["others"]:
                hit[o] += 1
    for o, n in has.most_common():
        print(f"  {o:20s} in {n:3d} photos, labelled as a product in {hit[o]:3d} ({100 * hit[o] / n:3.0f}%)")


if __name__ == "__main__":
    main()
