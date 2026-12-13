#!/usr/bin/env python3
"""
What happens when a same-colour look-alike is enrolled as its own product?

Stand-in for "red apple vs pomegranate": apple vs tomato on the kitchen photos
(Kitchen Fruit & Vegetable Detection, Oriol Morros Vilaseca, CC BY 4.0). When the tomato
is not enrolled, the final method calls it an apple in 38% of the photos it is in.

Protocol (fixed before running):
  * Per location, the reference photo is the FIRST photo (by number) that holds an apple,
    an orange and a tomato. The other 23 photos of that location are the test.
  * Run A enrols apple and orange only: a tomato should come out "unknown".
  * Run B enrols apple, orange and tomato: each should get its own label.
  * For every true apple, orange and tomato box: the label of the accepted detection whose
    centre falls inside it (the right label wins if there are several), or "none".
  * Hits on anything else (other produce, background) are counted per photo.
No empty frame and a moving camera, so the colour lock and the gate are off.

Usage:
  python eval_three_products.py --images DIR --meta metadata.jsonl [--out DIR]
"""
import argparse
import collections
import os

import cv2

from detect import Config, ProductFinder, draw_result
from eval_kitchen import inside, load

TRIO = ("apple", "orange", "tomato")
CONFIGS = {
    "default": dict(),
    "--texture --loose": dict(texture_check=True, match_loose=0.60),
}


def references(photos):
    refs = {}
    for p in sorted(photos, key=lambda p: p["name"]):
        names = [n for n, _ in p["boxes"]]
        if p["location"] not in refs and all(k in names for k in TRIO):
            refs[p["location"]] = p
    return refs


def run(photos, refs, products, opts, save=None):
    table = {t: collections.Counter() for t in TRIO}       # truth -> label given
    stray = collections.Counter()                           # label -> hits on anything else
    calls = collections.Counter()                           # (right or swapped, marked '?' or not)
    n = 0
    for loc, ref in refs.items():
        f = ProductFinder(Config(use_lock=False, use_gate=False, **opts))
        for name, b in ref["boxes"]:
            if name in products:
                f.enroll_from(name, ref["img"], b)
        for p in photos:
            if p["location"] != loc or p is ref:
                continue
            n += 1
            dets, info = f.find(p["img"])
            sc = info["scale"]
            boxes = [(name, tuple(v * sc for v in b)) for name, b in p["boxes"]]
            acc = [d for d in dets if d.label in products]
            used = set()
            for name, b in boxes:
                if name not in TRIO:
                    continue
                here = [(i, d.label) for i, d in enumerate(acc) if inside(d.center, b)]
                used.update(i for i, _ in here)
                labels = [lab for _, lab in here]
                table[name][name if name in labels else (labels[0] if labels else "none")] += 1
                if here:                                    # was the label marked as a close call?
                    pick = next((i for i, lab in here if lab == name), here[0][0])
                    calls[("right" if acc[pick].label == name else "swapped",
                           "marked" if acc[pick].close_to else "not marked")] += 1
            for i, d in enumerate(acc):
                if i not in used:
                    stray[d.label] += 1
            if save and p["name"] in save:
                out = draw_result(info["frame"], dets, f.names, info["ms"], show_unknown=False)
                for name, b in boxes:
                    x, y, w, h = (int(round(v)) for v in b)
                    cv2.rectangle(out, (x, y), (x + w, y + h), (200, 200, 200), 1)
                    cv2.putText(out, name, (x + 3, y + h - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (235, 235, 235), 1, cv2.LINE_AA)
                cv2.imwrite(save[p["name"]], out, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return table, stray, n, calls


def show(title, table, stray, n, products):
    cols = list(products) + ["none"]
    print(f"\n{title}   ({n} test photos)")
    print(f"  {'truth':8s} {'boxes':>5s}  " + "  ".join(f"{'-> ' + c:>10s}" for c in cols))
    for t in TRIO:
        tot = sum(table[t].values())
        print(f"  {t:8s} {tot:5d}  " + "  ".join(f"{table[t][c]:10d}" for c in cols))
    print("  hits on anything else, per photo: " + ", ".join(f"{k} {stray[k] / n:.2f}" for k in products)
          + f"   (all {sum(stray.values()) / n:.2f})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    ap.add_argument("--meta", required=True)
    ap.add_argument("--out", help="folder for a few labelled example photos of run B")
    a = ap.parse_args()
    cv2.setNumThreads(1)
    photos = load(a.images, a.meta)
    refs = references(photos)
    print("reference photo per location:", {k: v["name"] for k, v in refs.items()})
    for cname, opts in CONFIGS.items():
        for products in (("apple", "orange"), TRIO):
            save = None
            if a.out and products == TRIO and cname == "default":
                os.makedirs(a.out, exist_ok=True)
                both = [p["name"] for p in photos if p not in refs.values()
                        and {"apple", "tomato"} <= {n for n, _ in p["boxes"]}]
                save = {n: os.path.join(a.out, n) for n in both}
            table, stray, n, calls = run(photos, refs, products, opts, save)
            show(f"{cname}: enrolled {', '.join(products)}", table, stray, n, products)
            r, w = calls[("right", "marked")] + calls[("right", "not marked")], calls[("swapped", "marked")] + calls[("swapped", "not marked")]
            print(f"  close calls: {calls[('swapped', 'marked')]} of {w} swapped labels were marked '?', "
                  f"and {calls[('right', 'marked')]} of {r} right labels")


if __name__ == "__main__":
    main()
