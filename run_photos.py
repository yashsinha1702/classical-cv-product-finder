#!/usr/bin/env python3
"""
Run the final method on every photo in a folder, with one set of settings, and save what the
submission form needs: a labelled result per photo, a six-panel stage figure per photo, the
detections as JSON, and one contact sheet of all results.

Folder layout (names are what the script looks for):
  empty.jpg        the empty surface, same camera position (optional but strongly advised)
  reference.jpg    one example of each product, apart
  anything else    scenes to search (jpg, jpeg or png)

Usage:
  python pick_boxes.py myphotos/reference.jpg apple orange        # prints the --ref arguments
  python run_photos.py myphotos --ref apple=myphotos/reference.jpg:x,y,w,h \\
                                --ref orange=myphotos/reference.jpg:x,y,w,h [--texture --loose]

Writes myphotos/out/<scene>_result.jpg, <scene>_stages.jpg, <scene>.json and contact_sheet.jpg,
and prints the counts and time per photo.
"""
import argparse
import json
import os

import cv2
import numpy as np

from detect import Config, ProductFinder, draw_result, parse_ref, stage_figure

SKIP = {"empty", "reference"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder")
    ap.add_argument("--ref", action="append", required=True, help="name=path:x,y,w,h, as printed by pick_boxes.py")
    ap.add_argument("--texture", action="store_true", help="also use the texture check")
    ap.add_argument("--loose", action="store_true", help="also use the ratio test for near-miss colours")
    ap.add_argument("--ignore", help="x,y,w,h of an on-screen timestamp to ignore")
    ap.add_argument("--repeat", type=int, default=5, help="runs per photo for the timing")
    a = ap.parse_args()
    cv2.setNumThreads(1)
    out = os.path.join(a.folder, "out")
    os.makedirs(out, exist_ok=True)
    files = sorted(f for f in os.listdir(a.folder) if f.lower().endswith((".jpg", ".jpeg", ".png")))
    empty_path = next((os.path.join(a.folder, f) for f in files if os.path.splitext(f)[0].lower() == "empty"), None)
    empty = cv2.imread(empty_path) if empty_path else None
    scenes = [f for f in files if os.path.splitext(f)[0].lower() not in SKIP]
    if not scenes:
        raise SystemExit(f"no scene photos in {a.folder}")
    cfg = Config(texture_check=a.texture, match_loose=0.60 if a.loose else 0.0, ignore=tuple(int(v) for v in a.ignore.split(",")) if a.ignore else None)
    finder = ProductFinder(cfg, empty)
    for spec in a.ref:
        name, img, box = parse_ref(spec)
        if box:
            finder.enroll_from(name, img, box)
        else:
            finder.enroll(name, finder._resize(img))
    print(f"empty frame: {'yes' if empty is not None else 'NO (colour lock and gate off)'}   "
          f"products: {', '.join(finder.names)}   texture check: {'on' if a.texture else 'off'}   "
          f"ratio test: {'on' if a.loose else 'off'}")
    for line in finder.separation_report():
        print(line)
    tiles = []
    for f in scenes:
        frame = cv2.imread(os.path.join(a.folder, f))
        if frame is None:
            print(f"  cannot read {f}, skipped")
            continue
        dets, info = finder.find(frame, empty, debug=True)
        ms = float(np.median([finder.find(frame, empty)[1]["ms"]["total"] for _ in range(max(1, a.repeat))]))
        stem = os.path.splitext(f)[0]
        res = draw_result(info["frame"], dets, finder.names, info["ms"])
        cv2.imwrite(os.path.join(out, f"{stem}_result.jpg"), res, [cv2.IMWRITE_JPEG_QUALITY, 92])
        cv2.imwrite(os.path.join(out, f"{stem}_stages.jpg"), stage_figure(info, dets, finder.names),
                    [cv2.IMWRITE_JPEG_QUALITY, 90])
        with open(os.path.join(out, f"{stem}.json"), "w") as fh:
            json.dump(dict(image=f, ms=round(ms, 1), shift=info.get("shift"),
                           detections=[d.to_json() for d in dets]), fh, indent=1)
        counts = ", ".join(f"{n}={sum(d.label == n for d in dets)}" for n in finder.names)
        print(f"  {f:28s} {counts}, unknown={sum(d.label == 'unknown' for d in dets)}   {ms:.1f} ms")
        tiles.append(cv2.resize(res, (640, int(res.shape[0] * 640 / res.shape[1])), interpolation=cv2.INTER_AREA))
    if tiles:
        h = max(t.shape[0] for t in tiles)
        tiles = [cv2.copyMakeBorder(t, 0, h - t.shape[0], 0, 0, cv2.BORDER_CONSTANT, value=(255, 255, 255)) for t in tiles]
        rows = [np.hstack(tiles[i:i + 2] + ([np.full_like(tiles[0], 255)] if len(tiles[i:i + 2]) == 1 else []))
                for i in range(0, len(tiles), 2)]
        cv2.imwrite(os.path.join(out, "contact_sheet.jpg"), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 88])
    print(f"saved to {out}")


if __name__ == "__main__":
    main()
