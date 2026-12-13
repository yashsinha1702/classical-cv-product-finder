#!/usr/bin/env python3
"""
Draw a box around each example in the reference photo; prints the --ref arguments for
detect.py. Needs a screen (it opens a window).

Usage:
  python pick_boxes.py reference.jpg apple orange

For each name: drag a box around that product's example, then press ENTER or SPACE.
Press C to cancel a box.
"""
import sys

import cv2


def main():
    if len(sys.argv) < 3:
        raise SystemExit(__doc__)
    path, names = sys.argv[1], sys.argv[2:]
    img = cv2.imread(path)
    if img is None:
        raise SystemExit(f"cannot read {path}")
    scale = min(1.0, 1400 / img.shape[1], 900 / img.shape[0])        # fit the window on screen
    view = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else img
    args = []
    for name in names:
        x, y, w, h = cv2.selectROI(f"box around one {name}, then ENTER", view, showCrosshair=True)
        cv2.destroyAllWindows()
        if w == 0 or h == 0:
            raise SystemExit(f"no box drawn for {name}")
        x, y, w, h = (int(round(v / scale)) for v in (x, y, w, h))   # back to the photo's pixels
        args.append(f"--ref {name}={path}:{x},{y},{w},{h}")
    print(" ".join(args))


if __name__ == "__main__":
    main()
