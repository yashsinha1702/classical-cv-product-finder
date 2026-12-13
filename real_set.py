#!/usr/bin/env python3
"""
Run the method on a set of real photos of products on a dark work surface.

  FOLDER/empty.jpg        the empty surface (fixed camera only)
  FOLDER/reference.jpg    the examples
  FOLDER/<scene>.jpg      scenes to search

The search is limited to the work surface: the big dark, colourless region of the photo and
its convex hull, the way a line's belt area is marked once at setup. With a fixed camera the
surface is taken from the empty photo and the empty-frame check and colour lock are on (the
lock goes off if the camera lowered its exposure when the products came in, as a phone on
auto-exposure does). If a photo does not line up with the empty photo (the camera moved), or
with --handheld, the surface is found in each photo and those two steps are off.

  python real_set.py FOLDER --blobs reference.jpg
      lists the coloured blobs in a photo with their boxes and colours, to pick example boxes
  python real_set.py FOLDER --ref apple=x,y,w,h --ref orange=sceneA.jpg:x,y,w,h ...
      boxes are in photo pixels; the photo is reference.jpg unless named
  options: --scenes a.jpg b.jpg   --roi x,y,w,h   --handheld   --opts '{"use_dome": false}'   --tag NAME   --verbose

Writes FOLDER/out_<tag>/<scene>_result.jpg, _stages.jpg and .json, and contact_sheet.jpg.
"""
import argparse
import dataclasses
import json
import os

import cv2
import numpy as np

from detect import Config, ProductFinder, align_to, draw_result, stage_figure


def work_surface(img):
    """Mask of the dark, colourless work surface and everything standing on it."""
    small = cv2.resize(img, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(cv2.GaussianBlur(small, (5, 5), 0), cv2.COLOR_BGR2HSV)
    dark = ((hsv[..., 2] < 120) & (hsv[..., 1] < 110)).astype(np.uint8) * 255
    dark = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    n, cc, st, _ = cv2.connectedComponentsWithStats(dark)
    big = 1 + int(np.argmax(st[1:, 4]))
    hull = cv2.convexHull(cv2.findNonZero((cc == big).astype(np.uint8)))
    m = np.zeros(dark.shape, np.uint8)
    cv2.fillConvexPoly(m, hull, 255)
    m = cv2.erode(m, np.ones((7, 7), np.uint8))                    # stay clear of the surface's edge
    return cv2.resize(m, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)


def masked(img, surface):
    out = img.copy()
    out[surface == 0] = 0
    return out


def list_blobs(path):
    im = cv2.imread(path)
    H, W = im.shape[:2]
    surf = work_surface(im)
    hsv = cv2.cvtColor(cv2.GaussianBlur(im, (5, 5), 0), cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    col = (((s >= 60) & (v >= 50) & (surf > 0)).astype(np.uint8)) * 255
    col = cv2.morphologyEx(col, cv2.MORPH_OPEN, np.ones((11, 11), np.uint8))
    n, cc, st, _ = cv2.connectedComponentsWithStats(col)
    print(f"{os.path.basename(path)}  {W} x {H}")
    for i in sorted(range(1, n), key=lambda i: (st[i][1] + st[i][3] / 2) // (H / 6) * 10000 + st[i][0]):
        x, y, w, hh, a = st[i]
        if a < 0.004 * H * W:
            continue
        hv = h[cc == i]
        red = ((hv <= 8) | (hv >= 172)).mean()
        print(f"  box {x},{y},{w},{hh}  centre ({100 * (x + w / 2) / W:3.0f}%,{100 * (y + hh / 2) / H:3.0f}%)  "
              f"red {100 * red:3.0f}%  orange {100 * ((hv > 8) & (hv <= 22)).mean():3.0f}%  "
              f"yellow {100 * ((hv > 22) & (hv <= 34)).mean():3.0f}%  green {100 * ((hv > 34) & (hv <= 85)).mean():3.0f}%  "
              f"bright {np.median(v[cc == i]):3.0f}  blown out {100 * (v[cc == i] >= 250).mean():.1f}%")


def lines_up(scene, empty, width=960):
    """Does this photo share the empty photo's view? The empty photo is first lined up with it
    the way the detector does it (a shift, at the working size). Then the edges of everything
    that is not a product must fall in the same places: the correlation of the two
    edge-strength pictures, away from coloured objects. A fixed camera gives 0.97 or more
    (66 Blender frames, also with the empty frame shifted by 8 pixels), a phone resting on a
    support 0.90 to 0.99, photos retaken by hand 0.03 to 0.27.
    Returns (ok, agreement, shift found in working pixels)."""
    if scene.shape != empty.shape:
        return False, -1.0, (0.0, 0.0)
    s = min(1.0, width / scene.shape[1])
    a = cv2.resize(scene, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else scene
    b = cv2.resize(empty, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else empty
    b, shift = align_to(b, a)
    hsv = cv2.cvtColor(a, cv2.COLOR_BGR2HSV)
    obj = cv2.dilate(((hsv[..., 1] >= 70) & (hsv[..., 2] >= 50)).astype(np.uint8), np.ones((25, 25), np.uint8)) > 0
    m = int(np.ceil(max(abs(shift[0]), abs(shift[1])))) + 4          # the border the shift dragged in
    obj[:m] = True
    obj[-m:] = True
    obj[:, :m] = True
    obj[:, -m:] = True

    def edges(im):
        g = cv2.GaussianBlur(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), (0, 0), 2).astype(np.float32)
        return cv2.magnitude(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))

    agree = float(np.corrcoef(edges(a)[~obj], edges(b)[~obj])[0, 1])
    return agree >= 0.75, agree, shift


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder")
    ap.add_argument("--blobs", help="list the coloured blobs of this photo and stop")
    ap.add_argument("--ref", action="append", help="name=x,y,w,h or name=photo.jpg:x,y,w,h")
    ap.add_argument("--scenes", nargs="+")
    ap.add_argument("--handheld", action="store_true", help="ignore empty.jpg")
    ap.add_argument("--roi", help="x,y,w,h in photo pixels: the part of the frame where products can be, "
                                  "marked once at setup; every photo is cut to it first")
    ap.add_argument("--opts", default="{}", help="Config options as JSON")
    ap.add_argument("--tag", default="default")
    ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args()
    cv2.setNumThreads(1)
    if a.blobs:
        list_blobs(os.path.join(a.folder, a.blobs))
        return
    roi = tuple(int(v) for v in a.roi.split(",")) if a.roi else None
    opts = json.loads(a.opts)
    width = opts.get("work_width", Config().work_width)
    photos = {}

    def get(name):                                          # the whole photo
        if name not in photos:
            photos[name] = cv2.imread(os.path.join(a.folder, name))
            if photos[name] is None:
                raise SystemExit(f"cannot read {name}")
        return photos[name]

    def cut(im):                                            # down to the region of interest
        return im if roi is None else np.ascontiguousarray(im[roi[1]:roi[1] + roi[3], roi[0]:roi[0] + roi[2]])

    empty = None if a.handheld or not os.path.exists(os.path.join(a.folder, "empty.jpg")) else get("empty.jpg")
    refs = []
    for spec in a.ref or []:
        name, rest = spec.split("=", 1)
        photo, box = rest.rsplit(":", 1) if ":" in rest else ("reference.jpg", rest)
        box = [int(v) for v in box.split(",")]
        if roi:                                             # boxes are given in pixels of the whole photo
            box[0], box[1] = box[0] - roi[0], box[1] - roi[1]
        refs.append((name, photo, tuple(box)))
    used = {p for _, p, _ in refs}
    scenes = a.scenes or sorted(f for f in os.listdir(a.folder)
                                if f.lower().endswith((".jpg", ".jpeg", ".png")) and f not in ("empty.jpg", "reference.jpg"))
    # fixed-camera mode needs every photo to line up with the empty one (checked on the whole photo)
    fixed, shifts = empty is not None, {}
    if fixed:
        for name in sorted(used | set(scenes)):
            ok, agree, shifts[name] = lines_up(get(name), empty, width)
            same = get(name).shape == empty.shape
            print(f"{name}: " + (f"edges agree with the empty photo's at {agree:.2f} (same view: 0.75 or more) after a shift of "
                                 f"({shifts[name][0]:+.1f}, {shifts[name][1]:+.1f}) px" if same else "not the same size as the empty photo")
                  + ("" if ok else "  -> does NOT line up"))
            fixed = fixed and ok
        if not fixed:
            print("the camera moved between photos: empty-frame check and colour lock are OFF")
    if fixed:
        surface = work_surface(cut(empty))
        prep = lambda im: masked(cut(im), surface)
        setup_empty = prep(empty)
        cfg = dataclasses.replace(Config(), **opts)
        if roi:
            # the small region has too little background to line up on, so the empty photo is
            # lined up on the whole frame here (same function) and the detector's own step is off
            cfg = dataclasses.replace(cfg, align_empty=False)
        f = ProductFinder(cfg, setup_empty)
        if f.lock is not None and "use_lock" not in opts:
            # A phone (or a CCTV camera left on auto-exposure) darkens the whole picture when bright
            # products come in. Bringing such a photo back to the empty photo's brightness pushes
            # the products past the top of the range, where their colour is lost.
            worst = 1.0
            for name in sorted(used | set(scenes)):
                g = f.lock.gains(f._resize(prep(get(name))))
                print(f"{name}: the surface is {float(np.mean(1.0 / g)):.2f}x as bright as in the empty photo")
                worst = max(worst, float(g.max()))
            if worst > 1.10:
                print("the camera lowered its exposure when the products came in: colour lock is OFF")
                f = ProductFinder(dataclasses.replace(cfg, use_lock=False), setup_empty)

        def empty_for(name):
            if not roi:
                return setup_empty                          # the detector lines it up itself
            sc = min(1.0, width / empty.shape[1])
            dx, dy = shifts[name]
            m = np.float32([[1, 0, dx / sc], [0, 1, dy / sc]])
            return prep(cv2.warpAffine(empty, m, (empty.shape[1], empty.shape[0]), flags=cv2.INTER_LINEAR,
                                       borderMode=cv2.BORDER_REPLICATE))
    else:
        def prep(im):
            c = cut(im)
            return masked(c, work_surface(c))

        empty_for = lambda name: None
        f = ProductFinder(dataclasses.replace(Config(use_lock=False, use_gate=False), **opts))
    for name, photo, box in refs:
        f.enroll_from(name, prep(get(photo)), box)
    print(f"mode: {('fixed camera, empty-frame check on, colour lock ' + ('on' if f.lock is not None else 'off')) if fixed else 'hand-held, no empty frame'}"
          f"   options: {opts or 'defaults'}")
    for line in f.separation_report():
        print(line)
    out = os.path.join(a.folder, f"out_{a.tag}")
    os.makedirs(out, exist_ok=True)
    tiles = []
    for sc in scenes:
        raw, empty_now = prep(get(sc)), empty_for(sc)
        dets, info = f.find(raw, empty_now, debug=True)
        ms = float(np.median([f.find(raw, empty_now)[1]["ms"]["total"] for _ in range(9)]))
        frame = f._resize(cut(get(sc)))
        stem = os.path.splitext(sc)[0]
        info["ms"]["total"] = ms
        res = draw_result(frame, dets, f.names, info["ms"])
        cv2.imwrite(os.path.join(out, f"{stem}_result.jpg"), res, [cv2.IMWRITE_JPEG_QUALITY, 92])
        cv2.imwrite(os.path.join(out, f"{stem}_stages.jpg"), stage_figure(info, dets, f.names), [cv2.IMWRITE_JPEG_QUALITY, 90])
        json.dump(dict(image=sc, ms=round(ms, 1), detections=[d.to_json() for d in dets]),
                  open(os.path.join(out, f"{stem}.json"), "w"), indent=1)
        print(f"{sc}: " + ", ".join(f"{n}={sum(d.label == n for d in dets)}" for n in f.names)
              + f", unknown={sum(d.label == 'unknown' for d in dets)}"
              + f", close calls={sum(1 for d in dets if d.close_to and d.label != 'unknown')}   {ms:.0f} ms")
        if a.verbose:
            for d in dets:
                dist = " ".join(f"{k[:5]}={v:.2f}" for k, v in d.distances.items())
                print(f"   {d.label:12s} at ({100 * d.center[0] / frame.shape[1]:3.0f}%,{100 * d.center[1] / frame.shape[0]:3.0f}%)"
                      f" area {d.area:6.0f} dome {'' if d.dome is None else f'{d.dome:.2f}':5s} {dist}  "
                      + (f"close call with {d.close_to}" if d.close_to and d.label != "unknown" else d.reason))
        tiles.append(res)
    if tiles:
        h = max(t.shape[0] for t in tiles)
        tiles = [cv2.copyMakeBorder(t, 0, h - t.shape[0], 0, 0, cv2.BORDER_CONSTANT, value=(255, 255, 255)) for t in tiles]
        cv2.imwrite(os.path.join(out, "contact_sheet.jpg"), np.hstack(tiles), [cv2.IMWRITE_JPEG_QUALITY, 88])
    print("saved to", out)


if __name__ == "__main__":
    main()
