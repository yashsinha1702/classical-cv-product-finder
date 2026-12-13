#!/usr/bin/env python3
"""
Turn clean Blender renders into CCTV-like frames, with matching masks and ground truth.

What a cheap fixed camera does to a picture, in this order:
  1. lens: slight barrel distortion and a little blur
  2. vignetting: corners darker than the centre
  3. sensor noise: grain that grows with brightness, plus a constant floor
  4. auto-exposure: dim scenes are brightened, which brightens the noise too
  5. auto white balance: partial grey-world correction, so colours shift with the content
  6. optional white-balance drift: an extra colour cast (tests the colour lock)
  7. on-screen display: camera name and timestamp
  8. heavy JPEG compression
The instance mask goes through the same distortion, so ground truth stays aligned.

Usage:
  python cctv_data.py --renders renders --out data
"""
import argparse
import glob
import json
import os

import cv2
import numpy as np

K_DIST = 0.06                     # barrel distortion strength
FRUIT = ("apple", "orange")
REF_IDS = dict(apple=6, orange=16)        # the reference fruit (pool index 5) in *_ref renders


def _norm(w, h, k):
    """Scale so the frame corners sample the render's corners: no content from outside."""
    return 1 + k * (1 + (h / w) ** 2)


def distortion_maps(w, h, k=K_DIST):
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    nx, ny = (xs - w / 2) / (w / 2), (ys - h / 2) / (w / 2)
    f = (1 + k * (nx * nx + ny * ny)) / _norm(w, h, k)
    return (w / 2 + (xs - w / 2) * f).astype(np.float32), (h / 2 + (ys - h / 2) * f).astype(np.float32)


def distort_point(x, y, w, h, k=K_DIST):
    """Where a point of the clean render ends up in the distorted frame."""
    ix, iy = (x - w / 2) / (w / 2), (y - h / 2) / (w / 2)
    ox, oy = ix, iy
    for _ in range(30):
        f = (1 + k * (ox * ox + oy * oy)) / _norm(w, h, k)
        ox, oy = ix / f, iy / f
    return w / 2 + ox * (w / 2), h / 2 + oy * (w / 2), 1.0 / f


class Camera:
    def __init__(self, w=960, h=540):
        self.w, self.h = w, h
        self.mx, self.my = distortion_maps(w, h)
        ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
        r2 = ((xs - w / 2) ** 2 + (ys - h / 2) ** 2) / ((w / 2) ** 2 + (h / 2) ** 2)
        self.vig = cv2.merge([1.0 - 0.28 * r2] * 3).astype(np.float32)

    def degrade(self, img, rng, gain=1.0, wb=(1.0, 1.0, 1.0), awb=0.6, stamp="", quality=45):
        out = cv2.remap(img, self.mx, self.my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        out = cv2.GaussianBlur(out, (0, 0), 0.7)
        f = out.astype(np.float32) * self.vig
        sigma = np.sqrt(0.30 * f + 5.0)                                  # shot noise + read noise
        f += rng.standard_normal(f.shape).astype(np.float32) * sigma
        f *= gain
        means = f.reshape(-1, 3).mean(0)                                 # grey-world estimate
        g = (means.mean() / np.maximum(means, 1e-3)) ** awb
        f *= (g * np.float32(wb)).astype(np.float32)
        out = np.clip(f, 0, 255).astype(np.uint8)
        if stamp:
            (tw, th), _ = cv2.getTextSize(stamp, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
            roi = out[8:16 + th, 8:16 + tw]
            roi[:] = (roi * 0.45).astype(np.uint8)                       # dark band behind the text
            cv2.putText(out, stamp, (12, 12 + th), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (235, 235, 235), 1, cv2.LINE_AA)
        ok, enc = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
        return cv2.imdecode(enc, cv2.IMREAD_COLOR)

    def mask(self, m):
        return cv2.remap(m, self.mx, self.my, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT)


def stats_from_mask(mask, oid):
    ys, xs = np.nonzero(mask == oid)
    if len(xs) == 0:
        return dict(area=0)
    return dict(area=int(len(xs)), vx=round(float(xs.mean()), 1), vy=round(float(ys.mean()), 1),
                bbox=[int(xs.min()), int(ys.min()), int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--renders", default="renders")
    ap.add_argument("--out", default="data")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    cam = Camera()
    rng = np.random.default_rng(2026)
    index = dict(scenes=[], empty={}, reference={})
    files = sorted(glob.glob(os.path.join(args.renders, "*.json")))
    shape_factor = {}                                       # visible area / (pi r^2) for lone fruit

    records = []
    for jf in files:
        info = json.load(open(jf))
        spec = info["spec"]
        name = spec["name"]
        img = cv2.imread(jf[:-5] + ".png")
        gain = 1.25 if spec["light"] == "L3" else 1.0
        clock = f"CAM-0{1 + 'AB'.index(spec['cam'])}  2026-12-10  {9 + len(records) % 8:02d}:{(7 * len(records)) % 60:02d}:{(13 * len(records)) % 60:02d}"
        variants = [("", (1.0, 1.0, 1.0))]
        if spec["kind"] == "scene" and spec["light"] == "L1":
            drift = tuple(float(v) for v in rng.uniform(0.92, 1.08, 3))
            variants.append(("_wb", drift))
        mask = None
        if os.path.exists(jf[:-5] + "_mask.png"):
            mask = cam.mask(cv2.imread(jf[:-5] + "_mask.png")[..., 2])
            cv2.imwrite(os.path.join(args.out, name + "_mask.png"), mask)
        for suffix, wb in variants:
            frame = cam.degrade(img, rng, gain, wb, stamp=clock, quality=int(rng.integers(38, 56)))
            cv2.imwrite(os.path.join(args.out, name + suffix + ".jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 97])
            if spec["kind"] == "empty":
                index["empty"][f"{spec['cam']}_{spec['light']}"] = name + suffix + ".jpg"
                continue
            objs = []
            for o in info["objects"]:
                x, y, mag = distort_point(o["px"], o["py"], cam.w, cam.h)
                st = stats_from_mask(mask, o["id"])
                objs.append(dict(id=o["id"], label=o["label"], cx=round(x, 1), cy=round(y, 1),
                                 r=round(o["pr"] * mag, 1), stacked=o["stacked"], **st))
            rec = dict(name=name + suffix, image=name + suffix + ".jpg", mask=name + "_mask.png",
                       cam=spec["cam"], light=spec["light"], kind=spec["kind"], layout=spec.get("layout"),
                       distractors=spec.get("distractors", False), wb_drift=list(wb) if suffix else None,
                       objects=objs)
            records.append(rec)
            if spec["kind"] == "scene" and spec["layout"] == "spread" and not suffix:
                for o in objs:
                    if o["label"] in FRUIT and o["area"] > 0:
                        shape_factor.setdefault(o["label"], []).append(o["area"] / (np.pi * o["r"] ** 2))
    sf = {k: float(np.median(v)) for k, v in shape_factor.items()}
    for rec in records:
        for o in rec["objects"]:
            if o["label"] in FRUIT:
                full = sf.get(o["label"], 0.9) * np.pi * o["r"] ** 2
                o["visible"] = round(min(1.0, o["area"] / full), 3) if o["area"] else 0.0
        if rec["kind"] == "reference":
            boxes = {}
            for label, oid in REF_IDS.items():
                o = next(o for o in rec["objects"] if o["id"] == oid)
                x, y, w, h = o["bbox"]
                m = int(round(0.12 * max(w, h)))
                boxes[label] = [x - m, y - m, w + 2 * m, h + 2 * m]
            index["reference"][rec["cam"]] = dict(image=rec["image"], boxes=boxes)
        else:
            index["scenes"].append(rec)
    index["shape_factor"] = sf
    with open(os.path.join(args.out, "index.json"), "w") as f:
        json.dump(index, f, indent=1)
    n = len(index["scenes"])
    print(f"{n} test frames, {len(index['empty'])} empty frames, references for {sorted(index['reference'])}, "
          f"shape factor {sf}")


if __name__ == "__main__":
    main()
