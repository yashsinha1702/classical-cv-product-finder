#!/usr/bin/env python3
"""
Experiment switches used by eval_real.py to score each idea on its own.

The methods themselves live in detect.py. This file only turns them on and off, and adds
Discovery, the zero-reference mode, which is not part of the final method.

  GatedFinder    version 1's split, with the colour lock, gate and dome check as options
  DiskFinder     the same, with the disk explaining-away split
  HoughFinder    the same, with the Hough split (the final method when all add-ons are on)
  Discovery      no reference crop at all: take what is new on the belt, split it, and group
                 the pieces by colour. A group with 2 or more members is a product type for a
                 person to name; a piece not lit like its group's members is dropped.
"""
from __future__ import annotations

import dataclasses
import time

import cv2
import numpy as np

import detect
from detect import Config, Detection, ProductFinder, dome_score

OSD_BOX = (0, 0, 300, 40)          # the Blender test frames carry an on-screen timestamp here


def ColourLock(setup_empty):
    return detect.ColourLock(setup_empty, ignore=OSD_BOX)


def foreground(frame, empty):
    return detect.foreground(frame, empty, ignore=OSD_BOX)


class GatedFinder(ProductFinder):
    split = "neck"

    def __init__(self, cfg: Config | None = None, lock=None, gate=False, dome=False):
        cfg = dataclasses.replace(cfg or Config(), split=self.split, use_lock=False,
                                  use_gate=gate, use_dome=dome, ignore=OSD_BOX)
        super().__init__(cfg)
        self.lock = lock                                   # a ready-made lock, or None

    def run(self, frame, empty_now=None, debug=False):
        return self.find(frame, empty_now, debug)


class DiskFinder(GatedFinder):
    split = "disks"


class HoughFinder(GatedFinder):
    split = "hough"


class Discovery:
    """No reference crop. Finds new objects, splits them, groups them by colour."""
    sibling_dome = 0.7

    def __init__(self, cfg: Config | None = None, link=0.45, lock=None):
        self.cfg = cfg or Config()
        self.link = link
        self.lock = lock
        self.splitter = DiskFinder(self.cfg)                     # used only for its split step

    def run(self, frame, empty_now, debug=False):
        t0 = time.perf_counter()
        fg = foreground(frame, empty_now)                        # raw frames, as in detect.py
        if self.lock is not None:
            frame = self.lock.apply(frame)
        c = self.cfg
        H, W = frame.shape[:2]
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, detect._ellipse(5))
        _, hsv, valid = self.splitter._prep(frame)
        fg = self.splitter._fill_holes(fg, cv2.extractChannel(hsv, 2), c.min_area_frac * H * W)
        self.splitter._centre_of = {}
        regions, _, _ = self.splitter._split(fg, W / 960.0)
        dets, hists, kept = [], [], []
        for region, off in regions:
            m = region.astype(np.uint8) * 255
            ys = slice(off[1], off[1] + m.shape[0])
            xs = slice(off[0], off[0] + m.shape[1])
            vm = cv2.bitwise_and(m, valid[ys, xs])
            hist = self.splitter._hist(hsv[ys, xs], vm)
            tot = float(hist.sum())
            cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not cnts:
                continue
            cnt = max(cnts, key=cv2.contourArea)
            x, y, w, h = cv2.boundingRect(cnt)
            cxy = self.splitter._centre_of.get(id(region))
            if cxy is None:
                mo = cv2.moments(cnt)
                cxy = ((mo["m10"] / mo["m00"] + off[0], mo["m01"] / mo["m00"] + off[1])
                       if mo["m00"] > 0 else (x + w / 2 + off[0], y + h / 2 + off[1]))
            coloured = tot >= 0.3 * float(region.sum())
            dets.append(Detection(label="unknown", score=0.0, bbox=(x + off[0], y + off[1], w, h),
                                  center=cxy, area=float(region.sum()), roundness=0.0, solidity=0.0,
                                  distances={}, reason="" if coloured else "too little colour",
                                  contour=cnt + np.array(off, np.int32)))
            hists.append((hist / tot).astype(np.float32) if coloured else None)
            kept.append((region, off))
        regions = kept
        groups = self._cluster(hists)
        value = cv2.extractChannel(hsv, 2)
        for d, (region, off) in zip(dets, regions):
            ys = slice(off[1], off[1] + region.shape[0])
            xs = slice(off[0], off[0] + region.shape[1])
            d.dome = dome_score(value[ys, xs], region, (d.center[0] - off[0], d.center[1] - off[1]))
        n_types = 0
        for g in groups:
            if len(g) < 2:
                continue
            # a member must be lit like its siblings: when the group is made of domes (fruit),
            # a flat piece of the same colour (a glove, a tape roll) is thrown out
            med = float(np.median([dets[k].dome for k in g]))
            keep = [k for k in g if med < 0.3 or dets[k].dome >= self.sibling_dome * med]
            if len(keep) < 2:
                continue
            for k in keep:
                dets[k].label = f"type{n_types}"
            for k in set(g) - set(keep):
                dets[k].reason = "same colour as a group, but not lit like its members"
            n_types += 1
        ms = (time.perf_counter() - t0) * 1e3
        return dets, dict(frame=frame, ms=dict(total=ms), types=n_types)

    def _cluster(self, hists):
        """Average-linkage grouping, merging while the groups are closer than `link`."""
        idx = [i for i, h in enumerate(hists) if h is not None]
        groups = [[i] for i in idx]
        if len(idx) < 2:
            return groups + [[i] for i, h in enumerate(hists) if h is None]
        d = {}
        for a in idx:
            for b in idx:
                if a < b:
                    d[a, b] = float(cv2.compareHist(hists[a], hists[b], cv2.HISTCMP_BHATTACHARYYA))

        def gd(g1, g2):
            return float(np.mean([d[min(a, b), max(a, b)] for a in g1 for b in g2]))
        while len(groups) > 1:
            best, pair = 1e9, None
            for i in range(len(groups)):
                for j in range(i + 1, len(groups)):
                    v = gd(groups[i], groups[j])
                    if v < best:
                        best, pair = v, (i, j)
            if best > self.link:
                break
            i, j = pair
            groups[i] += groups[j]
            del groups[j]
        return groups + [[i] for i, h in enumerate(hists) if h is None]
