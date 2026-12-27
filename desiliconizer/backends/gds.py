"""Vector layout: outlines of metal and diffusion, transistor channels and contacts as GDSII."""
from __future__ import annotations

import cv2
import gdstk
import numpy as np

from ..segmentation.metalgate import ND, PD, PF
from . import backend

LAYERS = {"pwell": 1, "ndiff": 2, "pdiff": 3, "channel": 5, "contact": 6, "metal": 8, "text": 10}


def polygons(mask, eps=1.2, min_area=30):
    """Pixel mask to polygons; holes are cut out."""
    cs, tree = cv2.findContours(mask.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    out = []
    if tree is None:
        return out
    tree = tree[0]
    simple = lambda c: cv2.approxPolyDP(c, eps, True).reshape(-1, 2)          # noqa: E731
    for i, c in enumerate(cs):
        if tree[i][3] != -1 or cv2.contourArea(c) < min_area:
            continue
        p = simple(c)
        if len(p) < 3:
            continue
        holes, k = [], tree[i][2]
        while k != -1:
            if cv2.contourArea(cs[k]) >= min_area:
                h = simple(cs[k])
                if len(h) >= 3:
                    holes.append(gdstk.Polygon(h.astype(float)))
            k = tree[k][0]
        shape = gdstk.Polygon(p.astype(float))
        out += [q.points for q in (gdstk.boolean(shape, holes, "not") if holes else [shape])]
    return out


def layer_masks(r):
    """Masks per layer; diffusion is continued below the wires that merely cross it."""
    cls = r.seg.label.astype(np.uint8)[r.seg.tiles]
    cls[r.seg.tiles == 0] = 9
    out = {"metal": r.features.metal > 0}
    for name, k in (("ndiff", ND), ("pdiff", PD)):
        m = (cls == k).astype(np.uint8)
        for s in r.raw.sites:
            if s.kind in ("cross", "end", "cover") and r.seg.label[s.a] == k:
                x0, y0, x1, y1 = s.box
                m[y0 - 2:y1 + 2, x0 - 2:x1 + 2] = 1
        out[name] = m > 0
    out["pwell"] = cv2.morphologyEx(((cls == PF) | (cls == ND)).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((45, 45), np.uint8)) > 0
    return out


@backend("gds", "vector layout as GDSII")
def write(ctx, folder):
    r = ctx.result
    if r is None:
        return []
    um, h = r.project.um_per_px or 1.0, r.features.shape[0]
    lib = gdstk.Library(unit=1e-6, precision=1e-9)
    cell = lib.new_cell(verilog_name(ctx.design.name))
    put = lambda p, name: cell.add(gdstk.Polygon([(x * um, (h - y) * um) for x, y in p], layer=LAYERS[name]))       # noqa: E731
    for name, m in layer_masks(r).items():
        for p in polygons(m):
            put(p, name)
    rect = lambda b: [(b[0], b[1]), (b[2], b[1]), (b[2], b[3]), (b[0], b[3])]                                      # noqa: E731
    for t in ctx.design.transistors:
        for b in t.parts:
            put(rect(b), "channel")
        cell.add(gdstk.Label(f"M{t.id}", ((t.bbox[0] + t.bbox[2]) / 2 * um, (h - (t.bbox[1] + t.bbox[3]) / 2) * um), layer=LAYERS["text"]))
    for c in ctx.design.contacts:
        put(rect((c.x - 5, c.y - 5, c.x + 5, c.y + 5)), "contact")
    folder.mkdir(parents=True, exist_ok=True)
    lib.write_gds(folder / "layout.gds")
    return [folder / "layout.gds"]


def verilog_name(s):
    return "".join(c if c.isalnum() else "_" for c in s)
