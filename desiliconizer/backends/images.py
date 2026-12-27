"""Pictures for people: the annotated die and one image per layer."""
from __future__ import annotations

import cv2
import numpy as np

from ..segmentation.metalgate import ND, PD, PF
from . import gds

TINT = {"pwell": (150, 200, 120), "ndiff": (90, 200, 90), "pdiff": (180, 90, 220), "metal": (225, 225, 225)}      # BGR
DEVICE = {"pmos": (190, 40, 200), "nmos": (40, 150, 30)}
PROBLEM = (30, 60, 230)


def annotate(r, bgr):
    out = bgr.copy()
    for t in r.design.transistors:
        for x0, y0, x1, y1 in t.parts:
            x0, y0, x1, y1 = map(int, (x0, y0, x1, y1))
            cv2.rectangle(out, (x0, y0), (x1, y1), DEVICE[t.type], 5 if t.ev.source == "image" else 2)
            if t.ev.source != "image":                # healed devices are marked with a cross
                cv2.line(out, (x0, y0), (x1, y1), DEVICE[t.type], 2)
    for c in r.design.contacts:
        cv2.circle(out, (int(c.x), int(c.y)), 7, (0, 170, 255) if c.ev.source == "image" else (0, 0, 255), 2)
    for b in r.design.blocks:
        if b.type in ("dff", "latch"):
            continue
        x0, y0, x1, y1 = map(int, b.bbox)
        cv2.rectangle(out, (x0 - 12, y0 - 12), (x1 + 12, y1 + 12), (200, 90, 0), 8)
        cv2.putText(out, f"{b.type} ({b.ev.source} {b.ev.conf:.2f})", (x0, max(y0 - 24, 30)), 0, 1.5, (200, 90, 0), 4, cv2.LINE_AA)
    for i in r.design.issues:
        if len(i.bbox) == 4:
            x0, y0, x1, y1 = map(int, i.bbox)
            cv2.rectangle(out, (x0 - 8, y0 - 8), (x1 + 8, y1 + 8), PROBLEM, 3)
    return out


def write(r, folder):
    files = [folder / "annotated_die.png"]
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "layers").mkdir(exist_ok=True)
    jobs = [(files[0], annotate(r, r.features.bgr))]
    for name, m in gds.layer_masks(r).items():
        im = np.zeros((*m.shape, 3), np.uint8)
        im[m] = TINT[name]
        jobs.append((folder / "layers" / f"{name}.png", im))
    conf = (r.seg.conf[r.seg.tiles] * 255).astype(np.uint8)
    conf[r.seg.tiles == 0] = 0
    jobs.append((folder / "layers" / "confidence.png", conf))
    jobs.append((folder / "layers" / "repaired_metal.png", (r.repair_mask > 0).astype(np.uint8) * 255))
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(4) as ex:
        list(ex.map(lambda q: cv2.imwrite(str(q[0]), q[1], [cv2.IMWRITE_PNG_COMPRESSION, 3]), jobs))
    return [p for p, _ in jobs]
