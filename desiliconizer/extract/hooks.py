"""Gate wires that end as a hook around the source of their own transistor: options tied for good.

A short bar across the end of a source and onto the body beside it is a supply pin (``find_ties``).
Where a mask option ties an input, that bar is part of the gate wire: the wire crosses the channel,
turns back beside it and ends over the far end of the source, partly on the body. The source has no
other metal near it, so either it hangs in the air or the bar feeds it, and with it the wire.

What is found is an inference and is reported as one.
"""
from __future__ import annotations

from collections import defaultdict

import cv2
import numpy as np

from ..segmentation.classes import ND, NF, PD, PF

BODY = {PD: NF, ND: PF}
TEXT = "tied for good: this gate wire turns back around the source of its own transistor and ends across it on the body, as a supply pin does"


def _pieces(seg, metal, *, crack=9):
    """Region -> regions of the same strip that only a crack parts from it."""
    r, lab, out = seg.runs, seg.label, defaultdict(set)
    for i in np.flatnonzero((r.metal <= 1) & (r.e - r.s <= crack) & (r.length >= 4) & (r.a != r.b) & (lab[r.a] == lab[r.b])):
        out[int(r.a[i])].add(int(r.b[i]))
        out[int(r.b[i])].add(int(r.a[i]))
    return out


def hooked(seg, metal, ml, sites, *, near=16, thick=(8, 20), cover=0.7, body=0.6, rim=9, past=40):
    """List of (metal, region, is it ground?, place, text), one per gate wire that ends as such a hook."""
    lab, st, T = seg.label, seg.stats, seg.tiles
    crumbs, out, done = _pieces(seg, metal), [], set()
    others = defaultdict(set)
    for s in sites:
        for t in (s.a, s.b):
            others[t].add(s.metal)
    for s in sites:
        if s.kind != "gate" or s.a == s.b:
            continue
        for p, o in ((s.a, s.b), (s.b, s.a)):
            strip = {p} | {t for t in crumbs[p] if t != o}
            if (s.metal, p) in done or lab[p] not in BODY or any(others[t] - {s.metal} for t in strip):
                continue
            x0, y0 = st[list(strip), 0].min(), st[list(strip), 1].min()
            x1, y1 = (st[list(strip), 0] + st[list(strip), 2]).max(), (st[list(strip), 1] + st[list(strip), 3]).max()
            box = [int(v) for v in (x0, y0, x1, y1)]
            w = slice(max(box[1] - rim - 4, 0), box[3] + rim + 4), slice(max(box[0] - rim - 4, 0), box[2] + rim + 4)
            around = cv2.dilate(np.isin(T[w], list(strip)).astype(np.uint8), np.ones((2 * rim + 1, 2 * rim + 1), np.uint8)) > 0
            if set(np.unique(ml[w][around])) - {0, s.metal}:
                continue                                     # a contact of its own, or a neighbour's wire: no hook around it
            t, m = (T, ml) if s.axis == 0 else (T.T, ml.T)   # the channel runs down, the arm lies across
            u0, v0, u1, v1 = box if s.axis == 0 else (box[1], box[0], box[3], box[2])
            down = st[o, 1 - s.axis] + st[o, 3 - s.axis] / 2 < (v0 + v1) / 2
            rows = np.arange(v1, min(v1 + near + thick[1] + 24, len(m))) if down else np.arange(v0 - 1, max(v0 - near - thick[1] - 24, -1), -1)
            arm = (m[rows, u0:u1] == s.metal).mean(1) >= cover
            if not arm.any() or arm.argmax() > near:
                continue
            a = int(arm.argmax())
            n = int((~np.r_[arm[a:], False]).argmax())
            if not thick[0] <= n <= thick[1] or a + n >= len(rows):
                continue
            gap = t[rows[:a], u0:u1]
            if (np.isin(lab[gap], (NF, PF)) & (gap > 0)).any():
                continue                                     # body between them: a wire beside the strip, not across its end
            beyond = lab[t[rows[a + n:a + n + near], u0:u1]] * (t[rows[a + n:a + n + near], u0:u1] > 0)
            seen = t[rows[a + n:a + n + near], u0:u1] > 0
            if not seen.any() or (beyond[seen] == BODY[int(lab[p])]).mean() < body:
                continue
            mid = rows[a + n // 2]
            left, right = m[mid, max(u0 - past, 0):u0][::-1] == s.metal, m[mid, u1:u1 + past] == s.metal
            if left.all() == right.all() and left.all():
                continue                                     # a wire that passes by
            free = [q for q, line in ((-1, left), (1, right)) if not line.all()]
            tip = any(BODY[int(lab[p])] in lab[k[k > 0]] for q in free
                      for k in [t[mid, max(u0 - past, 0):u0] if q < 0 else t[mid, u1:u1 + past]])
            if not tip:
                continue
            done.add((s.metal, p))
            at = (int(u0 + u1) // 2, int(mid)) if s.axis == 0 else (int(mid), int(u0 + u1) // 2)
            out.append((int(s.metal), int(p), bool(lab[p] == ND), at, TEXT))
    return out
