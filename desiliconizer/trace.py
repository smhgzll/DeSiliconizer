"""Explain a connection: the weakest-evidence chain that joins two places on the die."""
from __future__ import annotations

import heapq
import math
from collections import defaultdict

import numpy as np


def _node(res, x, y):
    m = int(res.raw.metal_lbl[y, x])
    if m:
        return ("m", m)
    t = int(res.seg.tiles[y, x])
    return ("d", t) if t else None


def links(res):
    """Every accepted connection as (node, node, confidence, note, (x, y))."""
    lab, out = res.seg.label, []
    for q in res.raw.links:
        b = q.site.box if hasattr(q.site, "box") else (*q.site, *q.site)
        note = f"{q.ev.source}: {q.ev.note}" if q.ev else f"image: diffusion below metal ({q.site.why})"
        out.append((q.a, q.b, q.conf, note, ((b[0] + b[2]) // 2, (b[1] + b[3]) // 2)))
    r = res.seg.runs
    for i in np.flatnonzero((r.a != r.b) & (r.metal <= 1) & (r.e - r.s <= 12) & (r.length >= 6) & (lab[r.a] == lab[r.b]) & (lab[r.a] >= 2)):
        p, q = int(r.p0[i] + r.p1[i]) // 2, int(r.s[i] + r.e[i]) // 2
        out.append((("d", int(r.a[i])), ("d", int(r.b[i])), 0.9, "image: strip split by a speck", (p, q) if r.axis[i] == 0 else (q, p)))
    return out


def explain(res, p, q):
    """Most credible chain of connections from p to q, as a list of (conf, note, xy).

    Each end is a point (x, y), or "vdd" / "gnd".
    """
    a, b = (("s", int(v == "vdd")) if isinstance(v, str) else _node(res, *v) for v in (p, q))
    if a is None or b is None:
        return None
    adj = defaultdict(list)
    for u, v, c, note, xy in links(res):
        w = -math.log(max(min(c, 0.999), 1e-3)) + 1e-3
        adj[u].append((v, w, c, note, xy))
        adj[v].append((u, w, c, note, xy))
    best, back, heap = {a: 0.0}, {}, [(0.0, a)]
    while heap:
        dist, u = heapq.heappop(heap)
        if u == b:
            path = []
            while u != a:
                u, step = back[u]
                path.append(step)
            return path[::-1]
        if dist > best[u]:
            continue
        for v, w, c, note, xy in adj[u]:
            if dist + w < best.get(v, math.inf):
                best[v] = dist + w
                back[v] = (u, (round(c, 3), note, xy))
                heapq.heappush(heap, (dist + w, v))
    return []
