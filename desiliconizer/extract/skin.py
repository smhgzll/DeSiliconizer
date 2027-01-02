"""What the surface of the metal tells about the silicon below it, on dies photographed so sharply that it shows.

Metal dips into a contact window and looks darker and yellower there. That gives contacts on wires, and it tells
straps from wires: a lone piece of metal that no gate and no other wire belongs to, and that touches one diffusion
and the body around it, ties the source to its body. Such straps name the supplies.
"""
from __future__ import annotations

import cv2
import numpy as np
from scipy import ndimage

from ..segmentation.classes import ND, NF, PD, PF
from ..segmentation.repair import free_ends
from ..segmentation.wells import run_length

DARK_CONTACT = 20.0      # levels, darker and yellower than the metal around (wells.surface): a window
DARK_END = 10.0          # enough where metal ends over a strip: it would have no purpose there without a contact
SLIM = 2.5               # added per px that the wire looks narrower than wires do here: the steep sides of a window are dark
SHORT = (26, 5.0)        # a window shorter than this, px, has to be this much darker: metal over a strip is yellower too
DARK_MAYBE = 6.0         # below this the metal is plain
DARK_BODY = 7.0          # the same for a strap over its body


def line_along(light, on, axis, *, share=0.7):
    """How deep a dark line that runs along a wire lies between its brighter sides, in levels: the edge of a strip below it.

    A window is dark over its whole width, and grains in the metal are no line: it is dark all the way.
    """
    v, m = (light, on) if axis == 0 else (light.T, on.T)
    p = np.array([np.percentile(r[k], (50, 80)) for r, k in zip(v, m) if k.mean() >= share], float)
    if len(p) < 5:
        return 0.0
    i = 1 + int(p[1:-1, 1].argmin())
    return float(min(p[:i, 0].max(), p[i + 1:, 0].max()) - p[i, 1])


def contact_windows(shade, ml, widest, *, light=None, least=(16, 8), longest=70, beyond=8, line=22):
    """(metal, box, axis, strength) of the contact windows seen on wires, metal narrower than ``widest`` px.

    ``axis`` 0 means that the wire runs along x. A dark stretch longer than ``longest`` is parted where it is lighter.
    One shorter or narrower than ``least`` is a line that crosses the wire, or its dark edge. ``line``: see ``line_along``.
    """
    whole = cv2.morphologyEx((ml > 0).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)) > 0     # dirt nibbles at the edges
    across, up = run_length(whole, 1), run_length(whole, 0)
    width = np.minimum(across, up)
    wire = (width < widest) & (ml > 0)
    usual = float(np.median(width[wire])) if wire.any() else 0.0
    out, todo = [], [(0, 0, (shade >= DARK_MAYBE) & wire, DARK_MAYBE)]
    while todo:
        ox, oy, on, level = todo.pop()
        n, piece, st, _ = cv2.connectedComponentsWithStats(on.astype(np.uint8), connectivity=4)
        for i in range(1, n):
            x, y, w, h, area = (int(v) for v in st[i])
            if max(w, h) < least[0] or area < least[0] * least[1] / 2:
                continue
            q = piece[y:y + h, x:x + w] == i
            box = slice(oy + y, oy + y + h), slice(ox + x, ox + x + w)
            if max(w, h) > longest and level < 30:
                todo.append((ox + x, oy + y, q & (shade[box] >= level + 2), level + 2))
                continue
            top = float(np.percentile(shade[box][q], 90)) + SLIM * (usual - float(np.median(width[box][q])))
            m = np.bincount(ml[box][q])
            axis = 1 if np.median(up[box][q]) >= np.median(across[box][q]) else 0
            if (h if axis else w) < least[0] or (w if axis else h) < least[1]:
                continue
            across_it = up if axis == 0 else across          # broad metal on both sides: dirt has bitten a piece out of it
            c = [(oy + y + h // 2, ox + x - beyond), (oy + y + h // 2, ox + x + w - 1 + beyond)] if axis == 0 else \
                [(oy + y - beyond, ox + x + w // 2), (oy + y + h - 1 + beyond, ox + x + w // 2)]
            if all(0 <= j < ml.shape[0] and 0 <= i_ < ml.shape[1] and across_it[j, i_] >= widest for j, i_ in c):
                continue
            if light is not None and line_along(light[box], ml[box] == m.argmax(), axis) >= line:
                continue
            out.append((int(m.argmax()), (ox + x, oy + y, ox + x + w, oy + y + h), axis, top))
    return out


def opened_windows(opened, ml, widest, broad=None, *, least=(12, 9), limit=-0.25, strength=60.0):
    """The same where the oxide tells it (oxide.py): thin oxide below a wire was opened for a contact, there is no other use for it.

    Metal wider than ``broad`` px is no gate either: a pad or a strap with a contact below.
    """
    whole = cv2.morphologyEx((ml > 0).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)) > 0
    across, up = run_length(whole, 1), run_length(whole, 0)
    width = np.minimum(across, up)
    on = (opened < limit) & (ml > 0) & ((width < widest) | (width > (broad or np.inf)))
    n, piece, st, _ = cv2.connectedComponentsWithStats(on.astype(np.uint8), connectivity=4)
    out = []
    for i in range(1, n):
        x, y, w, h, area = (int(v) for v in st[i])
        if max(w, h) < least[0] or min(w, h) < least[1] or area < least[0] * least[1]:
            continue
        box = slice(y, y + h), slice(x, x + w)
        q = piece[box] == i
        axis = 1 if np.median(up[box][q]) >= np.median(across[box][q]) else 0
        out.append((int(np.bincount(ml[box][q]).argmax()), (x, y, x + w, y + h), axis, float(-strength * opened[box][q].mean())))
    return out


def capped(opened, thick, tiles, lab, ml, sizes, *, limit=-0.25, side=(4, 9), going_on=0.35, share=0.5, body=0.4):
    """Metal that ends at diffusion inside an opening of the oxide: [(metal, box, axis, regions)]. A contact, however wide.

    The source and the drain on both sides of a gate must not meet around its end, so a gate ends over the body, with
    thin oxide around. Around the end of a contact the diffusion goes on. Where three sides of the metal show the same
    diffusion, below thin oxide or right behind the rim, the opening lies inside that strip: a contact too. ``thick`` tells the regions below thin oxide
    (below 0) from those outside the opening. ``sizes``: least width and most length in px of the metal in the opening;
    small pieces are cracks, and along a long channel its end may be read wrong.

    What lies at an end has to reach beyond it. The thin oxide in the opening of a gate shows as slivers along both sides of
    the metal, and those stop where the metal does.
    """
    on = ((opened < limit) & (ml > 0)).astype(np.uint8)
    on = (cv2.morphologyEx(on, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)) & (ml > 0)).astype(np.uint8)
    n, piece, st, _ = cv2.connectedComponentsWithStats(on, connectivity=4)
    beside = nearest_region(tiles, 10)
    near = np.where((beside > 0) & (thick[beside] < 0), beside, 0)
    out, (a, b) = [], side
    reach = np.array([(0, 0, 0, 0)] + [(0, 0, 0, 0) if q is None else (q[0].start, q[0].stop, q[1].start, q[1].stop) for q in ndimage.find_objects(tiles)])

    def beyond(t, k, edge):
        """Which of these regions go on past ``edge``? ``k``: up, down, left, right."""
        return reach[t, k] <= edge - a if k in (0, 2) else reach[t, k] >= edge + a

    def around(x, y, w, h, m):
        """The kind of diffusion on at least three sides of the metal, and the regions; 0 if there is none.

        With thin oxide on two opposite sides it looks like a channel: then thin oxide has to show the diffusion at an end too.
        """
        kinds, found, open_ = [], [], []
        for q in ((slice(max(y - b, 0), max(y - a, 1)), slice(x + 2, x + w - 2)), (slice(y + h + a, y + h + b), slice(x + 2, x + w - 2)),
                  (slice(y + 2, y + h - 2), slice(max(x - b, 0), max(x - a, 1))), (slice(y + 2, y + h - 2), slice(x + w + a, x + w + b))):
            t = beside[q][ml[q] != m]
            open_.append(0.0)
            if len(t) < 0.3 * ml[q].size or not len(t):
                continue
            v = np.bincount(lab[t[t > 0]], minlength=4) / len(t)
            kinds += [k for k in (PD, ND) if v[k] > share]
            open_[-1] = max(((lab[t[t > 0]] == k) & (thick[t[t > 0]] < 0)).sum() / len(t) for k in (PD, ND))
            found += t[t > 0].tolist()
        channel = any(min(open_[i:i + 2]) > share and max(open_[2 - i:4 - i]) < share / 2 for i in (0, 2))
        return (kinds[0], found) if len(kinds) >= 3 and len(set(kinds)) == 1 and not channel else (0, found)

    for i in range(1, n):
        x, y, w, h, area = (int(v) for v in st[i])
        if min(w, h) < sizes[0] or max(w, h) > sizes[1]:
            continue
        m = int(np.bincount(ml[y:y + h, x:x + w][piece[y:y + h, x:x + w] == i]).argmax())
        axis, caps, found = int(h >= w), [], []
        for q, k, edge in (((slice(max(y - b, 0), max(y - a, 1)), slice(x + 2, x + w - 2)), 0, y), ((slice(y + h + a, y + h + b), slice(x + 2, x + w - 2)), 1, y + h)) if axis else \
                (((slice(y + 2, y + h - 2), slice(max(x - b, 0), max(x - a, 1))), 2, x), ((slice(y + 2, y + h - 2), slice(x + w + a, x + w + b)), 3, x + w)):
            if not ml[q].size or (ml[q] == m).mean() > going_on:
                continue
            t = near[q][(ml[q] == 0) & (near[q] > 0)]
            t = t[beyond(t, k, edge)]
            v = np.bincount(lab[t], minlength=4) / ml[q].size
            caps.append(PD if v[PD] > share else ND if v[ND] > share else 0 if v.sum() - v[PD] - v[ND] > body else None)
            found += t.tolist()
        caps = {c for c in caps if c is not None}
        if len(caps) == 1 and 0 not in caps:
            kind = caps.pop()
            found += near[max(y - 6, 0):y + h + 6, max(x - 6, 0):x + w + 6].ravel().tolist()
            v, k = np.unique([t for t in found if t], return_counts=True)
            out.append((m, (x, y, x + w, y + h), axis, [int(t) for t, c in zip(v, k) if lab[t] == kind and c >= 20]))
        else:
            kind, found = around(x, y, w, h, m)
            if kind:
                v, k = np.unique(found, return_counts=True)
                out.append((m, (x, y, x + w, y + h), axis, [int(t) for t, c in zip(v, k) if lab[t] == kind and c >= 20]))
    return out


def beside_window(box, axis, nearest, lab, *, off=5, share=0.7):
    """The strips on both sides of a window on a wire: regions of one kind of diffusion, or nothing."""
    x0, y0, x1, y1 = box
    h, w = nearest.shape
    found = []
    for k in (-1, 1):
        if axis:
            c = x0 - off if k < 0 else x1 - 1 + off
            t = nearest[y0:y1, min(max(c, 0), w - 1)]
        else:
            c = y0 - off if k < 0 else y1 - 1 + off
            t = nearest[min(max(c, 0), h - 1), x0:x1]
        v, n = np.unique(t[t > 0], return_counts=True)
        on = np.isin(lab[v], (PD, ND))
        found.append(int(v[on][n[on].argmax()]) if on.any() and n[on].sum() >= share * len(t) else 0)
    a, b = found
    return [] if a and b and lab[a] != lab[b] else sorted({t for t in (a, b) if t})


def nearest_region(tiles, reach):
    """The region next to every pixel, 0 farther than ``reach`` from any."""
    d, near = cv2.distanceTransformWithLabels((tiles == 0).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    of = np.zeros(near.max() + 1, np.int32)
    of[near[tiles > 0]] = tiles[tiles > 0]
    return np.where(d <= reach, of[near], 0)


def strip_ends(tiles, lab, shade, ml, most, *, back=18, reach=23, lateral=(4, 25), least=25, share=0.7, rest=0.3, none=0.2,
               pad=30, neck=32):
    """(metal, region, box, axis, strength) where a wire, at most ``most`` px wide, ends at a strip: only a contact ends there.

    The strip shows before the end of the wire, or on one side of its last ``back`` px while there is bare body before it
    and on the other side. A strip on both sides goes on below: that is a crossing or a channel. ``strength`` tells how
    dark and yellow the metal is there, as in ``contact_windows``. An end up to ``pad`` px wide counts if a window shows,
    or if the metal is a wire somewhere up to ``neck`` px behind it: its end was drawn wider for the contact.
    """
    def side(q):
        q = q[q > 0]
        if len(q) < least:
            return 0, 0.0
        v, n = np.unique(q, return_counts=True)
        on = np.isin(lab[v], (PD, ND))
        return (int(v[on][n[on].argmax()]), float(n[on].sum() / n.sum())) if on.any() else (0, 0.0)
    out = []
    for axis, to, tip, a, b in free_ends((ml > 0).astype(np.uint8), narrow=5, wide=pad):
        turn = (lambda z: z) if axis == 0 else (lambda z: z.T)
        t = turn(tiles)
        along = slice(max(tip - back, 0), tip + 1) if to > 0 else slice(tip, tip + back + 1)
        before = side(t[a:b, tip + 3:tip + 3 + reach] if to > 0 else t[a:b, max(tip - 2 - reach, 0):max(tip - 2, 0)])
        lo, hi = side(t[max(a - lateral[1], 0):max(a - lateral[0], 0), along]), side(t[b - 1 + lateral[0]:b - 1 + lateral[1], along])
        if before[1] >= share:
            r = before[0]
        elif before[1] < rest and max(lo[1], hi[1]) >= share and min(lo[1], hi[1]) <= none:
            r = max(lo, hi, key=lambda q: q[1])[0]
        else:
            continue
        on = turn(ml)[a:b, along]
        m = int(np.bincount(on[on > 0]).argmax())
        box = (along.start, a, along.stop, b) if axis == 0 else (a, along.start, b, along.stop)
        v = float(np.percentile(turn(shade)[a:b, along][on == m], 75))
        if b - a > most and v < DARK_END:
            c = [tip - to * i for i in range(neck // 2, neck + 1) if 0 <= tip - to * i < t.shape[1]]
            on = (turn(ml)[max(a - 3, 0):b + 3, c] == m).sum(0)
            if not (on > 0).all() or min(on, default=most + 1) > most:
                continue
        out.append((m, r, box, axis, v))
    return out


def lone_bars(sites, ml, ms, tiles, lab, *, fill=0.8, off=(8, 24), share=0.8, seen=0.25):
    """Metal read as a gate that no wire belongs to: a plain bar over one kind of diffusion, with bare body beyond both ends.

    A gate that nothing leads to has no purpose. A strap looks like that.
    """
    of = {}
    for s in sites:
        of.setdefault(s.metal, []).append(s)
    out = set()
    for m, q in of.items():
        x, y, w, h, a = (int(v) for v in ms[m][:5])
        if a < fill * w * h or not any(s.kind == "gate" for s in q) or len({int(lab[t]) for s in q for t in (s.a, s.b)}) != 1:
            continue
        ends = [(slice(y, y + h), slice(max(x - off[1], 0), max(x - off[0], 0))), (slice(y, y + h), slice(x + w + off[0], x + w + off[1]))] \
            if w > h else [(slice(max(y - off[1], 0), max(y - off[0], 0)), slice(x, x + w)), (slice(y + h + off[0], y + h + off[1]), slice(x, x + w))]
        for e in ends:
            c = lab[tiles[e][tiles[e] > 0]]
            if (ml[e] > 0).any() or len(c) <= seen * tiles[e].size or np.isin(c, (NF, PF)).mean() < share:
                break
        else:
            out.add(m)
    return out


def body_straps(tiles, lab, conf, skin, ml, ms, gates=(), opened=None, thick=None, *, reach=22, area=(300, 30000), longest=700, share=0.08, least=60,
                thin=-0.2, mostly=0.4):
    """(metal, region, confidence) for every region that a strap ties to its body.

    ``gates`` are the pieces of metal that have a channel below. A piece that touches p+ and the n substrate and nothing
    else is one on VDD, one that touches n+ and the p-well is one on GND. Over the body it has to look like a contact or
    like metal over thin oxide: a wire that merely crosses field to reach a strip does not.
    ``opened``: where the oxide is known (oxide.py), the strap lies in one opening that shows both the strip and the body.
    ``thick``: the same per region. A region on thick oxide next to the opening says nothing about what lies inside it.
    """
    known, tint, dark = skin[:3]
    near = nearest_region(tiles, reach)
    out = []
    for m in range(1, len(ms)):
        x, y, w, h, a = (int(v) for v in ms[m][:5])
        if m in gates or not area[0] <= a <= area[1] or max(w, h) > longest:
            continue
        s = slice(y, y + h), slice(x, x + w)
        k = (ml[s] == m) & known[s] & (near[s] > 0)
        if opened is not None:
            k = (ml[s] == m) & (near[s] > 0)
            if (opened[s][k] < thin).sum() < mostly * a:
                continue
            k &= opened[s] < thin
            if thick is not None:
                k &= thick[near[s]] < 0.5
        n = int(k.sum())
        if n < least:
            continue
        t = near[s][k]
        c, v, z = lab[t], tint[s][k], dark[s][k]
        for strip, body in ((PD, NF), (ND, PF)):
            on, off = c == strip, c == body
            if min(on.sum(), off.sum()) < share * n or on.sum() + off.sum() < 0.93 * n:
                continue
            if opened is None and np.median(z[off]) < DARK_BODY and np.median(v[off]) < 0:
                continue
            ids, k_ = np.unique(t[on], return_counts=True)
            out += [(m, int(i), float(min(conf[i], 0.95))) for i, q in zip(ids, k_) if q >= max(0.15 * on.sum(), 12)]
    return out
