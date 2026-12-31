"""From overlap sites to nets: decide contacts, merge conductors, emit transistors."""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, replace

import cv2
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import breadth_first_order, connected_components, maximum_flow
from scipy.spatial import cKDTree

from ..imaging.features import Features
from ..ir.model import Contact, Design, Evidence, Issue, Net, Transistor
from ..segmentation.contacts import arcs_at, beside, enclosed_tips, filled_crossings, flush_ends, past_edge, rims_at_edges, ring_on_wire
from ..segmentation.metalgate import ND, NF, NO_LINE, PD, PF, Segmentation, askable, channel_line, no_line, open_way, outlined
from .metalgate import Raw, widen
from .alike import look_alikes
from .bridged import below_supply, bridges, ends_at_wire, ends_before_wire
from .loose import elbow_ends, ends_alone, loose_ends, marked_ends, slotted, with_own_contact
from .repeat import copies, heal, heal_contacts, pool_median, support
from .skin import DARK_CONTACT, DARK_END, DARK_MAYBE

EQUAL_PX = 144         # metal within this many pixels has to agree before a place says something about another
RIM_SEEN = 8.0         # rim across a thin wire in the photo of the metal; plain crossings stay below 5
ARCS_SEEN = 10.0       # two arcs across the wire: with a ring in the other photo 61 of 62 such crossings were known contacts
ARCS_ALONE = 15.0      # and so strong they need no ring: 161 of 162 such crossings were known contacts, the other one is a contact by eye
MANY, ODD_ONE = 12, 0.05     # one contact that so many copies of the cell do not have is none (docs/BENCHMARKS.md)
BUMP_YES = 40.0        # rim darkness beside the wire that proves a p+ contact on its own
STUB_PX = 18           # diffusion showing beyond the last wire, at most this long, is a contact margin
BUMP_MAYBE = 20.0      # below this the picture speaks against a contact and no rule may add one


class UnionFind:
    def __init__(self):
        self.p = {}

    def find(self, x):
        p = self.p
        p.setdefault(x, x)
        while p[x] != x:
            p[x] = p[p[x]]
            x = p[x]
        return x

    def union(self, a, b):
        a, b = self.find(a), self.find(b)
        if a != b:
            self.p[b] = a
        return a


def rim_bump(L, metal, box, axis):
    """Extra darkness beside a wire at the middle of a crossing (contact rim peeking out)."""
    x0, y0, x1, y1 = box
    if axis == 0:                                   # diffusion vertical, wire horizontal
        w = L[max(y0 - 8, 0):y1 + 8, x0:x1].astype(np.float32)
        m = metal[max(y0 - 8, 0):y1 + 8, x0:x1] > 0
    else:
        w = L[y0:y1, max(x0 - 8, 0):x1 + 8].T.astype(np.float32)
        m = metal[y0:y1, max(x0 - 8, 0):x1 + 8].T > 0
    n = w.shape[1]
    if n < 24 or w.shape[0] < 16 or not m.any(0).all():
        return 0.0
    dark = np.maximum(180 - w, 0)
    rows = np.arange(w.shape[0])[:, None]
    top, bot = m.argmax(0), w.shape[0] - 1 - m[::-1].argmax(0)
    best = -1e9
    for sel in ((rows < top - 1) & (rows >= top - 11), (rows > bot + 1) & (rows <= bot + 11)):
        v = (dark * sel).sum(0)
        c = n // 2
        side = np.r_[v[2:max(c - 9, 3)], v[min(c + 10, n - 3):n - 2]]
        best = max(best, float(v[c - 6:c + 7].mean() - side.mean()))
    return best


SPLIT_PX = 5                # drawn outlines are 6-9 px wide


def _vote_kind(sites, same, *, unsure=0.72, min_copies=4, share=0.8):
    """Settle places that could be a gate or a crossing by what their clear copies show."""
    kinds = [s.kind for s in sites]
    clear = np.array([s.conf >= unsure for s in sites])
    n = 0
    for s, g in zip(sites, same):
        q = [kinds[j] for j in g if clear[j]]
        if s.conf >= unsure or len(q) < min_copies:
            continue
        k = max(("gate", "cross"), key=q.count)
        if q.count(k) < share * len(q):
            continue
        if k != s.kind:
            s.kind, n = k, n + 1
            s.why = f"rule: unclear here ({s.why}); {q.count(k)} of {len(q)} clear equal places are a {'gate' if k == 'gate' else 'plain crossing'}"
        s.conf = max(s.conf, min(0.9, 0.6 + 0.03 * len(q)) * q.count(k) / len(q))
    return n


@dataclass
class Link:
    """A proposed connection between two conductors, with the evidence for it."""
    a: tuple
    b: tuple
    conf: float
    site: object = None
    ev: Evidence = None          # set for contacts, None for diffusion passing below metal


def _logodds(c):
    c = min(max(c, 0.5), 0.995)
    return max(1, int(100 * np.log(c / (1 - c))))


def ends_inside(ml, s, *, least=40, far=8):
    """The metal, other than that of crossing ``s``, that enters the gap in the strip and ends there; 0 if none.

    A strip may pass below one wire to reach the end of the next. The end is what it was drawn for.
    """
    x0, y0, x1, y1 = s.box
    n = np.bincount(ml[y0:y1, x0:x1].ravel())
    n[[0, s.metal]] = 0
    m = int(n.argmax())
    if n[m] < least:
        return 0
    on = ml[max(y0 - far, 0):y1 + far, max(x0 - far, 0):x1 + far] == m
    on = on if s.axis == 0 else on.T                         # the wires run from the first column to the last
    return m if on[:, :far - 3].any() != on[:, 3 - far:].any() else 0


def min_cut(links, src, dst):
    """Least-evidenced links to drop so that ``src`` and ``dst`` are apart: (indices, capacity)."""
    ids = {}
    nid = lambda k: ids.setdefault(k, len(ids))              # noqa: E731
    nid(src), nid(dst)
    if not links:
        return set(), 0
    e = np.array([(nid(q.a), nid(q.b), 10 ** 6 if q.ev and q.ev.source == "manual" else _logodds(q.conf)) for q in links], np.int64)
    n = len(ids)
    g = coo_matrix((np.r_[e[:, 2], e[:, 2]], (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), (n, n)).tocsr()
    g.data = np.minimum(g.data, 2 ** 28)
    g = g.astype(np.int32)
    flow = maximum_flow(g, ids[src], ids[dst])
    if not flow.flow_value:
        return set(), 0
    res = g - flow.flow
    res.data = (res.data > 0).astype(np.int8)
    res.eliminate_zeros()
    side = np.zeros(n, bool)
    side[breadth_first_order(res, ids[src], return_predecessors=False)] = True
    return {i for i in range(len(links)) if side[e[i, 0]] != side[e[i, 1]]}, int(flow.flow_value)


def _concluded_cut(links, src, dst, notes):
    """The least-evidenced of the links with one of ``notes`` that part ``src`` from ``dst``; none if the others join them as well."""
    seen = Evidence("manual", 1.0, "")
    c, _ = min_cut([q if q.ev is not None and q.ev.note in notes else Link(q.a, q.b, q.conf, q.site, seen) for q in links], src, dst)
    return c if all(links[i].ev is not None and links[i].ev.note in notes for i in c) else set()


def _untangled(links, pairs, notes):
    """{number of a link: the pair it was dropped for}: which of the links with one of ``notes`` have to go so that no pair is joined any more.

    One wrong link often joins the outputs of many transistors to their gates. So first go those that part the most
    pairs by themselves, and of equal ones the least-evidenced. Pairs that also hang together by what was seen are left."""
    out, todo = {}, list(pairs)
    soft = [i for i, q in enumerate(links) if q.ev is not None and q.ev.note in notes]
    ids = {}
    for q in links:
        ids.setdefault(q.a, len(ids)), ids.setdefault(q.b, len(ids))
    ends = np.array([(ids[q.a], ids[q.b]) for q in links]).reshape(-1, 2)
    todo = [p for p in todo if p[0] in ids and p[1] in ids]

    def nets(without):
        on = np.ones(len(links), bool)
        on[list(without)] = False
        return connected_components(coo_matrix((np.ones(on.sum()), ends[on].T), (len(ids), len(ids))), directed=False)[1]
    while todo:
        now = nets(out)
        todo = [p for p in todo if now[ids[p[0]]] == now[ids[p[1]]]]
        tangled = {now[ids[p[0]]] for p in todo}
        parts = []
        for i in soft:
            if i not in out and now[ends[i, 0]] in tangled:
                n = nets([*out, i])
                if apart := [p for p in todo if n[ids[p[0]]] != n[ids[p[1]]]]:
                    parts.append((len(apart), -links[i].conf, i, apart[0]))
        if not parts:
            break
        _, _, i, pair = max(parts, key=lambda q: q[:2])
        out[i] = pair
    for p in todo:
        rest = [i for i in range(len(links)) if i not in out]
        for i in _concluded_cut([links[i] for i in rest], *p, notes):
            out[rest[i]] = p
    return out


def merge_links(uf, links, gates, *, certain=0.97):
    """Accept links best first, refusing any that shorts better-evidenced transistors."""
    side = defaultdict(set)
    gates = list(gates)

    def enter(i, g):
        side[uf.find(("d", g.a))].add(i)
        side[uf.find(("d", g.b))].add(i)
    for i, g in enumerate(gates):
        enter(i, g)
    kept, refused = [], []
    for q in sorted(links, key=lambda q: -q.conf):
        a, b = uf.find(q.a), uf.find(q.b)
        if a != b:
            hurt = sum(max(gates[i].conf - 0.5, 0.05) for i in side[a] & side[b])
            if hurt > max(q.conf - 0.5, 0.05) and not (q.ev and q.ev.source == "manual"):
                refused.append(q)
                if q.ev is None and not getattr(q.site, "narrow", False):       # a gate mistaken for a crossing
                    s = replace(q.site, kind="gate", conf=0.6, why="would short other transistors if it were a crossing")
                    gates.append(s)
                    enter(len(gates) - 1, s)
                continue
            r = uf.union(a, b)
            side[r] = side[a] | side[b]
        kept.append(q)
    return gates, kept, refused


def _weight(links, where, *, near=24):
    """Evidence of a few links together. What was seen at one place counts once."""
    best = {}
    for q in links:
        x0, y0, x1, y1 = where(q)
        p = (x0 + x1) / 2, (y0 + y1) / 2
        k = next((k for k in best if abs(k[0] - p[0]) <= near and abs(k[1] - p[1]) <= near), p)
        best[k] = max(best.get(k, 0), _logodds(q.conf))
    return sum(best.values()), len(best)


def _outvoted(refused, kept, gates, uf, base, where, *, least=2):
    """Links that kept better evidence out: [(links, reason)].

    A metal can feed only one side of a row of transistors. Which side got it was a matter of the single
    best contact, but several contacts of the other side together may say more than that one.
    """
    root = UnionFind()
    root.p = dict(base)
    canon = lambda k: root.find(k) if k[0] != "s" else k     # noqa: E731
    plain = [Link(canon(q.a), canon(q.b), q.conf, q.site, q.ev) for q in kept]
    groups, out = defaultdict(list), []
    for q in refused:
        if q.ev is not None and q.a[0] != "d" and q.b[0] == "d":
            groups[uf.find(q.a), uf.find(q.b)].append(q)
    for (net, strip), mine in groups.items():
        want, places = _weight(mine, where)
        if places < least:
            continue
        ends = [(uf.find(("d", g.a)), uf.find(("d", g.b)), g) for g in gates]
        other = sorted({canon(("d", g.b if a == strip else g.a)) for a, b, g in ends if {a, b} == {net, strip}})
        if not other:
            continue
        whole = [Link(other[0], u, 1.0, None, Evidence("manual", 1.0, "")) for u in other[1:]]     # all of that side
        c, _ = min_cut(plain + whole, other[0], canon(mine[0].a))
        c = [kept[i] for i in c if i < len(kept)]
        if c and all(q.ev is None or q.ev.source != "manual" for q in c) and _weight(c, where)[0] < want:
            out.append((c, f"both sides of a row of transistors, and {places} contacts of the other side say more"))
    return out


def _starved(places, links, gates, uf, *, least=3):
    """Contacts without a visible rim, where metal and a strip end at each other and nothing else feeds the strip.

    A window that takes in the body too, or as large as the end of the metal, shows no ring. Three
    transistors or more on one strip are no series stack: their common source has a contact somewhere.
    """
    node, fed, uses = UnionFind(), set(), defaultdict(set)
    at = lambda t: node.find(uf.find(("d", t)))              # noqa: E731
    for q in links:
        if q.a[0] == q.b[0] == "d" and q.conf > 0.6:
            node.union(uf.find(q.a), uf.find(q.b))
    for q in links:
        if q.a[0] != "d" and q.b[0] == "d":
            fed.add(at(q.b[1]))
    for i, g in enumerate(gates):
        uses[at(g.a)].add(i)
        uses[at(g.b)].add(i)
    out = []
    for s in places:
        n = len(uses[at(s.a)])
        if at(s.a) not in fed and n >= least:
            c = 0.6 + 0.3 * s.conf
            out.append(Link(("m", s.metal), ("d", s.a), c, s, Evidence("inferred", c, f"no rim seen, but the strip ends here below the end "
                            f"of the metal and nothing else feeds its {n} transistors")))
    return out


ENDS_THERE = "diffusion ends just past the wire"
PLAIN = {ENDS_THERE}         # seen here, and a strip that ends below a wire has a contact there whatever equal places show


def _ask_equals(metal, links, cross, todo, lab, contact, issues, *, least=4, share=0.8, tol=14, off=20):
    """Settle what a clean photo of the metal does not show at a crossing by all places with equal metal.

    Two such places nearly always agree about a contact (docs/BENCHMARKS.md). Contacts that were
    only concluded are dropped from ``links`` where none of the others has one. Returns what is left of ``todo``.
    """
    spot = lambda b: ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2) if len(b) == 4 else b            # noqa: E731
    shaky = [q for q in links if q.ev is not None and q.ev.source == "image" and getattr(q.site, "kind", "") == "cross"
             and q.ev.note not in PLAIN and "seen in the metal photo" not in q.ev.note and q.a[0] == "m"]
    ask = [q.site for q in shaky] + todo
    if not ask:
        return todo
    trees = {}
    for c in (PD, ND):
        has = [spot(getattr(q.site, "box", q.site)) for q in links if q.ev is not None and q.a[0] == "m" and lab[q.b[1]] == c]
        over = [spot(s.box) for s in cross if lab[s.a] == c]
        if has and over:
            trees[c] = cKDTree(has), cKDTree(over)
    left, wrong = [], set()
    for i, (s, v) in enumerate(zip(ask, look_alikes(metal, [spot(s.box) for s in ask], window=EQUAL_PX))):
        n = part = 0
        if int(lab[s.a]) in trees and len(v):
            has, over = trees[int(lab[s.a])]
            v = v[over.query(v[:, :2], distance_upper_bound=off)[0] <= off]           # a strip of this kind is crossed there too
            n = len(v)
            part = float((has.query(v[:, :2], distance_upper_bound=tol)[0] <= tol).mean()) if n else 0.0
        if i < len(shaky):
            if n >= least and part == 0:
                wrong.add(id(shaky[i]))
                issues.append(Issue("doubtful_contact", f"{shaky[i].ev.note}, but none of {n} places with the same metal has one; not used", s.box))
        elif n >= least and part >= share:
            contact(s, Evidence("rule", 0.5 + 0.45 * part, f"not visible here, but {part:.0%} of {n} places with the same metal have this contact"))
        else:
            left.append(s)
    links[:] = [q for q in links if id(q) not in wrong]
    return left


def _bridge(seg, f, uf, cross, gates, *, sure=0.6):
    """Join strips that dirt has parted (see ``bridged``); returns the links, with what speaks for them."""
    whole = UnionFind()
    whole.p = dict(uf.p)
    for s in cross:
        if s.conf > sure:
            whole.union(("d", s.a), ("d", s.b))
    strip = lambda t: whole.find(("d", int(t)))              # noqa: E731
    apart = {(min(g.a, g.b), max(g.a, g.b)) for g in gates}
    out = []
    for q in bridges(seg.tiles, seg.label, seg.stats, f.metal, f.marks, strip, apart, f.ridge):
        if not q.metal:
            uf.union(("d", q.a), ("d", q.b))
        c = 0.5 + 0.45 * q.share
        why = f"{q.share:.0%} of {q.places} places with the same metal show it whole, and no outline is to be seen" if q.places else \
            "neither photo shows a line across it"
        out.append(Link(("d", q.a), ("d", q.b), c, q.at, Evidence("rule", c, f"the strip is broken here over {q.gap} px, but {why}")))
    return out


def _loose(rim, metal, raw, seg, gates, links, uf, ties, cross=(), marks=None):
    """Contacts at transistor ends that would lead nowhere."""
    strip = UnionFind()
    strip.p = dict(uf.p)
    for q in links:
        if q.a[0] == q.b[0] == "d":
            strip.union(strip.find(q.a), strip.find(q.b))
    has = {strip.find(k) for q in links if {q.a[0], q.b[0]} != {"d"} for k in (q.a, q.b) if k[0] == "d"}
    got = loose_ends(rim, metal, raw.metal_lbl, seg.tiles, seg.label, seg.stats, gates, lambda t: strip.find(("d", t)), has, barred=ties)
    out = [Link(("m", m), ("d", t), 0.85, at, Evidence("image", 0.85, f"weak contact ring ({z}) on the only wire at a transistor end without a contact"))
           for m, t, at, z in got]
    if marks is not None:
        node = lambda t: strip.find(("d", t))                # noqa: E731
        alone = ends_alone(gates, node, has | {node(t) for _, t, _, _ in got})
        out += [Link(("m", m), ("d", t), 0.85, at, Evidence("image", 0.85, f"both ends of a long contact ({z:.0f}) on the only wire at a transistor end without one"))
                for m, t, at, z in slotted([s for s in cross if s.metal not in ties], marks, metal, node, alone)]
        known = defaultdict(list)
        for q in [*links, *out]:
            for a, b in ((q.a, q.b), (q.b, q.a)):
                if a[0] == "m" and b[0] == "d" and q.site is not None:
                    x0, y0, x1, y1 = q.site.box if hasattr(q.site, "box") else (*q.site[:2], *q.site[-2:])
                    known[a[1]].append(((x0 + x1) / 2, (y0 + y1) / 2))
        out += [Link(("m", m), ("d", t), 0.9, at, Evidence("rule", 0.9, f"a wire ends inside this diffusion, with a mark ({z:.0f}) at its end"))
                for m, t, at, z in (*marked_ends(metal, marks, raw.metal_lbl, seg.tiles, seg.label, known),
                                    *elbow_ends(metal, marks, raw.metal_lbl, seg.tiles, seg.label, known)) if m not in ties]
    return out


def runs_on(metal, box, axis, *, far=26, slack=4, least=6):
    """Does the wire that crosses at ``box`` go on beyond it on both sides? Then none of its ends is here, only a bend or a step."""
    x0, y0, x1, y1 = box
    M, (p0, g0, p1, g1) = (metal, (x0, y0, x1, y1)) if axis == 0 else (metal.T, (y0, x0, y1, x1))
    rows = slice(max(g0 - slack, 0), g1 + slack)
    sides = [(M[rows, q] > 0).sum(0) for q in (slice(max(p0 - far, 0), p0), slice(p1, p1 + far))]
    return all(len(v) == far and v.min() >= least for v in sides)


def _rings_on(s, grid, ml, slack=6):
    """Contact rings at the crossing ``s``, without those that lie on another wire: they are contacts of that one."""
    x0, y0, x1, y1 = (int(v) + d for v, d in zip(s.box, (-slack, -slack, slack, slack)))
    return [q for i in range(x0 // 64, x1 // 64 + 1) for j in range(y0 // 64, y1 // 64 + 1) for q in grid.get((i, j), ())
            if x0 <= q[0] <= x1 and y0 <= q[1] <= y1 and ml[int(q[1]), int(q[0])] in (0, s.metal)]


def _taps(found, links, gates, uf, rails):
    """Contacts that open to the body: they tie their metal to a supply.

    A source is tied to its body by one window over both. In the clean photo of the UM66T 454 of 464
    contacts with diffusion on one side and its body on another are on metal known as a supply. The
    others were on nets that drive gates, where a region is misread, or on supplies not known as such.
    ``found`` are (metal, place, regions of diffusion beside it, is the body p?, does no outline show round it?).

    A wire that drives gates but meets no diffusion at all may be tied to the body as well, to keep
    these gates on or off for good. A strip with too faint an outline looks the same, so there the
    body must be bare round every contact of the wire, and of one kind.
    """
    node, gating, fed = UnionFind(), set(), set()
    for q in links:
        if q.conf > 0.6 and q.a[0] != "s":
            node.union(uf.find(q.a), uf.find(q.b))
    at = lambda m: node.find(uf.find(("m", m)))              # noqa: E731
    for g in gates:
        if not g.plain:
            gating.add(at(g.metal))
    for q in links:
        if q.a[0] == "m" and q.b[0] == "d":
            fed.add(at(q.a[1]))
    out, open_to = [], defaultdict(set)
    for m, _, tiles, p_body, bare in found:
        open_to[at(m)].add((p_body, bare and not tiles))
    for m, xy, tiles, p_body, _ in found:
        k = at(m)
        fixed = k in gating and k not in fed and len(open_to[k]) == 1 and next(iter(open_to[k]))[1]
        if k in gating and not fixed or not tiles and k in fed:
            continue
        rail, c = rails[1] if p_body else rails[0], 0.9 if tiles else 0.8
        ev = Evidence("image", c, "contact open to the diffusion and to the body beside it" if tiles else
                      "gates tied to a supply: the only contact of their wire opens to the bare body" if fixed else
                      "the only contact of this metal opens to the body")
        out.append(Link(rail, ("m", m), c, xy, ev))
        out += [Link(("m", m), ("d", t), c, xy, ev) for t in tiles]
    return out


def bare_round(marks, metal, *, seen=5, shade=10, reach=30, share=0.16):
    """A test for places: is the silicon round a contact free of outlines, also of faint ones?

    In the clean photo of the UM66T faint lines cover 10 and 13 % of the surroundings of the two contacts
    that tie gates to the body, and 21 to 43 % where the wire leads to a strip that was not found.
    """
    h, w = metal.shape

    def bare(x, y):
        q = slice(max(y - reach - 8, 0), min(y + reach + 9, h)), slice(max(x - reach - 8, 0), min(x + reach + 9, w))
        away = cv2.distanceTransform((metal[q] == 0).astype(np.uint8), cv2.DIST_L2, 3) > shade
        yy, xx = np.ogrid[q]
        away &= (yy - y) ** 2 + (xx - x) ** 2 <= reach ** 2
        line = cv2.GaussianBlur(marks[q].astype(np.float32), (0, 0), 1) >= seen
        return away.sum() >= 300 and bool((away & line).sum() <= share * away.sum())
    return bare


def _gap(a, b):
    """The rectangle between two boxes; along an axis where they overlap, their common part."""
    out = []
    for k in (0, 1):
        out.append(sorted((max(a[k], b[k]), min(a[k + 2], b[k + 2]))))
    return out[0][0], out[1][0], out[0][1], out[1][1]


def _side_by_side(pieces, *, seam=4):
    """Width of a channel whose pieces lie next to each other, with the seams between them; 0 if they do not."""
    axis = {p[7].axis for p in pieces}
    if len(axis) > 1:
        return 0.0
    k = axis.pop()
    spans = sorted((p[6][k], p[6][k + 2]) for p in pieces)
    if any(b[0] - a[1] > seam or b[0] < a[1] - seam for a, b in zip(spans, spans[1:])):
        return 0.0
    return float(spans[-1][1] - spans[0][0])


def _merge_fingers(pieces, min_width, reach):
    """Join channel pieces of one device; drop lone slivers narrower than any drawn channel.

    Pieces are one transistor if they share type, gate, source and drain and lie close
    together, which is exactly how wide drivers are folded. Another gate between them means
    that they are places of their own, as in the row of an array.
    """
    boxes = np.array([p[6] for p in pieces]).reshape(-1, 4)
    kinds = {}
    kind = np.array([kinds.setdefault((p[0], p[1], *sorted(p[2:4])), len(kinds)) for p in pieces])

    def blocked(p, q):
        x0, y0, x1, y1 = _gap(p[6], q[6])
        hit = (boxes[:, 0] < x1 - 2) & (boxes[:, 2] > x0 + 2) & (boxes[:, 1] < y1 - 2) & (boxes[:, 3] > y0 + 2)
        return bool((hit & (kind != kinds[p[0], p[1], *sorted(p[2:4])])).any())
    groups = defaultdict(list)
    for p in pieces:
        groups[p[0], p[1], *sorted(p[2:4])].append(p)
    out, thin = [], []
    for v in groups.values():
        v.sort(key=lambda p: (p[6][1], p[6][0]))
        clusters = []
        for p in v:
            b = p[6]
            hit = [c for c in clusters if any(b[0] - reach < q[6][2] and q[6][0] < b[2] + reach
                                              and b[1] - reach < q[6][3] and q[6][1] < b[3] + reach and not blocked(p, q) for q in c)]
            near = [c for c in hit if any(b[0] - 14 < q[6][2] and q[6][0] < b[2] + 14
                                          and b[1] - 14 < q[6][3] and q[6][1] < b[3] + 14 for q in c)]
            hit = hit if len(v) > 3 else near            # folded device, or one channel split by dirt
            if hit:
                for c in hit[1:]:
                    hit[0].extend(c)
                    clusters.remove(c)
                hit[0].append(p)
            else:
                clusters.append([p])
        for c in clusters:
            w = max(sum(p[4] for p in c), _side_by_side(c))
            full = any(p[4] >= 14 and 28 <= p[5] <= 46 and p[8] >= 18 for p in c)   # drawn channel, partly seen
            if w < min_width and not full:
                thin.append(max(c, key=lambda p: p[4]))
                continue
            m = max(c, key=lambda p: p[4])
            bb = np.array([p[6] for p in c])
            box = (int(bb[:, 0].min()), int(bb[:, 1].min()), int(bb[:, 2].max()), int(bb[:, 3].max()))
            note = m[7].why + (f"; {len(c)} fingers" if len(c) > 1 else "")
            out.append((m[0], m[1], m[2], m[3], w, float(np.median([p[5] for p in c])), box, m[7].conf, note, [tuple(p[6]) for p in c] if len(c) > 1 else []))
    out.sort(key=lambda t: (t[6][1], t[6][0]))
    return [Transistor(i, *t[:7], Evidence("manual" if t[8].startswith("set by user") else "repair" if t[8].startswith("repair") else "rule" if t[8].startswith("rule") else "image", t[7], t[8]), t[9])
            for i, t in enumerate(out)], thin


def _rejoin(cross, uf, lab, gap=14):
    """A crossing cut in two by a speck is one place; contacts are judged on the whole of it.

    The speck may cut the strip on one side of the metal only. Returns (crossings, the pieces taken in).
    """
    groups = defaultdict(list)
    for s in cross:
        groups[s.metal, s.axis, int(lab[s.a]), int(lab[s.b])].append(s)
    find, out, inside = (lambda t: uf.find(("d", t))), [], []
    for v in groups.values():
        k = 0 if v[0].axis == 0 else 1
        v.sort(key=lambda s: s.box[k])
        kept = []
        for s in v:
            for q in reversed(kept):
                near = s.box[k] - q.box[k + 2] <= gap and abs(s.box[1 - k] - q.box[1 - k]) <= 8
                if near and (find(s.a) == find(q.a) or find(s.b) == find(q.b)):
                    b, c = q.box, s.box
                    if find(s.a) != find(q.a) or find(s.b) != find(q.b):
                        inside.append(replace(s))
                    q.box = (min(b[0], c[0]), min(b[1], c[1]), max(b[2], c[2]), max(b[3], c[3]))
                    q.conf = max(q.conf, s.conf)
                    if s.dark is not None:                   # the window may lie in one of the pieces only
                        q.dark = max(q.dark or 0.0, s.dark)
                    q.open_end = (q.open_end[0], s.open_end[1])
                    break
            else:
                kept.append(s)
        out += kept
    return out, inside


def _metal_len(metal, s):
    x, y = (s.box[0] + s.box[2]) // 2, (s.box[1] + s.box[3]) // 2
    return int((metal[s.box[1]:s.box[3], x] if s.axis == 0 else metal[y, s.box[0]:s.box[2]]).sum())


def gates_box(gates, *nodes):
    b = [g.box for g in gates if ("d", g.a) in nodes or ("d", g.b) in nodes or ("m", g.metal) in nodes]
    b = np.array(b) if b else np.zeros((1, 4), int)
    return (int(b[:, 0].min()), int(b[:, 1].min()), int(b[:, 2].max()), int(b[:, 3].max()))


def _apply_rules(uf, lab, gates, kept, todo, rails):
    """Contacts demanded by electrical rules, best rim score first. Returns them as links."""
    todo, out = list(todo), []
    has_metal_src = [q for q in kept if q.ev is not None]

    def sweep(rule, note, conf):
        nonlocal todo
        term = defaultdict(set)
        for i, g in enumerate(gates):
            term[uf.find(("d", g.a))].add(i)
            term[uf.find(("d", g.b))].add(i)
        rr = {uf.find(r) for r in rails}

        def allowed(s):
            a, b = uf.find(("m", s.metal)), uf.find(("d", s.a))
            if a in rr and b in rr:
                return a == b
            return not term.get(a, set()) & term.get(b, set())
        by = defaultdict(list)
        for s in todo:
            k = rule(s, term)
            if k is not None:
                by[k].append(s)
        done = set()
        for v in by.values():
            v = [s for s in v if allowed(s) and (s.bump >= BUMP_MAYBE or lab[s.a] == ND and len(v) == 1)]
            if not v:
                continue
            s = max(v, key=lambda s: s.bump)
            ev = Evidence("rule", conf / len(v) ** 0.5, f"{note}; {len(v)} candidate(s), rim {s.bump:.0f}")
            uf.union(("m", s.metal), ("d", s.a))
            out.append(Link(("m", s.metal), ("d", s.a), ev.conf, s, ev))
            done.add(id(s))
        todo = [s for s in todo if id(s) not in done]
        return len(done)

    for _ in range(3):
        src = has_metal_src + out
        has_metal = {uf.find(q.a) for q in src} | {uf.find(r) for r in rails}

        def dangling(s, term):
            r = uf.find(("d", s.a))
            return r if r not in has_metal and len(term.get(r, ())) == 1 else None
        n = sweep(dangling, "diffusion would otherwise dangle", 0.85)
        types = defaultdict(set)
        for q in has_metal_src + out:
            if q.a[0] == "m" and q.b[0] == "d":
                types[uf.find(q.a)].add(int(lab[q.b[1]]))
        rr = {uf.find(r) for r in rails}

        def complement(s, term):
            r, t = uf.find(("m", s.metal)), uf.find(("d", s.a))
            if r in rr or t in rr or t in has_metal:
                return None
            if len(term.get(t, ())) > 1 and s.bump < BUMP_MAYBE:     # a plain series node: nothing to see, nothing to add
                return None
            have = types.get(r, set())
            return r if have and int(lab[s.a]) not in have else None
        n += sweep(complement, "CMOS node lacks its complementary device", 0.7)
        if not n:
            break
    return out


def find_pads(metal, metal_lbl, balls=(), *, pad_px=200):
    """Metal shapes that hold a bond pad: a ball sits on them, or they are solid over ``pad_px``."""
    out = {}
    for x, y, _ in balls:
        out.setdefault(int(metal_lbl[y, x]), (int(x), int(y)))
    small = cv2.resize(metal, None, fx=1 / 8, fy=1 / 8, interpolation=cv2.INTER_AREA)
    solid = cv2.distanceTransform(np.pad(small, 1), cv2.DIST_L2, 3)[1:-1, 1:-1]
    for y, x in zip(*np.nonzero(solid >= pad_px / 16)):
        x, y = min(int(x) * 8 + 4, metal.shape[1] - 1), min(int(y) * 8 + 4, metal.shape[0] - 1)
        out.setdefault(int(metal_lbl[y, x]), (x, y))
    out.pop(0, None)
    return out


def _pad_rails(uf, lab, gates, pads, rails, *, least=8, ratio=3.0):
    """Supply lines told by what they feed: a pad wired to the sources of one device type only.

    An output pad meets many fingers too, but of one or two transistors; so only devices with
    different gate nets count. This is an inference, not seen in the image.
    """
    vdd, gnd = (uf.find(r) for r in rails)
    fed = defaultdict(lambda: ({PD: set(), ND: set()}))
    for g in gates:
        a, b, m = uf.find(("d", g.a)), uf.find(("d", g.b)), uf.find(("m", g.metal))
        if a != b:
            fed[a][int(lab[g.a])].add(m)
            fed[b][int(lab[g.a])].add(m)
    out = []
    for m, xy in pads.items():
        r = uf.find(("m", m))
        if r in (vdd, gnd) or r not in fed:
            continue
        p, n = len(fed[r][PD]), len(fed[r][ND])
        if max(p, n) < least or max(p, n) < ratio * min(p, n):
            continue
        rail, name = (rails[0], "power") if p > n else (rails[1], "ground")
        ev = Evidence("inferred", round(0.9 * max(p, n) / (p + n), 2), f"pad feeds PMOS on {p} gate nets and NMOS on {n}: {name} line")
        uf.union(rail, ("m", m))
        vdd, gnd = (uf.find(q) for q in rails)
        out.append(Link(rail, ("m", m), ev.conf, xy, ev))
    return out


def _learned(s):
    """Confidence in a contact for which the model of rims.py speaks; where dark lines at both ends of the strip say the same, at least 0.6."""
    return float(np.clip(0.6 + 0.25 * s.rim, 0.6 if s.lined else 0.3, 0.85))


def _lone_bars(kept, gates, lab, uf, stats, rails):
    """Bars of metal that lead nowhere and tie their strip to the body: found once the nets are settled, joined in ``uf``.

    Metal that meets the diffusion of one kind only, works no gate and goes to no other metal carries no signal. Its use is to
    short a source to the body beside or below it: in the solved UM66T all 363 such bars are on a supply. In a stack of
    transistors the strip between two gates may bear one too (the NOR gates of the CD4035A), so the circuit has to agree: the
    transistor's other end is an output which its partner of the other type, on the same gate wire, pulls to the other supply.
    A strip whose transistor has the supply at its other end already, or whose gates share one output, is the middle of a stack.
    """
    metal, kinds, at = defaultdict(set), defaultdict(set), {}
    for q in kept:
        for k in (q.a, q.b):
            if k[0] == "m":
                metal[uf.find(k)].add(k[1])
            elif k[0] == "d":
                kinds[uf.find(k)].add(int(lab[k[1]]))
    out, open_ = [], {n: next(iter(on)) for n, on in metal.items() if len(on) == 1 and len(kinds[n] & {PD, ND}) == 1}
    works = {uf.find(("m", g.metal)) for g in gates}
    while True:
        power, ground = (uf.find(r) for r in rails)
        ends, pulls = defaultdict(list), set()
        for g in gates:
            w, a, b, p = uf.find(("m", g.metal)), uf.find(("d", g.a)), uf.find(("d", g.b)), int(lab[g.a]) == PD
            if a != b:
                ends[a].append((w, b))
                ends[b].append((w, a))
                pulls |= {(w, o, p) for r, o in ((a, b), (b, a)) if r == (power if p else ground)}
        new = []
        for n, m in open_.items():
            p, on = PD in kinds[n], ends[n]
            rail = power if p else ground
            if n in (power, ground) or n in works or not any((w, o, not p) in pulls for w, o in on):
                continue
            if any(o == rail for _, o in on) or any(w != v and (w, o, not p) in pulls for w, _ in on for v, o in on):
                continue
            new.append((n, m, p))
        if not new:
            return out
        for n, m, p in new:
            ev = Evidence("inferred", 0.8, f"a bar that leads nowhere, on a source by its partner: tied to the body, {'power' if p else 'ground'}")
            x, y, w, h = (int(v) for v in stats[m, :4])
            out.append(Link(rails[0] if p else rails[1], ("m", m), ev.conf, (x + w // 2, y + h // 2), ev))
            uf.union(out[-1].a, out[-1].b)
            del open_[n]


def _feeders(links, gates, lab, uf, rails, known, *, least=6, ratio=3, work=3, wires=5, most=6, pairs=3):
    """Metal that is a supply line by what it feeds through its own contacts: sources of one device type only, on many gate wires.

    Nothing but a supply does that, and a supply is hardly a gate itself: it feeds ``work`` times as many devices as it controls.
    The connections to other metal play no part, so a wrong one cannot change the name; it is the wrong one that is cut
    afterwards, where the line meets the other supply. For that every device counts as a finding of its own, one link each, but
    not more than ``most`` on one gate wire: a data line may feed a row of switches that one clock line works.

    The other supply is then known by its partner: in CMOS a gate wire works a device to power and one to ground, so metal that
    feeds devices of the other type on ``pairs`` or more gate wires of a line found first is the opposite supply.
    """
    strips, own = UnionFind(), Counter(g.metal for g in gates)
    strips.p = dict(uf.p)
    for q in links:
        if q.a[0] == q.b[0] == "d":
            strips.union(q.a, q.b)
    fed = defaultdict(lambda: {PD: [], ND: []})
    for g in gates:
        a, b = strips.find(("d", g.a)), strips.find(("d", g.b))
        if a != b:
            fed[a][int(lab[g.a])].append(g.metal)
            fed[b][int(lab[g.a])].append(g.metal)
    to, at = defaultdict(set), {}
    for q in links:
        if q.a[0] == "m" and q.b[0] == "d" and q.a not in known:
            to[q.a].add(strips.find(q.b))
            at.setdefault(q.a, q.site)
    feeds = {m: {k: Counter(g for t in ends if t in fed for g in fed[t][k] if g != m[1]) for k in (PD, ND)} for m, ends in to.items()}
    out, found = [], {}

    def tell(m, rail, why, times):
        ev = Evidence("inferred", 0.95, why)
        found[m] = rail
        return [Link(rail, m, ev.conf, at[m], ev) for _ in range(times)]
    while True:                                              # a line found makes others plain: what a supply works as a gate says nothing
        idle, before = {q[1] for q in (*found, *known)}, len(found)
        left = {m: {k: Counter({g: c for g, c in v[k].items() if g not in idle}) for k in (PD, ND)} for m, v in feeds.items() if m not in found}
        for m, v in left.items():
            p, n = (sum(min(q, most) for q in v[k].values()) for k in (PD, ND))
            if max(p, n) < max(least, ratio * min(p, n)) or len(v[PD if p > n else ND]) < wires or v[PD].total() + v[ND].total() < work * own[m[1]]:
                continue
            out += tell(m, rails[0] if p > n else rails[1], f"its own contacts feed {v[PD].total()} PMOS on {len(v[PD])} gate wires and {v[ND].total()} NMOS on "
                                                            f"{len(v[ND])}: {'power' if p > n else 'ground'} line", max(p, n) - min(p, n))
        first = dict(found)                                  # partners of partners would be guesses upon guesses
        for m, v in left.items():
            for rail, mine, other in ((rails[0], PD, ND), (rails[1], ND, PD)):
                shared = {g for q, r in first.items() if r != rail for g in feeds[q][other]} & set(v[mine])
                if m not in found and len(shared) >= pairs and 2 * len(v[mine]) > 3 * len(v[other]):
                    out += tell(m, rail, f"on {len(shared)} gate wires it feeds the {'PMOS' if mine == PD else 'NMOS'} beside devices that a known "
                                         f"supply feeds: the {'power' if rail == rails[0] else 'ground'} line", len(shared))
        if len(found) == before:
            return out


def _no_strips(links, uf, one, other, *, least=3):
    """{index of a link: why it is dropped}: contacts on areas that no strip can be, for they touch both supplies and more wires.

    ``one``: metal known as a supply by other means, ``other``: metal that seems to be the opposite one. Next to the pads lie wells with transistors of their
    own; where such a well is read as one large strip, all its wires would be joined. Which of its contacts are real is then
    not known, so none counts. With only two wires on it, it may be a strip with one false contact: that is for the cut to decide."""
    strips = UnionFind()
    strips.p = dict(uf.p)
    for q in links:
        if q.a[0] == q.b[0] == "d":
            strips.union(q.a, q.b)
    on = defaultdict(list)
    for i, q in enumerate(links):
        if q.a[0] == "m" and q.b[0] == "d":
            on[strips.find(q.b)].append(i)
    out = {}
    for at in on.values():
        wires = {links[i].a for i in at}
        if len(wires) >= least and wires & one and wires & other:
            out.update({i: f"power and ground, for this area touches both and {len(wires) - 2} more wires: a well read as a strip" for i in at})
    return out


def _works_for(uf, gates, rails, supplies, *, least=4):
    """[((wire, supply), why)]: wires in the net of a supply though they work ``least`` transistors or more: a wire of gates is no supply.

    A single gate tied to a supply is common, for an input that is not used or a load that always conducts; a whole row is not.
    ``supplies``: metal known as a supply, which may cross strips where it looks like a gate."""
    n = Counter(g.metal for g in gates)
    return [((("m", m), r), f"a wire that works {k} transistors to a supply") for m, k in sorted(n.items()) for r in rails
            if k >= least and ("m", m) not in supplies and uf.find(("m", m)) == uf.find(r)]


def _together(found, rails):
    """[(supply, pairs)] of the wires that must be apart from the same supply, for supplies with several of them, those that work most first."""
    out = [(r, [q for q in found if q[0][1] == r and q[1].startswith("a wire that works")]) for r in rails]
    return [(r, sorted(g, key=lambda q: -int(q[1].split()[4]))) for r, g in out if len(g) > 1]


def _own_gates(uf, gates, rails, skip):
    """[((region, wire), why)]: transistors with one side joined to their own gate. Logic has no use for one: 3 of 1701 on the solved UM66T."""
    ends = [uf.find(r) for r in rails]
    out = {}
    for g in gates:
        a, b, m = uf.find(("d", g.a)), uf.find(("d", g.b)), uf.find(("m", g.metal))
        if m not in ends and a != b and m in (a, b):
            out[("d", g.a if m == a else g.b), ("m", g.metal)] = "one side of a transistor to its own gate"
    return [q for q in out.items() if q[0] not in skip]


def _own_loops(uf, lab, gates, rails, skip):
    """[((region, wire), why)]: a p and an n transistor on one gate wire that both have a side on that wire's own net.

    That is an inverter whose output is its input, whether or not its supplies are known yet (``_contradictions`` asks for them)."""
    ends, on = [uf.find(r) for r in rails], defaultdict(dict)
    for g in gates:
        a, b, m = uf.find(("d", g.a)), uf.find(("d", g.b)), uf.find(("m", g.metal))
        if m not in ends and a != b and m in (a, b):
            on[g.metal].setdefault(int(lab[g.a]), ("d", g.a if m == a else g.b))
    out = [((v[PD], ("m", k)), "an inverter's output to its own input") for k, v in on.items() if PD in v and ND in v]
    return [q for q in out if q[0] not in skip]


def _contradictions(uf, lab, gates, rails, skip):
    """Pairs of conductors that cannot be one net, judged by the inverters around them."""
    vdd, gnd = (uf.find(r) for r in rails)
    up, dn = defaultdict(list), defaultdict(list)            # (gate net, output net) -> output nodes
    for g in gates:
        a, b, m = uf.find(("d", g.a)), uf.find(("d", g.b)), uf.find(("m", g.metal))
        if a == b or m in (vdd, gnd):
            continue
        rail, side = (vdd, up) if lab[g.a] == PD else (gnd, dn)
        if a == rail and b not in (vdd, gnd):
            side[m, b].append((("d", g.b), ("m", g.metal)))
        elif b == rail and a not in (vdd, gnd):
            side[m, a].append((("d", g.a), ("m", g.metal)))
    out, inv = [], defaultdict(list)
    for (m, o), p in up.items():
        n = dn.get((m, o))
        if not n:
            continue
        if m == o:
            out.append(((p[0][0], p[0][1]), "an inverter's output to its own input"))
        else:
            inv[o].append((m, p[0][0], n[0][0]))
    for o, v in inv.items():
        for (m1, p1, n1), (m2, p2, n2) in zip(v[:-1], v[1:]):
            out.append(((p1, p2), "the outputs of two inverters"))
    return [q for q in out if q[0] not in skip]


def edge_links(seg, ml, *, share=0.7, least=12):
    """(metal, region, place, confidence) for contact windows at the edge of a line and the diffusion they open to.

    A window with field beside it is a tap of the body, or the region is misread: no link either way.
    """
    if seg.edges is None:
        return []
    lab, out = seg.label, []
    for (x0, y0, x1, y1, _), t in zip(seg.edges.tolist(), past_edge(seg.edges, seg.tiles)):
        at = ((x0 + x1) // 2, (y0 + y1) // 2)
        for k in (PD, ND):
            if len(t) and (lab[t] == k).mean() >= share:
                q, n = np.unique(t[lab[t] == k], return_counts=True)
                out += [(int(ml[at[1], at[0]]), int(i), at, 0.95) for i in q[n >= least]]
    return out


def build(f: Features, seg: Segmentation, raw: Raw, name="chip", *, repairs=(), overrides=None,
          min_width=24, finger_px=160, max_rounds=8, max_cut=700, repeats=True) -> Design:
    lab, uf = seg.label, UnionFind()
    ov = overrides or {}
    L = f.lab[..., 0]
    VDD, GND = ("s", 1), ("s", 0)
    d = Design(name)
    links = []
    for m, t, c in raw.ties:
        rail = VDD if lab[t] == PD else GND
        x, y, w, h = raw.metal_stats[m, :4]
        ev = Evidence("rule", c, "isolated bar straps source to body")
        links.append(Link(rail, ("m", m), 0.6 + 0.35 * c, (int(x + w // 2), int(y + h // 2)), ev))
        links.append(Link(("m", m), ("d", t), 0.6 + 0.35 * c, (int(x + w // 2), int(y + h // 2)), ev))
    for m, q in raw.supplies.items():
        links.append(Link(GND if q.ground else VDD, ("m", m), q.conf, q.at, Evidence("manual" if q.given else "image", q.conf, q.note)))
    for m, ground, at, text in raw.tied:
        links.append(Link(GND if ground else VDD, ("m", m), 0.7, at, Evidence("inferred", 0.7, text)))
    for m, t, ground, at, text in raw.hooks:
        links.append(Link(GND if ground else VDD, ("m", m), 0.75, at, Evidence("inferred", 0.75, text)))
        links.append(Link(("m", m), ("d", t), 0.75, at, Evidence("inferred", 0.75, text)))
    for m, t, at, text in raw.paired:
        links.append(Link(("m", m), ("d", t), 0.75, at, Evidence("inferred", 0.75, text)))
    for q in raw.below:
        links.append(Link(("m", q.metal), q.other, q.conf, q.at, Evidence("inferred", q.conf, q.text)))
    for m, t, w in raw.fed:
        links.append(Link(("m", m), ("d", t), 0.95, (int(w[0] + w[2]) // 2, int(w[1] + w[3]) // 2), Evidence("image", 0.95, "long contact window inside diffusion")))
    for m, t, at, conf in edge_links(seg, raw.metal_lbl):
        links.append(Link(("m", m), ("d", t), conf, at, Evidence("image", conf, "contact window open to the edge of the metal, diffusion right beside it")))
    tie_metal = {m for m, _, _ in raw.ties}
    plain_to_see, seen_at, within, channels, to_body = seg.contacts, defaultdict(list), defaultdict(list), defaultdict(list), []
    for s in raw.sites:
        if s.kind == "gate" and s.conf > 0.9:
            channels[s.metal].append(s.box)
    if plain_to_see is not None:
        bare = bare_round(plain_to_see.marks, f.metal)
        flush = np.array(flush_ends(f.metal, seg.tiles, plain_to_see.marks)).reshape(-1, 2)

        def tip(x, y, conf, text):
            """Evidence of a wire's end. Where it is flush with the strip and no rim shows, the rest of the circuit decides."""
            if len(flush) and np.abs(flush - (x, y)).max(1).min() <= 16:
                return Evidence("image", 0.7, f"{text}; but it ends flush with the strip, and no rim shows")
            return Evidence("image", conf, text)
        rows = plain_to_see.rows if plain_to_see.both is None else np.vstack([plain_to_see.rows, plain_to_see.both])
        for (x, y, r, z), near in zip(rows, beside(rows, f.metal, seg.tiles)):
            m = int(raw.metal_lbl[y, x])
            on = [t for t in near if lab[t] in (PD, ND)]
            if any(b[0] + 3 <= x < b[2] - 3 and b[1] + 3 <= y < b[3] - 3 for b in channels[m]):
                continue                                     # metal above a channel has thin oxide below, no window
            kinds = {int(lab[t]) for t in near}
            if m not in tie_metal and kinds in ({ND, PF}, {PD, NF}, {NF}, {PF}):
                to_body.append((m, (int(x), int(y)), on, PF in kinds, not on and bare(int(x), int(y))))
            if m in tie_metal or 2 * len(on) <= len(near) or len({int(lab[t]) for t in on}) > 1:
                continue                                     # mostly field beside it: no contact, or a region misread
            near, ev = on, tip(x, y, 0.95, "contact seen in the metal photo")
            if ev.conf > 0.9:
                seen_at[m].append((int(x), int(y)))
            for t in near:
                links.append(Link(("m", m), ("d", t), ev.conf, (int(x), int(y)), ev))
        for x, y, *sides in enclosed_tips(f.metal, seg.tiles):
            m, (a, b, c) = int(raw.metal_lbl[y, x]), (int(lab[t]) if t else NF for t in sides)
            if m in tie_metal or a != b or a not in (PD, ND):
                continue
            within[m].append(set(sides[:2 + (c == a)]))
            for t in sides[:2 + (c == a)]:
                ev = tip(x, y, 0.93, "thin wire ends within one diffusion")
                links.append(Link(("m", m), ("d", t), ev.conf, (int(x), int(y)), ev))
        for v, (x0, y0, x1, y1), t in rims_at_edges(plain_to_see.marks, f.metal, seg.runs, seg.stats, (lab == PD) | (lab == ND)):
            n = np.bincount(raw.metal_lbl[y0:y1, x0:x1].ravel())
            n[0] = 0
            m = int(n.argmax())
            if v >= RIM_SEEN and n[m] and m not in tie_metal:
                links.append(Link(("m", m), ("d", t), 0.95, ((x0 + x1) // 2, (y0 + y1) // 2), Evidence("image", 0.95, "contact rim seen in the metal photo")))
    live = [s for s in raw.sites if s.metal not in tie_metal
            and not (s.kind in ("end", "cover") and s.dark is not None and s.dark < DARK_END)]     # plain metal in sight: no contact
    gates = [s for s in live if s.kind == "gate"]
    cross = [s for s in live if s.kind == "cross"]
    if plain_to_see is not None:
        for s, none in zip(cross, ends_at_wire(cross, seg.stats, f.metal, plain_to_see.marks)):
            if none:
                s.kind, s.why = "apart", "two strips end on both sides of this wire: no edge of a strip shows on the metal, but a line across"
        cross = [s for s in cross if s.kind == "cross"]
        for s, seen in zip(cross, ends_before_wire(cross, seg.stats, f.metal, f.ridge)):
            if seen and not any({s.a, s.b} <= t for t in within[s.metal]):
                s.kind, s.why = "apart", f"a strip ends before this wire: its own edge lies in plain sight between them, strength {seen:.0f}"
        cross = [s for s in cross if s.kind == "cross"]
    # One strip cut in two by dirt or at a neck: same class, and the gap is thinner than an outline.
    # A wider gap counts too if two photos show no line in it.
    r = seg.runs
    thin = (r.metal <= 1) & (r.e - r.s <= SPLIT_PX) & (r.length >= 6)
    if plain_to_see is not None:
        thin &= ~outlined(r, thin & (r.a != r.b) & (lab[r.a] == lab[r.b]), f.metal, f.ridge, plain_to_see.marks)
        thin |= no_line(r, seg.stats, f.metal, f.ridge, plain_to_see.marks)
        thin |= channel_line(r, f.metal, plain_to_see.marks) < NO_LINE           # two outlines would have to be missing
        thin |= open_way(r, askable(r) & ~thin & (lab[r.a] == lab[r.b]) & (lab[r.a] >= PD), seg.tiles, f.metal, f.ridge, plain_to_see.marks)
    for i in np.flatnonzero((r.a != r.b) & thin
                            & (lab[r.a] == lab[r.b]) & ((lab[r.a] == ND) | (lab[r.a] == PD))):
        uf.union(("d", int(r.a[i])), ("d", int(r.b[i])))
    for a, b in raw.same:                                   # pieces of one strip on the same side of one gate
        uf.union(("d", a), ("d", b))
    cross, inside = _rejoin(cross, uf, lab)
    if plain_to_see is not None:
        links += _bridge(seg, f, uf, cross + inside, gates)
        for a, b, at, seen in below_supply(seg.tiles, lab, seg.stats, f.metal, raw.metal_lbl, plain_to_see.marks, set(raw.supplies)):
            links.append(Link(("d", a), ("d", b), 0.9, at, Evidence("rule", 0.9, "the strip goes on below a supply line: both its edges show on the "
                              f"metal, strength {seen:.0f}, and it is in line on the far side; dirt hides the slit between")))
    for s in live:
        if s.kind == "lost":
            d.issues.append(Issue("half_device", s.why, s.box))

    def contact(s, ev):
        links.append(Link(("m", s.metal), ("d", s.a), ev.conf, s, ev))

    # 1. contacts proven by the image
    grid = defaultdict(list)
    for x, y, q, ax in seg.rings:
        grid[x // 64, y // 64].append((x, y, q))
    todo = []
    # A diffusion node normally meets one metal net. The strongest rim on a node decides what
    # a contact looks like there; clearly weaker ones beside it stay undecided.
    part, top = UnionFind(), defaultdict(float)
    for s in cross:
        s.bump = rim_bump(L, f.metal, s.box, s.axis) if lab[s.a] == PD and s.dark is None else 0.0
        s.copies = 1
        if s.conf > 0.85:
            part.union(uf.find(("d", s.a)), uf.find(("d", s.b)))
    if repeats:                                             # copies of one cell vote together
        if _vote_kind(gates + cross, copies(gates + cross, lab, any_kind=True)):
            gates, cross = ([s for s in gates + cross if s.kind == k] for k in ("gate", "cross"))
        around = gates + cross
        same = copies(around, lab)
        pooled, n = pool_median([getattr(s, "bump", 0.0) for s in around], same)
        for s, v, k in zip(around, pooled, n):
            if s.kind == "cross":
                s.bump, s.copies = float(v), int(k)
    for s in cross:
        k = part.find(uf.find(("d", s.a)))
        top[k] = max(top[k], s.bump, 130.0 if s.tip else 0.0)
    # Metal ends in contacts. If the photo shows rings there, a place without one has no contact.
    shown = {c for c in (PD, ND) if plain_to_see is not None
             and plain_to_see.shows([s.box for s in live if s.kind == "end" and int(lab[s.a]) == c])}
    unseen = [s for s in live if s.kind == "cover" and int(lab[s.a]) in shown and plain_to_see.nothing(s.box, s.axis)]
    live = [s for s in live if not any(s is q for q in unseen)]
    for s in live:                                          # wire ends are contacts beyond doubt
        if s.kind in ("end", "cover") and not s.learned:
            top[part.find(uf.find(("d", s.a)))] = 130.0
    for s in live:
        if s.kind == "cover" and s.learned:
            contact(s, Evidence("inferred", _learned(s), s.why))
        elif s.kind in ("end", "cover"):
            contact(s, Evidence("image", 0.95 if s.kind == "end" and s.contact else s.conf, s.why))
    # A strip that reaches only just past a wire was drawn that long to enclose a contact.
    st, uses = seg.stats, defaultdict(int)
    for s in raw.sites:
        if s.metal not in tie_metal or s.kind != "cross":
            for t in {uf.find(("d", s.a)), uf.find(("d", s.b))}:
                uses[t] += 1
    for _, t, _ in raw.ties:
        uses[uf.find(("d", t))] += 1

    is_field = (lab != ND) & (lab != PD)
    is_field[0] = False

    def closed(t, axis, side):
        """Does field follow behind the tile's far end, and not just another wire?"""
        x, y, w, h = (int(v) for v in st[t, :4])
        T, M = (seg.tiles, f.metal) if axis == 0 else (seg.tiles.T, f.metal.T)
        lo, n, c0, c1 = (y, h, x, x + w) if axis == 0 else (x, w, y, y + h)
        a, b = (max(lo - 14, 0), lo) if side < 0 else (lo + n, lo + n + 14)
        q, m = T[a:b, c0 + 3:c1 - 3], M[a:b, c0 + 3:c1 - 3]
        return bool(q.size) and m.mean() < 0.05 and is_field[q].mean() > 0.3

    def stub(s):
        return any(st[t, 3 if s.axis == 0 else 2] <= STUB_PX and st[t, 2 if s.axis == 0 else 3] >= 12
                   and uses[uf.find(("d", t))] == 1 and closed(t, s.axis, sg) for t, sg in ((s.a, -1), (s.b, 1)))
    for s in raw.sites:                                     # a strap is no gate: the diffusion goes on below it
        if s.kind == "cross" and s.metal in tie_metal and s.conf > 0.8:
            links.append(Link(("d", s.a), ("d", s.b), s.conf, s))
    links += [Link(("d", s.a), ("d", s.b), s.conf, s) for s in inside]
    filled = {}
    if plain_to_see is not None:                            # contacts whose rim lies on the outline of the strip
        strip = UnionFind()
        for s in cross + inside:
            if s.conf > 0.6:
                strip.union(uf.find(("d", s.a)), uf.find(("d", s.b)))
        filled = {id(cross[i]): v for i, v in filled_crossings(
            plain_to_see.marks, f.metal, [(s.box, s.axis, strip.find(uf.find(("d", s.a)))) for s in cross]).items()}
    if plain_to_see is not None:                            # a clean photo shows whether a wire really ends
        for s in cross:
            s.tip = s.tip and not runs_on(f.metal, s.box, s.axis)
    for s in cross:
        links.append(Link(("d", s.a), ("d", s.b), s.conf, s))
        x0, y0, x1, y1 = s.box
        near = _rings_on(s, grid, raw.metal_lbl)
        man = next((v for (mx, my), v in ov.get("contacts", {}).items() if x0 - 4 <= mx <= x1 + 4 and y0 - 4 <= my <= y1 + 4), None)
        if man is not None:
            if man:
                contact(s, Evidence("manual", 1.0, "confirmed by user"))
        elif any(x0 - 6 <= x <= x1 + 6 and y0 - 6 <= y <= y1 + 6 for x, y in seen_at.get(s.metal, ())):
            contact(s, Evidence("image", 0.95, "contact seen in the metal photo"))
            s.wrapped = True
        elif plain_to_see is not None and ring_on_wire(plain_to_see.marks, f.metal, s.box, s.axis) >= RIM_SEEN:
            contact(s, Evidence("image", 0.95, "contact rim seen in the metal photo"))
            s.wrapped = True
        elif plain_to_see is not None and near and (arcs_at(plain_to_see.marks, f.metal, s.box, s.axis) or 0.0) >= ARCS_SEEN:
            contact(s, Evidence("image", 0.95, "both sides of a rim in the metal photo, and a ring in the other one"))
            s.wrapped = True
        elif plain_to_see is not None and (arcs_at(plain_to_see.marks, f.metal, s.box, s.axis) or 0.0) >= ARCS_ALONE:
            contact(s, Evidence("image", 0.95, "both sides of a rim in the metal photo"))
            s.wrapped = True
        elif id(s) in filled:
            contact(s, Evidence("image", 0.9, f"rim along the edges of the strip, {filled[id(s)]:.1f} times as strong as below the other wires across it") if filled[id(s)]
                    else Evidence("image", 0.97, "rim along the edges of the strip, darker than below any wire without a contact"))
            s.wrapped = True
        elif int(lab[s.a]) in shown and not s.tip and plain_to_see.nothing(s.box, s.axis):
            s.bump = 0.0
            continue                                         # the photo shows plain metal here
        elif s.plain:
            continue
        elif s.tip:
            contact(s, Evidence("image", 0.9, "metal ends over diffusion"))
        elif stub(s) and s.conf > 0.8:
            m = ends_inside(raw.metal_lbl, s)
            links.append(Link(("m", m or s.metal), ("d", s.a), 0.88, s, Evidence("image", 0.88, "strip and wire end at each other" if m else
                              ENDS_THERE)))
            s.wrapped = True
        elif s.learned:
            contact(s, Evidence("inferred", _learned(s), "to the model trained on this photograph the oxide is opened around the wire here"))
        elif s.dark is not None:                             # the metal itself shows its contact windows
            if s.dark >= DARK_CONTACT:
                contact(s, Evidence("image", min(0.95, 0.5 + s.dark / 70), f"the metal is {s.dark:.0f} levels darker here, as over a contact window"))
            elif s.dark >= DARK_MAYBE:
                s.bump = BUMP_MAYBE + s.dark
                todo.append(s)
        elif near and lab[s.a] == ND:
            contact(s, Evidence("image", min(0.99, 0.6 + max(q[2] for q in near) / 100), "contact ring"))
        elif s.bump > BUMP_YES and plain_to_see is not None and plain_to_see.no_rim(s.box, s.axis):
            d.issues.append(Issue("doubtful_contact", "only one of the two photos shows a rim here, the other plain metal: dirt; not used", s.box))
            s.bump = 0.0
        elif s.bump > BUMP_YES and s.bump > 0.6 * min(top[part.find(uf.find(("d", s.a)))], 130.0):
            contact(s, Evidence("image", min(0.9, 0.55 + s.bump / 300), f"contact rim {s.bump:.0f}" + (f", median of {s.copies} equal places" if s.copies > 1 else "")))
        else:
            todo.append(s)

    if repeats:                                             # what do the other copies of the cell say?
        cs = [q for q in links if q.ev is not None and q.ev.source == "image" and hasattr(q.site, "box")]
        pts = [((q.site.box[0] + q.site.box[2]) / 2, (q.site.box[1] + q.site.box[3]) / 2, int(lab[q.b[1]])) for q in cs]
        doubt = set()
        place = {id(s): i for i, s in enumerate(around)}
        has = {place[id(q.site)] for q in cs if id(q.site) in place}
        for q, share, k in zip(cs, *support(pts, around, same)):
            i = place.get(id(q.site))
            if i is not None and len(same[i]) > 4:           # copies of this very place say more than those of a gate nearby
                other = same[i][same[i] != i]
                share, k = float(np.mean([int(j) in has for j in other])), len(other)
            if getattr(q.site, "wrapped", False):            # seen directly: not up for a vote
                continue
            if k >= 4 and share < 0.35 and q.site.kind == "cross" or k >= MANY and share <= ODD_ONE:
                doubt.add(id(q))                             # the copies show a plain crossing here, or nothing at all
                q.site.bump = 0.0
                d.issues.append(Issue("doubtful_contact", f"{q.ev.note}, but {1 - share:.0%} of {k} equal cells have none here; "
                                      "not used", q.site.box))
            elif k >= 4 and share < 0.35:
                q.conf = min(q.conf, 0.55)
                q.ev = Evidence("image", q.conf, f"{q.ev.note}; only {share:.0%} of {k} equal cells agree")
            elif k >= 4 and share > 0.7:
                q.conf = max(q.conf, 0.97)
                q.ev = Evidence("image", q.conf, f"{q.ev.note}; confirmed by {share:.0%} of {k} equal cells")

        links = [q for q in links if id(q) not in doubt]
        mid = lambda s: ((s.box[0] + s.box[2]) / 2, (s.box[1] + s.box[3]) / 2, int(lab[s.a]))    # noqa: E731
        good = [p for p, q in zip(pts, cs) if id(q) not in doubt]
        rest, todo = todo, []
        for s, share, k in zip(rest, *support([mid(s) for s in rest], around, same, among=good)):
            if k >= 4 and share >= 0.6:
                contact(s, Evidence("rule", 0.5 + 0.45 * share, f"not visible here, but {share:.0%} of {k} equal cells have this contact"))
            else:
                todo.append(s)
        if plain_to_see is not None:
            todo = _ask_equals(f.metal, links, cross, todo, lab, contact, d.issues)
        if plain_to_see is None:                             # a clean photo of the metal shows where there is none
            ng = len(gates)
            joins, missing = heal(gates, [g[g < ng] for g in same[:ng]], lab, seg.tiles, f.metal, raw.metal_lbl,
                                  {q.a[1] for q in links if q.ev is not None and q.a[0] == "m"}, f.ridge)
            for a, b, share, k, box in joins:
                if a in tie_metal or b in tie_metal:
                    continue
                ev = Evidence("repair", min(0.6 + 0.04 * k, 0.9) * share, f"broken here, one piece of metal in {k} equal cells")
                links.append(Link(("m", a), ("m", b), ev.conf, replace(gates[0], box=box), ev))
                d.issues.append(Issue("healed_wire", ev.note, box))
            lost = heal_contacts([(q.a[1], q.b[1], *mid(q.site)[:2]) for q in links if q.ev and q.ev.source == "image" and q.a[0] == "m"
                                  and hasattr(q.site, "box")], gates, [g[g < ng] for g in same[:ng]], lab, seg.tiles, f.metal, raw.metal_lbl, f.ridge)
            for q in lost:
                if q["metal"] in tie_metal:
                    continue
                ev = Evidence("repair", 0.8 * q["share"], f"wire is gone here; contact present in {q['copies']} equal cells")
                links.append(Link(("m", q["metal"]), ("d", q["tile"]), ev.conf, replace(gates[0], box=q["box"], kind="end"), ev))
                d.issues.append(Issue("healed_contact", ev.note, q["box"]))
            for q in missing:
                note = f"metal is gone here; gate present in {q['copies']} equal cells"
                gates.append(replace(gates[0], kind="gate", metal=q["metal"], a=q["a"], b=q["b"], box=q["box"], axis=q["axis"],
                                     conf=0.6, contact=0.0, why="repair: " + note))
                d.issues.append(Issue("healed_transistor", note, q["box"]))

    links += _starved([s for s in unseen if s.tip], links, gates, uf)
    links += _taps(to_body, links, gates, uf, (VDD, GND))
    if plain_to_see is not None:
        links += _loose(plain_to_see.rim, f.metal, raw, seg, gates, links, uf, tie_metal, cross, plain_to_see.marks)
        for s in with_own_contact(gates, links):
            s.kind, s.conf, s.why = "cross", 0.85, "the wire has its contact here, so the strip goes on below it; read as a gate at first"
            gates = [g for g in gates if g is not s]
            links.append(Link(("d", s.a), ("d", s.b), s.conf, s))

    lines, no_strips, sure = [], {}, {VDD: set(), GND: set()}
    if seg.opened is not None:                               # a chip read by its oxide; elsewhere contacts to the body name the supplies
        lines = _feeders(links, gates, lab, uf, (VDD, GND), {("m", m) for m in raw.supplies})
        links += lines
        weaker = _feeders(links, gates, lab, uf, (VDD, GND), set(), least=4, work=1, wires=3)
        sure, likely = ({rail: {("m", m) for m, q in raw.supplies.items() if q.ground == (rail is GND)} | {q.b for q in found if q.a == rail}
                         for rail in (VDD, GND)} for found in (lines, weaker))
        for one, other in ((VDD, GND), (GND, VDD)):
            no_strips |= _no_strips(links, uf, sure[one], likely[other])

    # Conductors already merged (split strips) act as one node.
    base = dict(uf.p)
    canon = lambda k: uf0.find(k) if k[0] != "s" else k      # noqa: E731
    uf0 = UnionFind()
    uf0.p = dict(base)
    where = lambda q: q.site.box if hasattr(q.site, "box") else (*q.site, *q.site)   # noqa: E731
    plain = [Link(canon(q.a), canon(q.b), q.conf, q.site, q.ev) for q in links]
    rest = [i for i in range(len(links)) if i not in no_strips]
    cut, _ = min_cut([plain[i] for i in rest], VDD, GND)
    reason = no_strips | {rest[i]: "power and ground" for i in cut}
    fixed_gates, stuck, left_alone, own, below = gates, set(), set(), [], {q.text for q in raw.below}
    pads = find_pads(f.metal, raw.metal_lbl, f.balls)
    for left in reversed(range(max_rounds)):
        uf = UnionFind()
        uf.p = dict(base)
        idx = [i for i in range(len(links)) if i not in reason]
        gates, kept, refused = merge_links(uf, [links[i] for i in idx], fixed_gates)
        better = _outvoted(refused, kept, gates, uf, base, where) if left else []
        if better:
            for c, why in better:
                c = {id(q) for q in c}
                reason.update({i: why for i in idx if id(links[i]) in c})
            continue
        supply = _pad_rails(uf, lab, gates, pads, (VDD, GND))
        ruled = _apply_rules(uf, lab, gates, kept, todo, (VDD, GND))
        found = _contradictions(uf, lab, gates, (VDD, GND), stuck)
        if seg.opened is not None:
            found += [q for q in _works_for(uf, gates, (VDD, GND), sure[VDD] | sure[GND]) if q[0] not in stuck]
            found += [q for q in _own_loops(uf, lab, gates, (VDD, GND), stuck) if q not in found]
            own = _own_gates(uf, gates, (VDD, GND), stuck | left_alone) if raw.below else []
        if not found and not own:
            break
        ok = {id(q) for q in kept}
        idx = [i for i in idx if id(links[i]) in ok]
        for rail, group in _together(found, (VDD, GND)):     # often one place joins several wires to a supply
            pool = [i for i in idx if i not in reason]
            extra = [Link(canon(q.a), canon(q.b), q.conf, q.site, q.ev) for q in ruled]
            whole = [Link(canon(group[0][0][0]), canon(u), 1.0, None, Evidence("manual", 1.0, "")) for (u, _), _ in group[1:]]
            c, cap = min_cut([plain[i] for i in pool] + extra + whole, canon(group[0][0][0]), canon(rail))
            if c and max(c) < len(pool) and cap <= max_cut:
                reason.update({pool[i]: group[0][1] for i in c})
                found = [q for q in found if q not in group]
        for (u, v), why in found:
            pool = [i for i in idx if i not in reason]
            extra = [Link(canon(q.a), canon(q.b), q.conf, q.site, q.ev) for q in ruled]
            c, cap = min_cut([plain[i] for i in pool] + extra, canon(u), canon(v))
            if not c or cap > max_cut:
                stuck.add((u, v))
                continue
            for i in c:
                if i < len(pool):
                    reason[pool[i]] = why
                else:
                    todo = [s for s in todo if s is not ruled[i - len(pool)].site]
        if own:                                              # only what was concluded gives way, not what was seen
            pool = [i for i in idx if i not in reason]
            c = _untangled([plain[i] for i in pool], [(canon(u), canon(v)) for (u, v), _ in own], below)
            reason.update({pool[i]: own[0][1] for i in c})
            if not c:
                left_alone |= {q for q, _ in own}
    for i, why in sorted(reason.items()):
        q = links[i]
        d.issues.append(Issue("cut_connection", f"dropped: it would connect {why} "
                              f"({q.ev.note if q.ev else 'diffusion below metal'}, {q.conf:.2f})", where(q)))
    for q in refused:
        if q.ev is not None:
            d.issues.append(Issue("refused_connection", f"{q.ev.note}: would short transistors", where(q)))
    for (u, v) in stuck:
        d.issues.append(Issue("contradiction", "two outputs are joined by strong evidence only; a transistor may be misread",
                              gates_box(gates, u, v)))
    bars = _lone_bars(kept + ruled, gates, lab, uf, raw.metal_stats, (VDD, GND)) if seg.opened is not None else []
    raw.links = kept + supply + ruled + bars
    for q in supply + list({q.b: q for q in lines if any(q is k for k in kept)}.values()) + bars:
        d.issues.append(Issue("inferred_supply", q.ev.note, where(q)))
    for q in kept:
        if q.ev is not None and q.ev.note in below:
            d.issues.append(Issue("inferred_crossunder", q.ev.note, where(q)))
    for s in raw.sites:
        s.contact = 0.0
    for q in raw.links:
        if q.ev is None or q.a[0] == "s" or q.b[0] == "m":
            continue
        if q.a[0] == "d":                                    # two pieces of one strip, no contact
            d.issues.append(Issue("inferred_strip", q.ev.note, where(q)))
            continue
        if hasattr(q.site, "box"):
            x0, y0, x1, y1 = q.site.box
            d.contacts.append(Contact(q.a[1], q.b[1], (x0 + x1) // 2, (y0 + y1) // 2, q.ev))
            q.site.contact = q.ev.conf
        else:
            d.contacts.append(Contact(q.a[1], q.b[1], *q.site, q.ev))
    d.meta.update(crossings_reclassified_as_gates=sum(q.ev is None for q in refused), connections_cut=len(reason))
    done = {id(q.site) for q in ruled}
    todo = [s for s in todo if id(s) not in done]

    # 3. nets
    groups = defaultdict(lambda: ([], []))
    used = set()
    for g in gates:
        used |= {uf.find(("m", g.metal)), uf.find(("d", g.a)), uf.find(("d", g.b))}
    for c in d.contacts:
        used.add(uf.find(("m", c.metal)))
    used |= {uf.find(VDD), uf.find(GND)}
    for k in list(uf.p):
        r = uf.find(k)
        if k[0] == "m":
            groups[r][0].append(int(k[1]))
        elif k[0] == "d":
            groups[r][1].append(int(k[1]))
    for g in gates:
        groups[uf.find(("m", g.metal))][0].append(int(g.metal))
    ids = {}
    order = [uf.find(GND), uf.find(VDD)] + sorted((u for u in used if u not in (uf.find(GND), uf.find(VDD))), key=str)
    if uf.find(GND) == uf.find(VDD):
        d.issues.append(Issue("short", "power and ground are connected; at least one connection is wrong"))
        order = order[1:]
    for i, r in enumerate(order):
        ids[r] = i
        kind = "ground" if r == uf.find(GND) else "power" if r == uf.find(VDD) else "signal"
        nm = {"ground": "gnd", "power": "vdd"}.get(kind, f"n{i}")
        d.nets.append(Net(i, nm, kind, sorted(set(groups[r][0])), sorted(set(groups[r][1]))))
    # 4. transistors; pieces of one channel share the same three terminals and touch
    merged, pieces = {}, []
    for g in gates:
        merged.setdefault((g.metal, min(g.a, g.b), max(g.a, g.b)), []).append(g)
    for (m, a, b), v in sorted(merged.items(), key=lambda kv: (kv[1][0].box[1], kv[1][0].box[0])):
        main = max(v, key=lambda s: (s.box[2] - s.box[0]) * (s.box[3] - s.box[1]))
        bx = np.array([s.box for s in v])
        box = (int(bx[:, 0].min()), int(bx[:, 1].min()), int(bx[:, 2].max()), int(bx[:, 3].max()))
        W = main.box[2] - main.box[0] if main.axis == 0 else main.box[3] - main.box[1]
        Lg = main.length or (main.box[3] - main.box[1] if main.axis == 0 else main.box[2] - main.box[0])
        s, dr, gt = (ids[uf.find(k)] for k in (("d", a), ("d", b), ("m", m)))
        if s == dr:
            d.issues.append(Issue("shorted_device", "source and drain are the same net; not emitted", main.box))
            continue
        if d.nets[dr].kind != "signal":
            s, dr = dr, s
        pieces.append(["pmos" if lab[a] == PD else "nmos", gt, s, dr, float(W), float(Lg), box, main, 99 if main.why.startswith("repair") else _metal_len(f.metal, main)])
    d.transistors, thin = _merge_fingers(pieces, min_width, finger_px)
    there, again = [t.bbox for t in d.transistors], False
    for p in sorted(thin, key=lambda p: -p[4]):              # part of the channel may be hidden, or read as a region of its own
        b, v = widen(seg.tiles, seg.stats, lab, raw.metal_lbl, p[7]), p[7].axis == 0
        w = b[2] - b[0] if v else b[3] - b[1]
        if w >= min_width and p[8] >= 18 and not any(min(b[2], q[2]) - max(b[0], q[0]) > 3 and min(b[3], q[3]) - max(b[1], q[1]) > 3 for q in there):
            p[7].why += f"; {p[4]:.0f} px of the channel are clear, it goes on to {w} px"
            p[4], p[6], again = float(w), b, True
            there.append(b)
    if again:
        d.transistors, thin = _merge_fingers(pieces, min_width, finger_px)
    if thin:
        d.meta["rejected_slivers"] = len(thin)
        for p in thin:                                       # most are scraps, but some may be a gate half hidden by dirt
            if p[4] >= 14 and p[7].conf > 0.6 and 28 <= p[5] <= 48:
                d.issues.append(Issue("narrow_device", f"looks like a gate, but only {p[4]:.0f} px of it can be seen; not in the netlist", p[6]))
    for s in todo:
        s.contact = 0.0
    d.meta.update(contacts_undecided=len(todo), pads=sorted(int(m) for m in pads), repairs=[r.__dict__ for r in repairs])
    return d
