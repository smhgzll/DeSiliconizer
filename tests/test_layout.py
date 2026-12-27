"""The drawing with standard parts against the pixels it was made from."""
import itertools
from collections import defaultdict

import numpy as np
import pytest

from desiliconizer.backends import layout, program, strips


def test_rectangles_cover_a_bent_wire_and_nothing_else():
    m = np.zeros((120, 160), bool)
    m[10:22, 10:150] = m[10:110, 138:150] = m[60:72, 40:150] = True
    q = strips.rectangles(m)
    got = np.zeros_like(m)
    for x0, y0, x1, y1, _ in q:
        got[int(y0):int(y1), int(x0):int(x1)] = True
    assert (got & m).sum() / (got | m).sum() > 0.97 and len(q) <= 5


def test_the_grid_of_the_drawing_is_found_again():
    rng = np.random.default_rng(4)
    unit, ox, oy = 4.3, 1.7, 2.9
    rects = []
    for _ in range(900):
        x, y, long = rng.integers(5, 800), rng.integers(5, 700), rng.integers(12, 80)
        w, h = (3, long) if rng.random() < 0.5 else (long, 3)
        rects.append((*(np.array([x * unit + ox, y * unit + oy, (x + w) * unit + ox, (y + h) * unit + oy]) + rng.normal(0, 0.4, 4)), h > w))
    g = layout.find_grid(rects, (3400, 3800))
    assert g.found and abs(g.unit - unit) < 0.01
    off = np.array([g.box(q[:4]) for q in rects])
    assert np.abs(off - np.round(off)).mean() < 0.15


@pytest.fixture(params=["counter", "shift"])
def drawn(synth, request):
    _, r = synth(request.param)
    return r, layout.standard_layout(r)


def test_parts_of_different_nets_do_not_touch(drawn):
    r, lay = drawn
    for a, b in itertools.combinations(lay.metal, 2):
        if a[0] != b[0]:
            assert min(a[3], b[3]) <= max(a[1], b[1]) or min(a[4], b[4]) <= max(a[2], b[2]), (a, b)


def test_every_transistor_lies_between_its_nets(drawn):
    r, lay = drawn
    metal, diff = defaultdict(list), defaultdict(list)
    for n, *b in lay.metal:
        metal[n].append(b)
    for n, _, *b in lay.diff:
        diff[n].append(b)
    over = lambda a, b, m=0: min(a[2], b[2]) - max(a[0], b[0]) >= m and min(a[3], b[3]) - max(a[1], b[1]) >= m            # noqa: E731
    assert set(lay.channels) == {t.id for t in r.design.transistors}
    right = 0
    for t in r.design.transistors:
        b = [q for f in lay.channels[t.id] for q in f]
        right += all((any(over(q, m, 1) for q in b for m in metal[t.gate]), any(over(q, m) for q in b for m in diff[t.source]), any(over(q, m) for q in b for m in diff[t.drain])))
    assert right >= 0.95 * len(r.design.transistors)


def test_the_drawing_covers_the_metal(drawn):
    r, lay = drawn
    g, lbl = lay.grid, r.raw.metal_lbl
    of = {m: n.id for n in r.design.nets for m in n.metal}
    want = np.isin(lbl, list(of))
    got = np.zeros_like(want)
    for n, *b in lay.metal:
        if n is not None:
            x0, y0, x1, y1 = (int(round(o + g.unit * v)) for o, v in zip((*g.origin, *g.origin), b))
            got[max(y0, 0):y1, max(x0, 0):x1] = True
    assert (want & got).sum() / (want | got).sum() > 0.93


def test_metal_of_another_net_beside_a_place_is_refused():
    cell = [(0, 0, 10, 10, 1, 25, 5, 7, 0)]                     # transistor 0: line of net 7 on the right, supply (net 1) on the left
    program._clear(cell, [(7, 25, 0, 28, 40), (1, 2, 0, 5, 40)], {0: 1})
    program._clear(cell, [(3, 12, 17, 18, 20)], {0: 1})         # below it
    with pytest.raises(ValueError, match="place 0"):
        program._clear(cell, [(1, 12, 8, 20, 12)], {0: 1})      # old metal at the supply would hold the gate when it goes to the line
