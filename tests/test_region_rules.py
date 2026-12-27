"""Rules about single regions and gates, each on a small drawn example."""
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from desiliconizer.extract.metalgate import Site, _sliver
from desiliconizer.extract.polarity import wire_ends
from desiliconizer.extract.underpass import underpasses
from desiliconizer.segmentation.metalgate import FAR_PX, KNOTS, ND, NF, NK, PD, PF, WELL_BLIND_PX, in_slits, outlined, tile_unary
from desiliconizer.segmentation.tiles import Runs, below_dirt, make_tiles

NEAR, FAR = KNOTS < WELL_BLIND_PX, KNOTS >= FAR_PX


def colours():
    """A colour model: beside metal two pairs of classes, far from it p field alone stands out."""
    mu = np.zeros((4, NK, 3))
    mu[..., 0] = 183
    for c, near, far in ((NF, -8, -3), (PF, 12, -18), (PD, 12, -10), (ND, -8, -3)):
        mu[c, :, 1] = np.where(NEAR, near, far)
    return mu, np.full((4, NK, 3), 4.0)


def region(near, far, n=30000):
    mean = np.zeros((1, NK, 3))
    mean[..., 0], mean[..., 1] = 183, np.where(NEAR, near, far)
    return np.where(NEAR | FAR, n, 0)[None].astype(float), mean


def test_far_pixels_still_name_the_well():
    u = tile_unary(*region(1.9, -18), *colours())[0]          # nothing to see beside metal, plainly p field far from it
    assert u.argmax() == PF


@pytest.mark.parametrize("along,sure,want", [(60, 0.99, False), (60, 0.6, True), (15, 0.99, True)])
def test_a_thin_slit_is_a_drain_if_it_is_long_and_sure(along, sure, want):
    stats = np.array([[0, 0, 0, 0, 0], [0, 0, along, 40, along * 40], [0, 60, along, 6, along * 6]])
    s = Site("gate", 1, 1, 2, (0, 40, along, 60), 0, (0, 0), (False, False), 0.9)
    assert _sliver(stats, np.array([1, 1, sure]), s, 8) == want


def two_regions(line_old, line_new, gap_from_metal=40):
    """One gap between two regions, with a line of the given height in either photo."""
    metal = np.zeros((120, 160), np.uint8)
    metal[:60 - gap_from_metal] = 1
    old, new = np.zeros((120, 160), np.float32), np.zeros((120, 160), np.float32)
    old[59:62], new[59:62] = line_old, line_new
    one = lambda v: np.array([v])
    return outlined(Runs(one(1), one(2), one(20), one(140), one(59), one(62), one(0), one(0)), np.array([True]), metal, old, new)[0]


def test_a_gap_is_an_outline_only_if_both_photos_show_it():
    assert two_regions(20, 12)
    assert not two_regions(20, 0) and not two_regions(0, 12)
    assert not two_regions(20, 12, gap_from_metal=6)          # there it may be the edge of the metal


def test_wide_metal_has_no_wire_end():
    metal = np.zeros((200, 300), np.uint8)
    metal[40:52, 20:200] = 1                                  # a wire
    metal[120:160, 20:200] = 1                                # a gate-wide bar
    ends = lambda **k: {int(y) // 100 for x, y, *_ in wire_ends(metal, **k)}
    assert ends(widest=17) == {0} and ends() == {0, 1}


@pytest.mark.parametrize("marks,joined", [(False, True), (True, False)])
def test_an_outline_that_ends_short_of_the_metal_of_another_die_still_parts(marks, joined):
    metal = np.zeros((120, 200), np.uint8)
    metal[:30] = metal[90:] = 1
    ridge = np.zeros((120, 200), np.float32)
    ridge[34:86, 99:102] = 40                                 # 4 px are open at both ends
    dist = cv2.distanceTransform(1 - metal, cv2.DIST_L2, 5)
    lbl, _, links = make_tiles(metal, ridge, dist=dist, marks=np.zeros_like(ridge) if marks else None)
    a, b = lbl[60, 50], lbl[60, 150]
    assert a and b and (a == b or links[a] == links[b]) == joined


@pytest.mark.parametrize("dirt,shown,edge,found", [(True, 20, 60, True), (False, 20, 60, False), (True, 6, 60, False), (True, 20, 8, False)],
                         ids=["below dirt", "clean", "the other photo shows nothing", "edge of metal"])
def test_dirt_hides_an_outline_that_the_other_photo_shows(dirt, shown, edge, found):
    metal = np.zeros((160, 160), np.uint8)
    metal[:, :80 - edge] = 1
    line, marks, light = np.zeros((160, 160), np.uint8), np.zeros((160, 160), np.float32), np.full((160, 160), 183, np.uint8)
    line[:60, 79:82] = line[100:, 79:82] = 1                  # an outline with a gap of 40 px
    marks[:, 78:83] = shown
    if dirt:
        light[55:105, 60:110] = 100
    out = below_dirt(line, metal, marks, light)
    assert bool(out[62:98, 78:83].any(1).all()) == found and not out[:, 90:].any()


@pytest.mark.parametrize("open_", [False, True])
def test_a_slit_open_to_the_field_beside_it_is_no_part_of_the_strip(open_):
    st = np.array([[0, 0, 0, 0, 0], [100, 60, 34, 40, 1360], [100, 30, 34, 6, 204], [140, 0, 300, 50, 15000]])
    links = np.array([-1, 1, 2, 2 if open_ else 3])           # the slit 2 and the field 3 are one region, or not
    one = lambda v: np.array([v])
    runs = Runs(one(2), one(1), one(100), one(133), one(36), one(60), one(18), one(0))
    assert in_slits(runs, st, np.array([True]), links)[0] != open_


@pytest.mark.parametrize("case,found", [("corner", True), ("one end", False), ("field beside", False), ("a well", False)])
def test_a_strip_round_a_corner_joins_its_two_ends(case, found):
    """An L of p field between two pieces of p+, each behind a wire."""
    t, w = np.zeros((300, 300), np.int32), 120 if case == "a well" else 40
    t[60:60 + w, 40:200] = t[60:220, 40:40 + w] = 1
    t[240:280, 40:40 + w] = 2                                 # goes on below the lower wire
    t[60:60 + w, 220:260] = 3                                 # and below the one at the right
    label = np.array([NF, PF, PD, PF if case == "one end" else PD])
    if case == "field beside":
        t[240:280, 10:200] = 2                                # what lies behind the lower wire is much wider
    n = 4
    stats = np.array([[0] * 5] + [[*np.array(np.nonzero(t == k))[::-1].min(1), *(np.ptp(np.array(np.nonzero(t == k))[::-1], axis=1) + 1), (t == k).sum()] for k in range(1, n)])
    one = lambda *v: np.array(v)
    runs = Runs(one(1, 1), one(2, 3), one(40, 60), one(39 + w, 59 + w), one(219, 199), one(240, 220), one(16, 16), one(0, 1))
    got = underpasses(SimpleNamespace(runs=runs, label=label, stats=stats, tiles=t))
    assert [q[:2] for q in got] == ([(1, [2, 3])] if found else [])
