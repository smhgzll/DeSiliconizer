"""Dark photographs, contact rings, bond balls, supply pads and two dies of one layout."""
from dataclasses import replace

import cv2
import numpy as np
import pytest
from test_damage import analyse, exact, scratch

from desiliconizer.extract import connect, metalgate, polarity
from desiliconizer.extract.connect import Link, UnionFind, _merge_fingers, _pad_rails, find_pads
from desiliconizer.extract.metalgate import Site, _pieces, _vote_twins, extract
from desiliconizer.extract.polarity import _exchange, decide, settle, wire_ends
from desiliconizer.imaging.enhance import brighten
from desiliconizer.imaging.features import bond_balls, compute_features, dim_metal, fill_rings, take_metal
from desiliconizer.imaging.register import _plausible
from desiliconizer.ir import Evidence
from desiliconizer.pipeline import run
from desiliconizer.project import Annotations, Project
from desiliconizer.segmentation.contacts import not_outlines
from desiliconizer.segmentation.metalgate import ND, NF, PD, PF, bare_between, fit_colour_model


# -- brightness ---------------------------------------------------------------------------

def test_dark_photo_is_brightened_and_read(synth, tmp_path):
    die, _ = synth("gates")
    dark = (die.image * np.array([0.72, 0.70, 0.66])).astype(np.uint8)
    assert brighten(dark) is not dark and exact(die, analyse(tmp_path, die, dark))


def test_bright_photo_is_left_alone(synth):
    im = synth("gates")[0].image
    assert brighten(im) is im


# -- alignment ----------------------------------------------------------------------------

def test_transform_into_one_spot_is_refused():
    pts = np.float32([[10, 10], [900, 20], [880, 700], [30, 720]])
    assert _plausible(np.array([[1e-6, 0, 400], [0, 1e-6, 300], [0, 0, 1.0]]), pts, (800, 1000))
    assert not _plausible(np.array([[2.5, 0.01, 40], [-0.01, 2.5, 30], [0, 0, 1.0]]), pts, (800, 1000))


# -- contact rings ------------------------------------------------------------------------

def wires(h=120, w=300):
    metal, light = np.zeros((h, w), np.uint8), np.full((h, w), 150, np.uint8)
    metal[50:66, 20:280] = 1
    return metal, light


def paint(metal, light):
    light[metal > 0] = 245
    return light


def test_ring_that_cuts_a_wire_is_closed():
    metal, light = wires()
    metal[50:66, 100:105] = 0
    paint(metal, light)[50:66, 100:105] = 185
    assert fill_rings(metal, light)[50:66, 100:105].all()
    assert not fill_rings(metal, light, px=0)[50:66, 100:105].any()


def test_gap_with_an_outline_stays_open():
    metal, light = wires()
    metal[50:66, 100:105] = 0
    paint(metal, light)[50:66, 100:105] = 185
    light[50:66, 102] = 90
    assert not fill_rings(metal, light)[50:66, 100:105].any()


def test_notch_at_an_edge_is_not_filled():
    metal, light = wires()
    metal[50:53, 100:108] = 0
    paint(metal, light)[50:53, 100:108] = 185
    assert not fill_rings(metal, light)[50:53, 100:108].any()


# -- bond balls and supply pads -----------------------------------------------------------

def ball_picture(on_pad):
    metal = np.zeros((1200, 1600), np.uint8)
    if on_pad:
        metal[350:850, 350:850] = 1
    metal[500:530, 0:360] = metal[700:730, 840:1600] = 1
    lab = np.full((1200, 1600, 3), 128, np.uint8)
    lab[..., 0] = np.where(metal > 0, 245, 150)
    cv2.circle(lab, (600, 600), 220, (60, 135, 150), -1)
    metal[lab[..., 0] < 100] = 0
    return lab, metal


def test_ball_on_a_pad_is_found_but_not_a_stain():
    balls = bond_balls(*ball_picture(True))
    assert len(balls) == 1 and np.hypot(balls[0][0] - 600, balls[0][1] - 600) < 20 and abs(balls[0][2] - 220) < 25
    lab, metal = ball_picture(False)
    metal[:, 300:] = 0
    assert not bond_balls(lab, metal)


def feeding(sources, outputs=0):
    """Gates whose source is the pad's metal (id 1): ``sources`` = [(class, gate metal, drain tile)]."""
    uf, lab, gates = UnionFind(), [NF, PD, ND], []
    uf.union(("m", 1), ("d", 1)), uf.union(("m", 1), ("d", 2))
    for cls, gate, drain in sources:
        lab += [cls] * (drain + 1 - len(lab))
        gates.append(Site("gate", gate, 1 if cls == PD else 2, drain, (0, 0, 9, 9), 0, (0, 0), (False, False), 1.0))
    return uf, np.array(lab), gates


@pytest.mark.parametrize("cls,rail", [(PD, ("s", 1)), (ND, ("s", 0))])
def test_pad_that_feeds_one_type_is_a_supply(cls, rail):
    uf, lab, gates = feeding([(cls, 10 + i, 3 + i) for i in range(9)])
    q, = _pad_rails(uf, lab, gates, {1: (5, 5)}, (("s", 1), ("s", 0)))
    assert q.a == rail and q.ev.source == "inferred" and q.ev.conf < 1 and uf.find(rail) == uf.find(("m", 1))


def test_output_pad_is_no_supply():
    """Twenty fingers of one large transistor share a gate."""
    uf, lab, gates = feeding([(PD, 10, 3 + i) for i in range(20)])
    assert not _pad_rails(uf, lab, gates, {1: (5, 5)}, (("s", 1), ("s", 0)))


def test_dark_silicon_between_close_wires_is_no_ball():
    lab, metal = ball_picture(True)
    for x in range(420, 800, 60):                            # a transistor folded up: wires stay visible, a ball would hide them
        metal[420:780, x:x + 20] = 1
        lab[420:780, x:x + 20, 0] = 100
    assert not bond_balls(lab, metal)


def test_pads_are_solid_metal_or_below_a_ball():
    metal = np.zeros((900, 900), np.uint8)
    metal[100:400, 100:400] = metal[600:620, 100:800] = 1
    _, lbl = cv2.connectedComponents(metal, connectivity=4)
    assert set(find_pads(metal, lbl)) == {lbl[200, 200]}
    assert set(find_pads(metal, lbl, [(300, 610, 50)])) == {lbl[200, 200], lbl[610, 300]}


# -- two dies -----------------------------------------------------------------------------

def test_metal_of_a_second_die_replaces_scratched_metal(synth, tmp_path):
    """The first die has colours but lost a wire without a trace, the second is grey but whole."""
    die, _ = synth("shift")
    grey = cv2.cvtColor(cv2.cvtColor(die.image, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    for name, im in (("die.png", scratch(die, 70, False)), ("metal.png", (grey * 0.75).astype(np.uint8))):
        cv2.imwrite(str(tmp_path / name), im)
    r = run(Project(tmp_path, "two", {"top": "die.png", "metal": "metal.png"}, annotations=Annotations(seeds=die.seeds)).save())
    assert exact(die, r)


def test_old_metal_completes_a_shape_but_never_joins_two(synth):
    f = compute_features(synth("gates")[0].image)
    g = compute_features(synth("gates")[0].image)
    f.metal, g.metal = np.zeros_like(f.metal), np.zeros_like(g.metal)
    f.metal[50:66, 20:280] = 1
    g.metal[50:66, 20:270] = 1                               # the tip is dim on the second die
    g.lab[..., 0] = np.where(g.metal > 0, 245, 150)
    g.lab[50:66, 270:280, 0] = 190
    assert dim_metal(f, g)[52:64, 272:278].all()
    f.metal[90:110, 20:280] = 1
    g.metal[90:110, 20:140] = g.metal[90:110, 150:280] = 1   # here the dies differ
    g.lab[90:110, 20:280, 0] = 245
    g.lab[90:110, 140:150, 0] = 172                          # brighter than bare surface, but glare can do that
    assert not dim_metal(f, g)[90:110, 140:150].any()
    g.lab[90:110, 140:150, 0] = 195                          # the dark ring of a contact in one wire
    assert dim_metal(f, g)[92:108, 141:149].all()


def test_bare_field_on_the_other_die_proves_a_gate(synth):
    die, _ = synth("gates")
    f = compute_features(die.image)
    mu, sd = fit_colour_model(f, [(*q["box"], q["cls"]) for q in die.seeds])
    open_ = cv2.distanceTransform(1 - f.metal, cv2.DIST_L2, 5) > 12
    def place(cls):                                          # a spot of bare surface of one class
        q = cv2.erode(((die.classes == cls) & open_).astype(np.uint8), np.ones((31, 31), np.uint8))
        y, x = (int(v[len(v) // 2]) for v in np.nonzero(q))
        return x - 15, y - 15, x + 15, y + 15
    g = compute_features(die.image)
    for cls, diff in ((NF, PD), (PF, ND)):
        x0, y0, x1, y1 = box = place(cls)
        g.metal[y0 - 3:y1 + 3, x0 - 3:x1 + 3] = 1             # covered by metal on the second die only
        assert bare_between(f, mu, sd, box, 0, diff, (x0, x1)) == 0      # one photo: nothing is seen below metal
        assert bare_between(take_metal(f, g), mu, sd, box, 0, diff, (x0, x1)) == -1


def test_ring_between_outlines_of_a_well_is_no_contact():
    metal, line = np.zeros((90, 90), np.uint8), np.zeros((90, 90), np.uint8)
    metal[35:55] = 1
    ring = np.array([(45, 45, 60, 0)])                       # x, y, strength, axis
    assert len(not_outlines(ring, metal, line)) == 1         # nothing beside the wire: a contact
    line[:, 37:40], line[:, 51:54] = 60, 60                  # two outlines pass below the wire
    assert len(not_outlines(ring, metal, line)) == 0


# -- places in pieces, equal places ---------------------------------------------------------

def strips(crack, *, line=False, depth=20, h=140, w=200):
    """A gate plate between an upper and a lower strip, both with a crack of the tiles in the middle."""
    metal, tiles, ridge = np.zeros((h, w), np.uint8), np.zeros((h, w), np.int32), np.zeros((h, w), np.uint8)
    metal[50:80, 40:160] = 1
    x = 100
    for k, (a, b) in enumerate(((45, x - crack // 2), (x + crack - crack // 2, 155))):
        tiles[46 - depth:46, a:b] = 1 + k
        tiles[84:84 + depth, a:b] = 3 + k
    if line:
        ridge[46 - depth:46, x - 1:x + 2] = 60
    lab = np.full(5, PD)
    stats = np.array([[0] * 5] + [[np.nonzero(tiles == t)[1].min(), np.nonzero(tiles == t)[0].min(), 50, depth, 50 * depth] for t in range(1, 5)])
    rows = [(1, 1 + k, 3 + k, 0, 46, 83, a, b - 1, 28, 0, False, 0, False) for k, (a, b) in enumerate(((45, x - crack // 2), (x + crack - crack // 2, 155)))]
    return rows, metal, cv2.distanceTransform(1 - metal, cv2.DIST_L2, 5), tiles, stats, lab, ridge


def test_gate_in_two_pieces_is_one_place():
    group, inner = _pieces(*strips(6), None)
    assert group[0] == group[1] and inner == [[False, True], [True, False]]


@pytest.mark.parametrize("case", [dict(crack=6, line=True, depth=40), dict(crack=30), dict(crack=6, depth=11)],
                         ids=["outline between two drains", "field gap", "sliver"])
def test_two_transistors_on_one_gate_stay_apart(case):
    group, _ = _pieces(*strips(**case), None)
    assert group[0] != group[1]


def test_doubtful_place_is_read_like_its_twins():
    metal, sites = np.zeros((200, 1200), np.uint8), []
    for k in range(11):
        x = 60 + 100 * k
        metal[80:110, x - 20:x + 20] = 1
        metal[110:190, x - 5:x + 5] = 1
        sites.append(Site("gate", 1, 1, 2, (x - 20, 78, x + 20, 112), 0, (0, 0), (False, False), 0.9, why="outline seam on metal"))
    sites[3].kind = sites[5].kind = "cross"
    sites[5].why = "metal narrower than minimum gate length"
    _vote_twins(sites, metal, np.array([NF, PD, PD]), share=0.75)
    assert sites[3].kind == "gate" and sites[3].why.startswith("rule: ")
    assert sites[5].kind == "cross"                          # certain places are not outvoted
    few = [Site(s.kind, 1, 1, 2, s.box, 0, (0, 0), (False, False), 0.9) for s in sites[4:8]]
    _vote_twins(few, metal, np.array([NF, PD, PD]))
    assert [s.kind for s in few] == [s.kind for s in sites[4:8]]


def test_folded_transistor_is_one_but_array_places_are_not():
    main = Site("gate", 1, 1, 2, (0, 0, 1, 1), 0, (0, 0), (False, False), 0.9, why="seen")
    piece = lambda x, gate: ["pmos", gate, 7, 8, 40.0, 30.0, (x, 100, x + 40, 130), main, 40]         # noqa: E731
    folded, _ = _merge_fingers([piece(x, 5) for x in (0, 80, 160, 240)], 24, 160)
    assert len(folded) == 1 and folded[0].w == 160 and len(folded[0].fingers) == 4
    row, _ = _merge_fingers([piece(x, g) for x, g in ((0, 5), (80, 6), (160, 5), (240, 6), (320, 5), (400, 5))], 24, 160)
    assert sorted((t.gate, t.bbox[0], t.bbox[2]) for t in row) == [(5, 0, 40), (5, 160, 200), (5, 320, 440), (6, 80, 120), (6, 240, 280)]


# -- polarity -------------------------------------------------------------------------------

def test_wire_ends_in_all_directions():
    m = np.zeros((200, 300), np.uint8)
    m[90:110, 60:240] = 1
    m[30:170, 140:160] = 1
    got = {tuple(int(v) // 10 for v in p) for p in wire_ends(m)}
    assert len(got) == 4 and all(m[y, x] for x, y in wire_ends(m))
    assert {x for x, y in got if y in (9, 10)} == {6, 23} and {y for x, y in got if x in (14, 15)} == {3, 16}


@pytest.mark.parametrize("a, b, want", [((40, 20, 18), (1, 20, 4), 0), ((1, 20, 4), (40, 20, 18), 1),
                                        ((66, 200, 180), (398, 200, 60), None),      # wires across field pass for gates
                                        ((40, 3, 3), (0, 3, 0), None), ((30, 20, 18), (10, 20, 4), None), ((8, 20, 18), (0, 20, 4), None)],
                         ids=["as read", "exchanged", "measures disagree", "too few ends", "not clear", "too small"])
def test_polarity_needs_both_measures(a, b, want):
    assert decide(a, b) == want


def test_right_polarity_is_never_turned(synth):
    die, r = synth("lfsr")
    f, seg = r.features, r.seg
    every = np.arange(1, len(seg.stats))
    assert (_exchange(_exchange(seg, every), every).post == seg.post).all()
    all_doubtful = replace(seg, doubt=np.r_[False, np.ones(len(every), bool)])
    got, raw, out = settle(all_doubtful, lambda s: extract(f, s), f.metal)
    assert not any(turned for _, _, turned, _ in out) and (got.label == seg.label).all() and raw.sites


def test_exchanged_block_is_turned_back(synth, monkeypatch):
    _, r = synth("gates")
    seg, every = r.seg, np.arange(1, len(r.seg.stats))
    wrong = _exchange(replace(seg, doubt=np.r_[False, np.ones(len(every), bool)]), every)
    good = lambda s: bool((s.label[every] == seg.label[every]).all())                       # noqa: E731
    monkeypatch.setattr(polarity, "measure", lambda s, raw, *a: (40, 20, 18) if raw else (1, 20, 4))
    got, raw, out = settle(wrong, good, r.features.metal)
    assert [x for _, _, x, _ in out] == [True] and raw is True and good(got) and not got.doubt.any()


def test_a_joined_strip_is_reported_as_an_inference_and_not_as_a_contact(synth, tmp_path, monkeypatch):
    die, _ = synth("gates")
    cv2.imwrite(str(tmp_path / "die.png"), die.image)
    joined = []

    def bridge(seg, f, uf, cross, gates, **_):                # joins two pieces that are one strip anyway
        s = max(cross, key=lambda s: s.conf)
        joined.append(Link(("d", s.a), ("d", s.b), 0.9, (12, 34), Evidence("rule", 0.9, "the strip is broken here")))
        return joined[-1:]
    monkeypatch.setattr(connect, "_bridge", bridge)
    r = run(Project(tmp_path, "one", {"top": "die.png", "metal": "die.png"}, annotations=Annotations(seeds=die.seeds)).save())
    n = len(r.raw.metal_stats)
    assert joined and all(c.metal < n for c in r.design.contacts) and all(m < n for q in r.design.nets for m in q.metal)
    assert [i.bbox[:2] for i in r.design.issues if i.text == "the strip is broken here"] == [(12, 34)]


@pytest.mark.parametrize("cover,gates", [(1.0, True), (0.3, False)], ids=["metal over the whole way", "metal over a part only"])
def test_two_strips_with_their_outlines_beside_the_metal_make_a_gate(synth, monkeypatch, cover, gates):
    """What lies below scratched-off gate metal looks like diffusion, but the outlines of both strips say otherwise."""
    _, r = synth("gates")
    f = replace(r.features, marks=r.features.ridge)
    known = {(s.a, s.b) for s in extract(f, r.seg).sites if s.kind == "gate"}
    monkeypatch.setattr(metalgate, "bare_between", lambda *a: 0.9)                       # the first photo: as if the strip went on
    monkeypatch.setattr(metalgate, "edge_beside", lambda *a, **k: 12)                    # the clean one: a line between both
    monkeypatch.setattr(metalgate, "narrows", lambda *a: False)
    monkeypatch.setattr(metalgate, "covered", lambda *a, **k: cover)
    monkeypatch.setattr(metalgate, "LONGEST_GATE", 60)                                   # the drawn channels are longer than those of the chip
    got = {(s.a, s.b) for s in extract(f, r.seg).sites if s.kind == "gate"}
    assert known and (known <= got if gates else not known & got)
