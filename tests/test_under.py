"""Strips below other wires, found by their two outlines (under.py)."""
from types import SimpleNamespace

import numpy as np
import pytest

from desiliconizer.extract import metalgate, under
from desiliconizer.extract.metalgate import Site
from desiliconizer.segmentation.metalgate import NF, PD

SURFACE, LINE, RIM, METAL = 120, 95, 25, 225
UPPER, LOWER = (100, 40, 115, 100), (100, 220, 115, 290)     # metal 1 ends at y = 100, metal 2 begins at y = 220
OPENINGS = [(92, 66, 123, 108), (92, 212, 123, 254)]


class Die:
    """Two vertical wires that end opposite each other, two wires that pass between them, and a strip below with an outline at x = 90 and 125."""

    def __init__(self, *, lines=(90, 125), wires=((130, 145), (170, 185)), openings=OPENINGS, lower=LOWER, gap=1.0):
        self.light = np.full((340, 260), SURFACE, np.float32)
        self.ml = np.zeros((340, 260), np.int32)
        self.openings = list(openings)
        for x in lines:                                      # ``gap``: part of the way on which the line is drawn
            self.light[106:106 + int(108 * gap), x:x + 2] = LINE
        for x0, y0, x1, y1 in self.openings:
            self.light[y0:y1, x0:x1] = RIM
            self.light[y0 + 4:y1 - 4, x0 + 4:x1 - 4] = 140
        for m, (x0, y0, x1, y1) in ((1, UPPER), (2, lower)):
            self.put(m, x0, y0, x1, y1)
        for k, (a, b) in enumerate(wires):
            self.put(3 + k, 0, a, 260, b)
        self.tiles = np.ones_like(self.ml)
        self.stats, self.label = np.array([[0, 0, 0, 0, 0], [0, 0, 260, 340, 88400]]), np.array([NF, NF])
        self.gates, self.bars, self.turned = [], [], False

    def put(self, m, x0, y0, x1, y1):
        self.light[y0:y1, x0:x1], self.ml[y0:y1, x0:x1] = METAL, m

    def region(self, box, kind):
        x0, y0, x1, y1 = box
        self.tiles[y0:y1, x0:x1] = len(self.label)
        self.label = np.append(self.label, kind)
        self.stats = np.vstack([self.stats, (x0, y0, x1 - x0, y1 - y0, (x1 - x0) * (y1 - y0))])

    def judge(self, box, m, axis):
        """What the model of rims.py would say: 1 in an opening, -1 over thick oxide."""
        if self.turned:
            box = box[1], box[0], box[3], box[2]
        x, y = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
        return 1.0 if any(a <= x < c and b <= y < d for a, b, c, d in self.openings) else -1.0

    def search(self, ends=None, **more):
        ends = ends or [((100, 74, 115, 100), 1, 1.0, True), ((100, 220, 115, 246), 2, 1.0, False)]
        light, ml, tiles, stats, gates, bars = self.light, self.ml, self.tiles, self.stats, self.gates, self.bars
        flip = lambda b: (b[1], b[0], b[3], b[2])            # noqa: E731
        if self.turned:
            light, ml, tiles, stats = light.T, ml.T, tiles.T, stats[:, [1, 0, 3, 2, 4]]
            ends, gates, bars = [(flip(b), *q) for b, *q in ends], [flip(b) for b in gates], [(flip(b), m) for b, m in bars]
        lab = np.stack([light, np.full_like(light, 128), np.full_like(light, 128)], -1).astype(np.uint8)
        f = SimpleNamespace(lab=lab, metal=(ml > 0).astype(np.uint8))
        out = under.strips_below(f, SimpleNamespace(tiles=tiles, stats=stats, label=self.label), ml, ends, gates, bars, judge=self.judge, **more)
        return {(q.metal, q.other) for q in out}, out


JOINED = {frozenset((("m", 1), ("m", 2)))}


def pairs(found):
    return {frozenset((("m", m), o)) for m, o in found}


@pytest.mark.parametrize("turned", (False, True))
def test_two_outlines_join_the_contacts_at_their_ends(turned):
    die = Die()
    die.turned = turned
    found, out = die.search()
    assert pairs(found) == JOINED
    assert all(0.55 < q.conf <= 0.85 and "two outlines" in q.text for q in out)
    assert any("nothing would drive" in q.text for q in out if q.metal == 1)


@pytest.mark.parametrize("lines", ((), (90,), (125,)))
def test_one_line_or_none_is_no_strip(lines):
    assert Die(lines=lines).search()[0] == set()


def test_outlines_that_end_on_the_way_lead_nowhere():
    assert Die(gap=0.3).search()[0] == set()


def test_without_a_wire_in_between_there_would_be_no_strip():
    assert Die(wires=()).search()[0] == set()


def test_a_strip_ends_at_a_channel():
    die = Die()
    die.gates = [(92, 130, 125, 145)]
    assert die.search()[0] == set()


def test_no_strip_runs_on_below_a_wire_over_thin_oxide():
    die = Die()
    die.openings.append((60, 165, 160, 190))
    assert die.search()[0] == set()


def test_no_strip_runs_on_below_a_long_contact_of_other_metal():
    die = Die()
    die.bars = [((60, 168, 160, 187), 4)]
    assert die.search()[0] == set()


def test_wide_metal_hides_too_much_of_the_way():
    assert pairs(Die(wires=((120, 200),)).search()[0]) == JOINED
    far = Die(lower=(100, 330, 115, 340), wires=())
    far.light, far.ml = (np.pad(v, ((0, 220), (0, 0)), constant_values=c) for v, c in ((far.light, SURFACE), (far.ml, 0)))
    far.tiles = np.ones_like(far.ml)
    far.light[106:432, 90:92] = far.light[106:432, 125:127] = LINE
    far.openings = [OPENINGS[0], (92, 432, 123, 474)]
    far.light[432:474, 92:123], far.light[436:470, 96:119] = RIM, 140
    far.light[330:340, 100:115], far.ml[330:340, 100:115] = SURFACE, 0
    far.put(2, 100, 440, 115, 520)
    far.put(3, 0, 130, 260, 420)
    assert far.search([((100, 74, 115, 100), 1, 1.0, True), ((100, 440, 115, 466), 2, 1.0, False)])[0] == set()


def test_a_strip_leads_to_a_region_as_wide_as_itself():
    die = Die(lower=(200, 220, 215, 290), openings=OPENINGS[:1])
    die.region((91, 190, 126, 300), PD)
    ends = [((100, 74, 115, 100), 1, 1.0, True)]
    assert die.search(ends)[0] == {(1, ("d", 2))}
    assert die.search(ends, known={0})[0] == set(), "a contact that is known already asks for other contacts only"
    wide = Die(lower=(200, 220, 215, 290), openings=OPENINGS[:1])
    wide.region((40, 190, 180, 300), PD)
    assert wide.search(ends)[0] == set(), "a region that lies across is another one"


def test_the_well_around_a_strip_will_do_if_the_strip_does_not_show():
    well = (92 - 22, 123 + 21)                               # as far outside of the opening on both sides
    assert pairs(Die(lines=well).search()[0]) == JOINED
    assert Die(lines=(92 - 30, 123 + 14)).search()[0] == set()
    die = Die(lines=well)
    die.gates = [(80, 150, 110, 160)]
    assert die.search()[0] == set(), "a well with a channel is that of transistors"


def test_ends_of_wires():
    ml = np.zeros((300, 300), np.int32)
    ml[40:200, 50:65] = 1                                    # ends on both sides
    ml[40:200, 150:165], ml[185:200, 150:260] = 2, 2         # turns at y = 200
    ends = under.wire_ends((ml > 0).astype(np.uint8), ml)
    assert {(m, axis, box[1] < 100) for box, _, m, axis in ends if axis == 1} == {(1, 1, True), (1, 1, False), (2, 1, True)}
    assert all(max(box[2] - box[0], box[3] - box[1]) == under.END for box, *_ in ends)


def site(kind, metal, a, b, box, axis=1, **more):
    return Site(kind, metal, a, b, box, axis, (0, 0), (False, False), 0.9, **more)


def asked(monkeypatch, sites, score):
    """{metal: (score, needed, known?)} of the ends that ``led_below`` hands on."""
    ml = np.zeros((400, 300), np.int32)
    ml[40:200, 50:65] = 1
    got = {}

    def keep(f, seg, ml, ends, gates, bars, *, judge, known):
        got.update({m: (v, need, i in known) for i, (_, m, v, need) in enumerate(ends)})
        return []
    monkeypatch.setattr(under, "strips_below", keep)
    monkeypatch.setattr(under, "passing", lambda *q: [])     # these are about the ends
    monkeypatch.setattr(under, "face_to_face", lambda *q: [])
    metalgate.led_below(SimpleNamespace(metal=(ml > 0).astype(np.uint8), lab=None), None, ml, sites, score, set(), 24)
    return got


def test_a_weak_end_counts_only_where_the_wire_needs_a_driver(monkeypatch):
    weak = lambda box, m, axis: -0.4 if box[1] < 100 else -0.9                   # noqa: E731
    gate = site("gate", 1, 5, 6, (45, 110, 70, 125))
    assert asked(monkeypatch, [], weak) == {}
    assert asked(monkeypatch, [gate], weak) == {1: (-0.4, True, False)}


def test_the_end_that_works_a_gate_is_not_asked(monkeypatch):
    good = lambda box, m, axis: 0.8 if box[1] < 100 else -0.9                    # noqa: E731
    assert asked(monkeypatch, [site("gate", 1, 5, 6, (45, 42, 70, 60))], good) == {}


def test_a_contact_at_a_transistor_is_not_asked(monkeypatch):
    good = lambda box, m, axis: 0.8 if box[1] < 100 else -0.9                    # noqa: E731
    contact = site("end", 1, 5, 5, (50, 42, 65, 60))
    assert asked(monkeypatch, [contact], good) == {1: (0.8, False, True)}
    assert asked(monkeypatch, [contact, site("gate", 9, 5, 6, (200, 42, 220, 60))], good) == {}


def facing(*, line=True, over=-1.0, shift=0, gate=False, turned=False, long=False):
    """Two contacts 46 px apart with one wire in between, so that only 8 px of the strip show before and behind it."""
    light, ml = np.full((300, 260), SURFACE, np.float32), np.zeros((300, 260), np.int32)
    rings = [(92, 66, 123, 108), (92 + shift, 154, 123 + shift, 280 if long else 196)]
    for x in (90, 124) if line else ():
        light[104:158, x:x + 2] = LINE
    for x0, y0, x1, y1 in rings:
        light[y0:y1, x0:x1] = RIM
        light[y0 + 4:y1 - 4, x0 + 4:x1 - 4] = 140
    boxes = [(100, 74, 115, 100), (100 + shift, 162, 115 + shift, 272 if long else 188)]
    for m, (x0, y0, x1, y1) in ((1, (100, 40, 115, 100)), (2, (100 + shift, 162, 115 + shift, 290)), (3, (0, 122, 260, 138))):
        light[y0:y1, x0:x1], ml[y0:y1, x0:x1] = METAL, m
    gates = [(95, 120, 120, 140)] if gate else []
    if turned:
        light, ml, boxes, gates = light.T, ml.T, *([(b[1], b[0], b[3], b[2]) for b in q] for q in (boxes, gates))
    lab = np.stack([light, np.full_like(light, 128), np.full_like(light, 128)], -1).astype(np.uint8)
    judge = lambda box, m, axis: over if m == 3 else 1.0     # noqa: E731
    return [q[:2] for q in under.face_to_face(lab, (ml > 0).astype(np.uint8), ml, [(boxes[0], 1), (boxes[1], 2)], gates, judge)]


@pytest.mark.parametrize("turned", (False, True))
def test_contacts_that_face_each_other_share_a_strip_if_its_lines_show_in_every_gap(turned):
    assert facing(turned=turned) == [(0, 1)]


@pytest.mark.parametrize("change", (dict(line=False), dict(over=0.5), dict(shift=12), dict(gate=True), dict(long=True)),
                         ids=("no lines", "a wire over thin oxide", "not opposite", "a gate in between", "a long source"))
def test_contacts_that_face_each_other_are_not_joined_otherwise(change):
    assert facing(**change) == []


def test_led_below_adds_the_strip_between_facing_contacts(monkeypatch):
    ml = np.zeros((400, 300), np.int32)
    ml[40:100, 50:65], ml[160:300, 50:65] = 1, 2
    monkeypatch.setattr(under, "passing", lambda *q: [])
    monkeypatch.setattr(under, "strips_below", lambda *q, **k: [])
    monkeypatch.setattr(under, "face_to_face", lambda lab, metal, ml, places, gates, judge: [
        (i, j, 12, 0.8, (48, 100, 67, 160)) for i, (b, m) in enumerate(places) for j, (o, z) in enumerate(places) if (m, z) == (1, 2) and abs(b[3] - 100) < 3 and abs(o[1] - 160) < 3])
    f = SimpleNamespace(metal=(ml > 0).astype(np.uint8), lab=None)
    gate = site("gate", 1, 5, 6, (45, 42, 70, 52))
    out = metalgate.led_below(f, None, ml, [gate], lambda box, m, axis: 0.8, set(), 12)
    assert [(q.metal, q.other, q.needed, q.share) for q in out] == [(1, ("m", 2), True, 0.8)]
