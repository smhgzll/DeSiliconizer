"""What dark lines across a wire tell about the opening below it, and which regions cannot be diffusion."""
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from desiliconizer.extract import rims, steps
from desiliconizer.extract.metalgate import THIN_BELOW, Site, _kind_of_row, field_by_tails, field_goes_on, rim_windows, too_thick
from desiliconizer.segmentation.metalgate import ND, NF, PD, PF

PAST = 30                                                    # px that the opening of a gate goes on past the strip in these pictures


def wires(kinds, *, length=60, pitch=60, rows=6):
    """Vertical wires over strips; 'gate': lines PAST px behind the strip, 'contact': lines at its ends, 'plain': none. (lab, labels, places by kind)"""
    lab = np.full((rows * 160 + 40, pitch * len(kinds) + 40, 3), (120, 128, 128), np.uint8)
    ml, places = np.zeros(lab.shape[:2], np.int32), {k: [] for k in ("gate", "contact", "plain")}
    for i, kind in enumerate(kinds):
        x = 30 + pitch * i
        lab[:, x:x + 16], ml[:, x:x + 16] = (220, 128, 128), i + 1
        for r in range(rows):
            y = 60 + 160 * r
            for e in {"gate": (y - PAST, y + length + PAST), "contact": (y, y + length), "plain": ()}[kind]:
                lab[e - 1:e + 2, x:x + 16] = (60, 128, 128)
            places[kind].append(((x, y, x + 16, y + length), i + 1, 1))
    return lab, ml, places


def test_measures_how_far_the_opening_goes_on_past_the_strip():
    lab, ml, p = wires(["gate", "contact"])
    lines = steps.Lines(lab, ml)
    assert np.allclose(lines.reach(*p["gate"][2]), PAST, atol=2) and np.allclose(lines.reach(*p["contact"][2]), 0, atol=2)


def test_a_pit_in_the_metal_is_no_line():
    lab, ml, p = wires(["plain"])
    cv2.circle(lab, (38, 400), 4, (40, 128, 128), -1)
    assert all(not got for _, _, _, got in steps.Lines(lab, ml).found[1, 1])


def test_gates_and_contacts_of_the_same_photograph_teach_the_distances():
    lab, ml, p = wires(["gate", "contact"] * 5)
    learned = steps.learn(steps.Lines(lab, ml), p["gate"][::2] + p["gate"][1:20:2], p["contact"])
    assert abs(learned.drawn - PAST) <= 2
    assert learned(*p["gate"][-1])[0] > 3 and learned(*p["contact"][-1])[0] < 0
    assert learned.as_drawn(*p["gate"][-1]) is not None and learned.as_drawn(*p["contact"][-1]) is None


def test_nothing_is_learned_from_few_places_or_where_the_two_look_alike():
    lab, ml, p = wires(["gate", "contact"] * 5)
    lines = steps.Lines(lab, ml)
    assert steps.learn(lines, p["gate"][:10], p["contact"]) is None
    assert steps.learn(lines, p["contact"][::2] + p["contact"][1:20:2], p["contact"]) is None


@pytest.mark.parametrize("crossing,tells", [("plain", True), ("contact", False)])
def test_lines_at_both_ends_tell_a_contact_only_where_crossings_do_not_have_them(crossing, tells):
    lab, ml, p = wires(["contact", "contact", "contact", "plain", "plain", "plain"])
    assert steps.ends_tell(steps.Lines(lab, ml), p["contact"], p[crossing]) is tells


def regions(shape, boxes):
    """A segmentation of rectangles: [(x0, y0, x1, y1, class)], numbered from 1."""
    tiles, lab, stats = np.zeros(shape, np.int32), [NF], [(0, 0, 0, 0, 0)]
    for i, (x0, y0, x1, y1, c) in enumerate(boxes, 1):
        tiles[y0:y1, x0:x1] = i
        lab.append(c)
        stats.append((x0, y0, x1 - x0, y1 - y0, (x1 - x0) * (y1 - y0)))
    return SimpleNamespace(tiles=tiles, label=np.array(lab), stats=np.array(stats))


def site(kind, box, a, b, why=""):
    return Site(kind, 1, a, b, box, 1, (0, 0), (False, False), 0.9, why=why)


class Drawn:
    """Every gate goes on PAST px past the box that is asked for, if that is the whole strip from 100 to 200."""
    def as_drawn(self, box, m, axis):
        return (PAST, PAST) if (box[1], box[3]) == (100, 200) else None


def beside_a_gate(strip, tail, *, cut=False):
    """A wire at x 40 to 56 with strips on both sides, and regions of class ``tail`` below them, past the end of the strip"""
    seg = regions((300, 120), [(20, 100, 38, 200, strip), (58, 100, 76, 200, strip), (20, 204, 38, 260, tail), (58, 204, 76, 260, tail)])
    return seg, [site("gate", (38, 100, 58, 150 if cut else 200), 1, 2)]


@pytest.mark.parametrize("strip,field", [(ND, PF), (PD, NF)])
def test_beside_the_tail_of_a_gate_lies_field(strip, field):
    seg, sites = beside_a_gate(strip, ND)
    assert {(t, c) for t, c, _ in field_by_tails(seg, None, sites, Drawn())} == {(3, field), (4, field)}


def test_the_whole_strip_counts_where_the_gate_is_seen_in_part():
    seg, sites = beside_a_gate(ND, ND, cut=True)
    assert {t for t, _, _ in field_by_tails(seg, None, sites, Drawn())} == {3, 4}


def test_p_diffusion_may_reach_past_the_opening():
    seg, sites = beside_a_gate(PD, PD)
    assert field_by_tails(seg, None, sites, Drawn()) == []


def test_field_goes_on_below_a_plain_crossing_but_not_where_the_oxide_is_thin():
    lab = np.array([NF, ND, ND, ND, PD])
    sites = [site("cross", (0, 0, 9, 9), 1, 2, "13 px of metal: a wire"), site("cross", (0, 0, 9, 9), 2, 3, f"16 px {THIN_BELOW}: a contact"),
             site("cross", (0, 0, 9, 9), 2, 4, "13 px of metal: a wire")]
    assert [(t, c) for t, c, _ in field_goes_on(sites, lab, [(1, PF, "")])] == [(2, PF)]


def test_what_is_far_thicker_than_a_wire_is_no_diffusion():
    seg = regions((400, 400), [(10, 10, 110, 200, PD), (130, 10, 160, 300, PD), (170, 10, 200, 300, PD), (210, 10, 390, 60, ND)])
    found = too_thick(seg, 14)
    assert [(t, c) for t, c, _ in found] == [(1, NF), (4, NF)]                             # 100 and 50 px thick; the strips of 30 px stay
    assert too_thick(seg, 0) == []


def test_a_broad_drain_has_gates_on_both_sides():
    seg = regions((400, 400), [(20, 100, 40, 200, ND), (60, 100, 110, 200, ND), (130, 100, 150, 200, ND)])
    gates = [site("gate", (40, 100, 60, 200), 1, 2), site("gate", (110, 100, 130, 150), 2, 3)]
    assert [t for t, _, _ in too_thick(seg, 14, gates[:1])] == [2]                         # a gate on one side only: the field beside a row
    assert too_thick(seg, 14, gates) == []
    assert [t for t, _, _ in too_thick(seg, 8, gates)] == [2]                              # nothing is that thick


def test_the_kind_of_diffusion_comes_from_the_row():
    seg = regions((200, 300), [(10, 50, 30, 150, ND), (50, 50, 70, 150, PF), (90, 50, 110, 150, ND), (130, 50, 150, 150, ND), (50, 170, 70, 190, PD)])
    assert _kind_of_row(seg.stats, seg.label, 2, 1) == ND


def test_a_short_window_at_the_rim_of_an_opening_belongs_to_another_region():
    thick = np.array([0, 0.8, -0.5])
    sites = [site("cover", (0, 0, 14, 10), 1, 1), site("cover", (0, 0, 14, 10), 2, 2), site("cover", (0, 0, 14, 60), 1, 1)]
    assert [s is sites[0] for s in rim_windows(sites, thick)] == [True]


def test_pieces_of_a_wire_score_as_places_do():
    from test_rims import die
    lab, ml, open_, closed = die(24)
    metal = (ml > 0).astype(np.uint8)
    score = rims.learn(lab, metal, ml, np.zeros(ml.shape, np.float32), open_[1::2] + open_[::4], closed[1::2] + closed[::4])
    found = rims.led_along(score, metal, ml)
    hit = lambda b, m: any(m == q[0] and q[1][1] < b[3] and b[1] < q[1][3] for q in found)       # noqa: E731
    assert np.mean([hit(b, m) for b, m, _ in open_]) > 0.9 and not any(hit(b, m) for b, m, _ in closed)


def row(middle, wide):
    """A row of n+ strips from y 100 to 200; the wire at x 100 has regions of class ``middle`` on both sides. ``wide``: px of that wire"""
    seg = regions((300, 260), [(20, 100, 40, 200, ND), (60, 100, 90, 200, ND), (96, 100, 98, 200, ND)][:2] +
                  [(100 - 24, 100, 97, 200, middle), (100 + wide + 3, 100, 100 + wide + 24, 200, middle), (170, 100, 190, 200, ND), (210, 100, 230, 200, ND)])
    metal = np.zeros((300, 260), np.uint8)
    metal[20:280, 100:100 + wide] = 1
    return SimpleNamespace(metal=metal), seg, metal.astype(np.int32)


def told(middle, wide, *, ends=False, gate=0.0, looks=1.0):
    from desiliconizer.extract.metalgate import told_by_lines
    f, seg, ml = row(middle, wide)
    as_gate = lambda box, m, axis: (gate, PAST, PAST)        # noqa: E731
    return told_by_lines(f, seg, ml, [], SimpleNamespace(at_ends=lambda *q: ends), as_gate, lambda *q: looks, {ND}, lambda s: s.box[2] - s.box[0], (18, 40))


def test_field_beside_the_lines_of_a_gate_is_source_and_drain():
    strips, contacts = told(PF, 24, gate=5.0)
    assert {(t, c) for t, c, _ in strips} == {(3, ND), (4, ND)} and not contacts
    assert told(PF, 24, gate=0.0) == ([], [])


def test_field_beside_the_lines_of_a_contact_is_a_strip():
    assert {(t, c) for t, c, _ in told(PF, 12, ends=True)[0]} == {(3, ND), (4, ND)}
    assert told(PF, 12, ends=False) == ([], []) and told(PF, 12, ends=True, looks=-0.9) == ([], [])


def test_a_strip_read_right_gets_the_contact_that_its_lines_show():
    strips, contacts = told(ND, 12, ends=True)
    assert not strips and {s.a for s in contacts} == {3, 4} and all(s.learned and s.lined and s.kind == "cover" for s in contacts)
