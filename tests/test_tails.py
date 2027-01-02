"""The contact at the tail of a gate, and bars that never leave one opening (tails.py)."""
from types import SimpleNamespace

import numpy as np
import pytest

from desiliconizer.extract import tails
from desiliconizer.extract.metalgate import INSIDE_BAR, Site, own_openings
from desiliconizer.extract.tails import PIECE, STEP


def wire(openings, *, length=200, more=()):
    """(metal, labels, score): a vertical wire from y = 40, and a model that knows the ``openings`` (from, to) along it."""
    ml = np.zeros((400, 200), np.int32)
    ml[40:40 + length, 80:100] = 1
    for x0, y0, x1, y1 in more:
        ml[y0:y1, x0:x1] = 1

    def pieces(bar, size, step):
        mid = bar.start + np.arange(0, len(bar.low) - size + 1, step) + size / 2
        return np.where([any(a <= c < b for a, b in openings) for c in mid], 0.6, -0.9)
    assert (PIECE, STEP) == (16, 4)
    return (ml > 0).astype(np.uint8), ml, SimpleNamespace(pieces=pieces)


GATE = {1: [((70, 120, 110, 160), 1)]}


def test_a_second_opening_at_the_end_is_the_contact():
    out, bars = tails.tails(*wire([(40, 66), (110, 240)]), GATE, set())
    assert bars == {} and len(out) == 1
    t = out[0]
    assert t.metal == 1 and abs(t.box[1] - 40) <= 2 and 55 <= t.box[3] <= 80 and t.box[3] < t.rest[3] <= 120 and t.between < -0.4 < t.score


@pytest.mark.parametrize("openings, fed", (([(40, 240)], set()), ([(110, 240)], set()), ([(40, 66), (110, 240)], {1})))
def test_no_tail_without_thick_oxide_an_opening_or_a_need(openings, fed):
    assert tails.tails(*wire(openings), GATE, fed)[0] == []


def test_a_wire_that_goes_on_has_no_end_there():
    assert tails.tails(*wire([(40, 66), (110, 240)], more=[(80, 15, 180, 41)]), GATE, set())[0] == []


def test_a_bar_that_never_leaves_its_opening_is_no_gate():
    args = wire([(0, 400)], length=90)
    assert set(tails.tails(*args, GATE, set())[1]) == {1}
    assert tails.tails(*wire([(0, 400)], length=90, more=[(100, 60, 190, 80)]), GATE, set())[1] == {}, "its metal leads on"


def site(box, kind="gate"):
    return Site(kind, 1, 5, 6, box, 1, (0, 0), (False, False), 0.9)


def test_sites_follow_what_the_openings_say():
    f = lambda q: SimpleNamespace(metal=q[0])                # noqa: E731
    args = wire([(0, 400)], length=90)
    sites, own = own_openings(f(args), args[1], [site((70, 60, 110, 100))], args[2], set())
    assert own == [] and [(s.kind, s.a, s.learned, s.rim) for s in sorted(sites, key=lambda s: s.a)] == [("cover", 5, True, INSIDE_BAR), ("cover", 6, True, INSIDE_BAR)]
    args = wire([(40, 66), (110, 240)])
    sites, own = own_openings(f(args), args[1], [site((70, 44, 110, 64)), site((70, 120, 110, 160))], args[2], set())
    assert len(own) == 1 and [s.box[1] for s in sites] == [120], "what was read as a gate at the tail is its contact"


def test_a_gate_on_another_branch_of_the_same_metal_stays():
    f = lambda q: SimpleNamespace(metal=q[0])                # noqa: E731
    args = wire([(40, 66), (110, 240)], more=[(100, 200, 180, 215)])
    beside = site((165, 70, 195, 100))                       # at the height of the tail, but far to its side
    sites, own = own_openings(f(args), args[1], [beside, site((70, 44, 110, 64)), site((70, 120, 110, 160))], args[2], set())
    assert len(own) == 1 and [s.box for s in sites] == [beside.box, (70, 120, 110, 160)]


def test_a_piece_of_metal_that_lies_in_one_opening_is_an_island():
    ml, oxide = np.zeros((100, 200), np.int32), np.zeros((100, 200), np.float32)
    ml[40:60, 20:40], ml[40:60, 80:100], ml[40:60, 140:160] = 1, 2, 3
    oxide[ml > 0] = -1.0
    oxide[58:60, 80:100] = 1.0                               # the second climbs onto thick oxide
    oxide[40:60, 140:160] = 0.0                              # below the third nothing is known
    assert tails.islands(ml, oxide) == {1}


@pytest.mark.parametrize("contact, kinds", ((False, ["cover", "cover"]), (True, ["cover", "gate"])))
def test_a_square_too_short_for_the_model_is_a_contact_unless_it_has_one(contact, kinds):
    args = wire([], length=18)
    sites = [Site("gate", 1, 5, 6, (78, 44, 102, 54), 1, (0, 0), (False, False), 0.9)]
    sites += [Site("cover", 1, 7, 7, (80, 40, 100, 44), 1, (0, 0), (False, False), 0.9, tip=True)] if contact else []
    oxide = np.where(args[1] > 0, -1.0, 0.0)
    out, own = own_openings(SimpleNamespace(metal=args[0]), args[1], sites, args[2], set(), oxide)
    assert own == [] and sorted(s.kind for s in out) == kinds
    assert [s.kind for s in own_openings(SimpleNamespace(metal=args[0]), args[1], sites[:1], args[2], set())[0]] == ["gate"], "without the oxide nothing is known"
