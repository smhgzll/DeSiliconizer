"""Contacts that a wire only passes, and strips of which little is in sight between a gate and a contact."""
from types import SimpleNamespace

import numpy as np
import pytest

from desiliconizer.extract import metalgate, skin, under
from desiliconizer.segmentation import channels
from desiliconizer.segmentation import metalgate as metalgate_regions
from desiliconizer.segmentation.metalgate import ND, NF
from desiliconizer.segmentation.tiles import slits_between_metal, with_boxes


class Told:
    """In the place of the model of rims.py: 1 where metal lies in one of the openings, given as places along the wire, else -1."""

    def __init__(self, *openings):
        self.openings = openings

    def pieces(self, bar, length, step):
        at = bar.start + np.arange(0, len(bar.low) - length + 1, step) + length / 2
        return np.where(np.any([(at >= a) & (at < b) for a, b in self.openings], 0), 1.0, -1.0)


def wire(turned=False, branch=False):
    ml = np.zeros((90, 300), np.int32)
    ml[40:54, 10:290] = 7
    if branch:
        ml[54:90, 140:154] = 7
    return ml.T.copy() if turned else ml


@pytest.mark.parametrize("turned", (False, True))
def test_a_wire_that_passes_a_contact_has_an_opening_on_the_way(turned):
    ml = wire(turned)
    (box, m, axis, score), = under.passing((ml > 0).astype(np.uint8), ml, Told((130, 160)))
    box = (box[1], box[0], box[3], box[2]) if turned else box
    assert m == 7 and axis == int(turned) and score == 1.0
    assert abs(box[0] - 130) <= 6 and abs(box[2] - 160) <= 6 and box[1] == 40 and box[3] == 54


@pytest.mark.parametrize("opening", ((10, 40), (260, 290), (60, 200), (140, 146)))
def test_an_end_a_long_opening_and_a_speck_are_no_contact_on_the_way(opening):
    ml = wire()
    assert not under.passing((ml > 0).astype(np.uint8), ml, Told(opening))


def test_nothing_is_told_where_the_wire_branches():
    ml = wire(branch=True)
    assert not under.passing((ml > 0).astype(np.uint8), ml, Told((130, 160)))
    assert len(under.passing((ml > 0).astype(np.uint8), ml, Told((60, 90)))) == 1


def gate_and_contact(gap=14):
    """A gate, and to its right a contact; between them a strip that shows on a slit of 3 px only."""
    metal, seen = np.zeros((120, 160), np.uint8), np.zeros((120, 160), bool)
    metal[20:100, 40:60] = 1
    metal[50:70, 60 + gap + 3:75 + gap + 3] = 1
    seen[48:72, 60 + gap // 2:63 + gap // 2] = True
    return metal, seen


@pytest.mark.parametrize("turned", (False, True))
def test_a_slit_between_two_pieces_of_metal_becomes_a_region(turned):
    metal, seen = gate_and_contact()
    metal, seen = (metal.T, seen.T) if turned else (metal, seen)
    box, = slits_between_metal(seen, metal, np.zeros_like(seen))
    assert box == ((48, 66, 24, 5) if turned else (66, 48, 5, 24))
    assert not slits_between_metal(seen, metal, seen)                      # known already


def test_a_slit_beside_one_piece_of_metal_is_only_its_edge():
    metal, seen = gate_and_contact()
    metal[:, 70:] = 0
    assert not slits_between_metal(seen, metal, np.zeros_like(seen))
    metal, seen = gate_and_contact(gap=40)                   # too far from both
    assert not slits_between_metal(seen, metal, np.zeros_like(seen))


def test_regions_found_in_slits_come_after_the_others():
    metal, _ = gate_and_contact()
    tiles = np.zeros(metal.shape, np.int32)
    tiles[104:118, 10:150], tiles[48:52, 66:68] = 1, 2
    st, links = np.array([[0, 0, 0, 0, 0], [10, 104, 140, 14, 1960], [66, 48, 2, 4, 8]]), np.array([-1, 5, -3])
    t, s, li = with_boxes(tiles, st, links, metal, [(66, 48, 5, 24)])
    assert len(s) == len(li) == 4 and li.tolist() == [-1, 5, -3, -4] and s[3].tolist() == [66, 48, 5, 24, 5 * 24 - 8]
    assert (t == 3).sum() == s[3, 4] and (t[tiles > 0] == tiles[tiles > 0]).all() and not tiles[60, 68]


@pytest.mark.parametrize("turned", (False, True))
def test_a_slit_counts_only_between_a_gate_and_a_contact(turned):
    def asked(*stretches):
        turn = (lambda b: (b[1], b[0], b[3], b[2])) if turned else lambda b: b
        x, y, w, h = 66, 48, 5, 24
        box = (y, x, h, w) if turned else (x, y, w, h)
        return channels.between_gate_and_contact([box], [(turn(b), int(turned) ^ 1) for b in stretches], (18, 30), (200, 200))
    gate, contact, other = (40, 20, 60, 100), (78, 46, 92, 74), (78, 20, 98, 100)
    assert len(asked(gate, contact)) == 1
    assert not asked(gate) and not asked(contact) and not asked(gate, other)
    assert not asked((40, 74, 60, 154), contact)             # the slit lies behind the end of the gate


def strip_between(thick=-0.9, wide=14):
    tiles = np.zeros((120, 200), np.int32)
    tiles[45:75, 66:74] = 1                                  # between the gate at 40..60 and the contact at 80..94
    tiles[45:75, 100:108] = 2                                # behind the contact, no gate there
    stretches = [((40, 20, 60, 100), 1), ((80, 50, 80 + wide, 70), 1)]
    return stretches, tiles, np.array([1.0, thick, -0.9])


def test_what_lies_between_a_contact_and_a_gate_is_source_or_drain():
    q, tiles, thick = strip_between()
    assert channels.next_to_contacts(q, (18, 30), tiles, thick) == {1}
    q = [((b[1], b[0], b[3], b[2]), 1 - axis) for b, axis in q]
    assert channels.next_to_contacts(q, (18, 30), tiles.T, thick) == {1}


def test_not_below_thick_oxide_and_not_between_two_gates():
    q, tiles, thick = strip_between(thick=0.8)
    assert not channels.next_to_contacts(q, (18, 30), tiles, thick)
    q, tiles, thick = strip_between(wide=22)                 # as wide as a gate
    assert not channels.next_to_contacts(q, (18, 30), tiles, thick)


@pytest.mark.parametrize("above, contact", ((0, False), (14, True)))
def test_oxide_beside_the_end_of_a_gate_does_not_make_it_a_contact(above, contact):
    ml, tiles = np.zeros((160, 120), np.int32), np.zeros((160, 120), np.int32)
    ml[40:140, 50:72] = 3
    opened = np.where(ml > 0, 1.0, 0.0)
    opened[40:80] = np.where(ml[40:80] > 0, -1.0, 0.0)
    tiles[40 - above:66, 44:48] = 1                          # a sliver of thin oxide along the metal, or a strip that goes on past its end
    if above:
        tiles[40 - above:36, 44:78] = 1
    found = skin.capped(opened, np.array([1.0, -1.0]), tiles, np.array([NF, ND]), ml, (12, 100))
    assert bool(found) == contact


def test_a_contact_on_the_way_is_where_a_strip_may_begin(monkeypatch):
    from desiliconizer.extract import metalgate
    ml = wire()
    asked = []
    monkeypatch.setattr(under, "strips_below", lambda f, seg, ml, ends, *q, **k: asked.extend(ends) or [])

    class Judge(Told):
        def __call__(self, box, m, axis):
            return -1.0
    f = SimpleNamespace(metal=(ml > 0).astype(np.uint8), lab=None)
    metalgate.led_below(f, None, ml, [], Judge((130, 160)), set(), 20)
    assert len(asked) == 1 and asked[0][1] == 7 and asked[0][3] is False


def test_a_bar_with_a_strip_to_another_wire_is_not_tied_to_the_body():
    ties = [(7, 1, 0.95), (7, 2, 0.95), (8, 3, 0.95), (9, 4, 0.95)]
    below = [under.Below(3, ("m", 7), (0, 0), 0.2, 28, 1.0, False), under.Below(8, ("m", 9), (0, 0), 0.5, 28, 1.0, False),
             under.Below(8, ("d", 5), (0, 0), 0.5, 28, 1.0, False)]
    assert metalgate.alone(ties, below) == [(8, 3, 0.95), (9, 4, 0.95)]      # two bars may share the body
    assert metalgate.alone(ties, None) == ties


def test_where_colours_tell_a_place_beside_a_contact_does_not_overrule_them(monkeypatch):
    f, tiles, thick = SimpleNamespace(metal=np.zeros((4, 4), np.uint8)), np.array([[0, 1, 2, 3]]), np.array([1, -1, -1, -1.0])
    monkeypatch.setattr(metalgate_regions.wells, "gate_widths", lambda w: (20, 60))
    monkeypatch.setattr(metalgate_regions.channels, "widths_over_thin_oxide", lambda *a: None)
    monkeypatch.setattr(metalgate_regions.channels, "open_stretches", lambda *a, **k: [])
    monkeypatch.setattr(metalgate_regions.channels, "beside_gates", lambda *a: {1})
    monkeypatch.setattr(metalgate_regions.channels, "next_to_contacts", lambda *a: {2, 3})
    assert metalgate_regions._sources_and_drains(f, tiles, None, thick, True) == {1, 2, 3}
    assert metalgate_regions._sources_and_drains(f, tiles, None, thick) == {1}
