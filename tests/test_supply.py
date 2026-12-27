"""Supply lines are told by their contact windows, and what they cross is no transistor."""
import cv2
import numpy as np
import pytest

from desiliconizer.extract.metalgate import Site
from desiliconizer.extract.supply import reread, runs_on
from desiliconizer.segmentation.classes import ND, NF, PF
from desiliconizer.segmentation.contacts import long_windows
from desiliconizer.segmentation.supply import body_evidence, find_supplies

TOP, END = 100, 130                     # the line


def line(windows=(), tunnels=(), straight=()):
    """A broad horizontal line; returns (metal, outlines). Windows bulge, tunnels go on beside the metal."""
    metal, ridge = np.zeros((240, 1200), np.uint8), np.zeros((240, 1200), np.uint8)
    metal[TOP:END] = 1
    ridge[[TOP - 2, END + 1]] = 40
    y = np.arange(TOP + 1, END - 1)
    bow = np.round(3 * (1 - ((y - 114.5) / 14) ** 2)).astype(int)
    for a, b in windows:
        for x in (a - bow, b + bow):
            for k in (-1, 0, 1):
                ridge[y, x + k] = 20 if k == 0 else 10
    for x in tunnels:
        ridge[40:200, x - 1:x + 2] = 20
    for x in straight:
        ridge[y, x] = 20
    return metal, ridge


def test_windows_are_found_in_both_directions():
    metal, ridge = line(windows=[(200, 300), (340, 500)])
    got = [tuple(q) for q in long_windows(metal, ridge)]
    assert [q[4] for q in got] == [0, 0]
    assert all(abs(q[0] - a) <= 5 and abs(q[2] - b) <= 5 for q, (a, b) in zip(got, [(200, 300), (340, 500)]))
    turned = long_windows(np.ascontiguousarray(metal.T), np.ascontiguousarray(ridge.T))
    assert [(q[1], q[0], q[3], q[2], 0) for q in turned] == got


@pytest.mark.parametrize("kw", [dict(tunnels=[200, 240, 300, 340]), dict(straight=[200, 300])])
def test_outlines_below_the_line_are_no_windows(kw):
    assert len(long_windows(*line(**kw))) == 0


def surroundings(above, below=None):
    tiles = np.zeros((240, 1200), np.int32)
    tiles[:TOP - 4], tiles[END + 4:] = 1, 2
    return tiles, np.array([0, above, above if below is None else below])


def test_the_body_names_the_line():
    metal, ridge = line(windows=[(100, 200), (300, 400), (500, 600)])
    w, ml = long_windows(metal, ridge), metal.astype(int)
    tiles, lab = surroundings(PF)
    s = find_supplies(w, tiles, lab, ml)
    assert s[1].ground and s[1].windows == 3 and "p-well" in s[1].note
    assert not find_supplies(w, *surroundings(NF), ml)[1].ground
    assert not find_supplies(w[:2], tiles, lab, ml)                 # two windows are not enough
    assert not find_supplies(w, *surroundings(ND), ml)              # they may as well feed a source
    assert {(t, g) for t, g, _ in body_evidence(s, w, tiles, ml)} == {(1, True), (2, True)}


def gate(x, metal=1):
    return Site("gate", metal, 1, 2, (x, TOP - 2, x + 40, END + 2), 0, (0, 0), (False, False), 0.8, why="seam")


def test_a_supply_line_makes_no_transistor_but_a_rom_tab_does():
    metal, ridge = line(windows=[(100, 200), (300, 400), (500, 600)])
    metal[:, 800:] = 0
    metal[TOP:END, 900:950] = 1                                     # a tab: ends right beside the channel
    ml = cv2.connectedComponents(metal)[1]
    ml[ml > 0] = 1                                                  # the tab belongs to the same line
    w = long_windows(metal, ridge)
    tiles, lab = surroundings(PF)
    s = find_supplies(w, tiles, lab, ml)
    lab = np.array([0, ND, ND])
    crossing, contact, tab, other = gate(700), gate(120), gate(905), gate(700, metal=7)
    assert runs_on(metal, crossing) == 2 and runs_on(metal, tab) == 0
    left = reread([crossing, contact, tab, other], s, w, lab, ml, metal, ridge)
    assert contact not in left                                      # the metal touches the silicon there
    assert (crossing.kind, crossing.plain) == ("cross", True) and "never conduct" in crossing.why
    assert tab.kind == "gate" and other.kind == "gate"


def test_a_window_that_begins_inside_a_gate_does_not_remove_it():
    metal, ridge = line(windows=[(100, 200), (300, 400), (500, 600)])
    metal[:, 800:] = 0
    metal[TOP:END, 900:950] = 1
    ml = (metal > 0).astype(int)
    w = long_windows(metal, ridge)
    s = find_supplies(w, *surroundings(PF), ml)
    lab = np.array([0, ND, ND])
    rim, whole = (925, 102, 1000, 128, 0), (900, 102, 950, 128, 0)  # rim of the thin oxide; a real contact
    assert reread([gate(905)], s, [*w, rim], lab, ml, metal, ridge)[0].kind == "gate"
    assert reread([gate(905)], s, [*w, whole], lab, ml, metal, ridge) == []
