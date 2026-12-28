"""Scratches, wire ends and manual corrections."""
import cv2
import numpy as np
import pytest

from desiliconizer.extract import metalgate as mg
from desiliconizer.extract.connect import _vote_kind
from desiliconizer.pipeline import run
from desiliconizer.project import Annotations, Project
from desiliconizer.segmentation import metalgate as sm
from desiliconizer.verify import lvs

BED = 0.86                            # brightness of the bed of removed metal against field (real die: 157 / 182)


def exact(die, r):
    dev, fixed = lvs.from_design(r.design)
    return lvs.isomorphic(dev, die.transistors, fixed_a=fixed, fixed_b=lvs.RAILS) is not None


def bare_wire(die, length=70, pad=24, rest=100):
    """Place (x, y0, y1) where a wire runs over plain field, away from any strip.

    ``rest`` px stay on both sides: a shorter stub could not be told from a supply strap.
    """
    m, c = die.metal, die.classes
    for y in range(40, m.shape[0] - 40):
        if m[y - 1].any() or not m[y].any():
            continue
        y1 = y + int(np.argmin(m[y:, int(np.flatnonzero(m[y])[0])]))
        ok = (m[y + 1:y1 - 1].min(0) > 0) & (np.ptp(c[y - pad:y1 + pad], axis=0) == 0) & (m[y - pad:y - 3].max(0) == 0) & (m[y1 + 3:y1 + pad].max(0) == 0)
        run_ = np.convolve(ok, np.ones(length + 40), "valid")
        at = np.flatnonzero(run_ == length + 40)
        # a cut must matter: devices on both sides
        for x in at:
            if x > rest and m[y + 2, x - rest:x].all() and m[y + 2, x + length + 40:x + length + 40 + rest].all():
                return int(x) + 20, y, y1
    raise AssertionError("no such wire")


def scratch(die, length, trace):
    """Remove a piece of metal; with ``trace`` its outline stays, as on the real die."""
    x, y0, y1 = bare_wire(die, length)
    im = die.image.copy()
    bg = np.median(im[y0 - 20:y0 - 10, x:x + length].reshape(-1, 3), 0)
    im[y0 - 2:y1 + 2, x:x + length] = bg
    if trace:
        im[y0:y1, x:x + length] = bg * BED
        for y in (y0, y1 - 1):
            cv2.line(im, (x - 2, y), (x + length + 1, y), tuple(float(v) * 0.6 for v in bg), 3)
    return im


def analyse(folder, die, image, **kw):
    cv2.imwrite(str(folder / "die.png"), image)
    return run(Project(folder, "t", {"top": "die.png"}, annotations=Annotations(seeds=die.seeds, **kw)).save())


def test_scratched_wire_with_visible_outline_is_repaired(synth, tmp_path):
    die, _ = synth("shift")
    r = analyse(tmp_path, die, scratch(die, 70, True))
    assert r.repair_mask.any() and exact(die, r)


def test_missing_wire_without_trace_is_not_invented(synth, tmp_path):
    die, _ = synth("shift")
    r = analyse(tmp_path, die, scratch(die, 70, False))
    assert not r.repair_mask.any() and not exact(die, r)
    assert any(i.kind in ("undriven_net", "half_driven_net", "floating_gate") for i in r.design.issues)


def test_user_can_redraw_missing_metal(synth, tmp_path):
    die, _ = synth("shift")
    x, y0, y1 = bare_wire(die, 70)
    r = analyse(tmp_path, die, scratch(die, 70, False), metal=[dict(box=[x - 3, y0, x + 73, y1], op="add")])
    assert exact(die, r)


# -- wire ends ----------------------------------------------------------------------------

def wire(end=60, h=18, size=(60, 120)):
    """A horizontal wire that stops at column ``end``; returns metal, ridge, s, e."""
    m, r = np.zeros(size, np.uint8), np.zeros(size, np.uint8)
    m[20:20 + h, :end] = 1
    return m, r, 20, 20 + h - 1


def test_plain_end():
    m, r, s, e = wire()
    assert mg._tip(r, m, 0, s, e, 59, 1) == "end"


def test_bend():
    m, r, s, e = wire()
    m[38:, 45:60] = 1
    assert mg._tip(r, m, 0, s, e, 59, 1) == "bend"


def test_broken_wire():
    m, r, s, e = wire()
    r[s - 1:s + 2, 61:] = r[e - 1:e + 2, 61:] = 30
    assert mg._tip(r, m, 0, s, e, 59, 1) == "broken" and mg._goes_on(r, 0, s, e, 59, 1)


def test_end_flush_with_an_outline():
    m, r, s, e = wire()
    r[:, 62:65] = 30
    assert mg._tip(r, m, 0, s, e, 59, 1) == "flush"


def test_same_answers_for_vertical_wires():
    m, r, s, e = wire()
    r[:, 62:65] = 30
    assert mg._tip(r.T, m.T, 1, s, e, 59, 1) == "flush"


def test_contact_pad_must_reach_past_the_wire():
    t = np.zeros((60, 120), np.int32)
    t[5:55, 62:90] = 7
    assert mg._first_beyond(t, 0, 20, 37, 59, 1) == 7
    t[:] = 0
    t[21:37, 62:90] = 7                                      # as wide as the wire: bed of removed metal
    assert mg._first_beyond(t, 0, 20, 37, 59, 1) == 0


# -- votes among copies --------------------------------------------------------------------

def site(kind, conf):
    return mg.Site(kind, 1, 1, 2, (0, 0, 9, 9), 0, (0, 0), (False, False), conf, why="seen")


def test_clear_copies_settle_an_unclear_place():
    s = [site("cross", 0.55)] + [site("gate", 0.95) for _ in range(5)]
    assert _vote_kind(s, [[1, 2, 3, 4, 5]] + [[]] * 5) == 1
    assert s[0].kind == "gate" and s[0].why.startswith("rule:") and s[0].conf < 0.95


def test_few_or_split_copies_decide_nothing():
    s = [site("cross", 0.55)] + [site("gate", 0.95) for _ in range(3)] + [site("cross", 0.95) for _ in range(3)]
    assert _vote_kind(s, [[1, 2, 3]] + [[]] * 6) == 0 and _vote_kind(s, [[1, 2, 3, 4, 5, 6]] + [[]] * 6) == 0
    assert s[0].kind == "cross"


# -- labels ---------------------------------------------------------------------------------

def test_hint_snaps_to_the_nearest_region_or_fails():
    t = np.zeros((50, 50), np.int32)
    t[10:20, 10:20] = 3
    assert sm.tile_at(t, 15, 15) == 3 and sm.tile_at(t, 24, 15) == 3
    assert sm.tile_at(t, 40, 40) == 0 and sm.tile_at(t, -5, 900) == 0


def test_hint_overrules_the_image(synth, tmp_path):
    die, r = synth("gates")
    t = next(q for q in r.design.transistors if q.type == "pmos")
    x, y = next((int(px), int(py)) for py, px in np.argwhere((die.classes == 2) & (r.seg.tiles > 0))[::97])
    assert sm.CLASSES[r.seg.label[r.seg.tiles[y, x]]] == "PD" and t
    q = analyse(tmp_path, die, die.image, tiles=[dict(x=x, y=y, cls="ND")])
    assert sm.CLASSES[q.seg.label[q.seg.tiles[y, x]]] == "ND"


def test_hint_on_bare_metal_is_an_error(synth, tmp_path):
    die, _ = synth("gates")
    d = cv2.distanceTransform(die.metal, cv2.DIST_L2, 5)
    y, x = np.unravel_index(d.argmax(), d.shape)
    if d.max() <= 9:
        pytest.skip("no metal wide enough")
    with pytest.raises(ValueError, match="no region"):
        analyse(tmp_path, die, die.image, tiles=[dict(x=int(x), y=int(y), cls="ND")])


def test_drawn_outline_parts_a_strip(synth, tmp_path):
    """An edge that the photo hardly shows, stated by hand, ends the region there."""
    die, r = synth("shift")
    t, w = r.seg.tiles, 40
    for k in np.argsort(-r.seg.stats[:, 4]):                                    # a long strip with a bare piece
        x, y, dx, dy = map(int, r.seg.stats[k, :4])
        if k and dy < 80 and dx > 4 * dy:
            whole = (t[y + 5:y + dy - 5, x:x + dx] == k).all(0)
            at = np.flatnonzero(np.convolve(whole, np.ones(2 * w), "valid") == 2 * w)
            if len(at):
                break
    q, c = x + int(at[len(at) // 2]) + w, y + dy // 2
    line = [q, y - 4, q, y + dy + 4]
    a = analyse(tmp_path, die, die.image, outlines=[dict(line=line)])
    left, right = a.seg.tiles[c, q - 20], a.seg.tiles[c, q + 20]
    assert left and right and left != right
    assert Project.load(tmp_path).annotations.outlines == [dict(line=line)]


def test_doubt_lowers_device_confidence_only(synth):
    import copy
    _, r = synth("gates")
    seg, ts = copy.copy(r.seg), copy.deepcopy(r.design.transistors)
    before = [t.ev.conf for t in ts]
    seg.doubt = np.ones_like(seg.doubt)
    assert np.array_equal(seg.conf, r.seg.conf)              # the solver must not see it
    assert len(sm.doubtful_devices(seg, ts)) == len(ts)
    assert all(t.ev.conf < c and "doubtful" in t.ev.note for t, c in zip(ts, before))
