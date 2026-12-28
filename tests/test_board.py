"""A board of single transistors has to do what the chip does, and its tracks have to join what belongs together."""
import csv
import io
import json
import random
import re
import shutil
import subprocess
from dataclasses import replace

import pytest

from conftest import need
from desiliconizer import board
from desiliconizer.backends import chipsim
from desiliconizer.board import layout, page, pcb, spice
from desiliconizer.board.discrete import HALF, Board, as_design, diodes, discrete
from desiliconizer.board.footprints import foot
from desiliconizer.board.support import support
from desiliconizer.ir.model import Design, Evidence, Net, Transistor
from desiliconizer.synthdie import circuits
from desiliconizer.verify import fast
from desiliconizer.verify.emulate import SwitchSim
from helpers import design
from test_fastsim import soup

EV = Evidence("image", 1)
needs_compiler = pytest.mark.skipif(fast.compiler() is None, reason="no C++ compiler")
needs_kicad = pytest.mark.skipif(shutil.which("kicad-cli") is None, reason="kicad-cli is not installed")


def chip(*devices, nets=8):
    """(type, gate, source, drain[, w, l]) with 0 for ground and 1 for the supply."""
    d = Design("small", [Net(0, "gnd", "ground"), Net(1, "vdd", "power"), *(Net(i, f"n{i}") for i in range(2, nets))])
    for i, (kind, g, s, q, *size) in enumerate(devices):
        w, l = size or (20, 20)
        d.transistors.append(Transistor(i, kind, g, s, q, w, l, (100 * i, 0, 100 * i + 20, 20), EV))
    return d


INVERTER = (("nmos", 2, 0, 3), ("pmos", 2, 1, 3))
FILL = (("nmos", 3, 0, 4), ("pmos", 3, 1, 4), ("nmos", 4, 0, 5), ("pmos", 4, 1, 5))


def test_an_inverter_becomes_two_transistors_with_the_source_at_the_rail():
    b = discrete(chip(*INVERTER), outside=(2, 3))
    assert [(p.kind, p.pins) for p in b.parts] == [("nmos", {"G": 2, "S": 0, "D": 3}), ("pmos", {"G": 2, "S": 1, "D": 3})]
    assert [p.origin for p in b.parts] == [(0,), (1,)]


def test_a_weak_transistor_gets_a_resistor_and_one_that_always_conducts_is_one():
    b = discrete(chip(*INVERTER, *FILL, ("pmos", 5, 1, 2, 5, 100), ("nmos", 1, 0, 6, 5, 100), ("nmos", 6, 0, 7), ("pmos", 6, 1, 7)), outside=(7,))
    r = [p for p in b.parts if p.kind == "R"]
    assert [p.origin for p in r] == [(6,), (7,)]
    behind = next(p for p in b.parts if p.kind == "pmos" and 6 in p.origin)
    assert behind.pins["D"] == r[0].pins["2"] and r[0].pins["1"] == 2
    assert not [p for p in b.parts if p.kind == "nmos" and 7 in p.origin]


def test_a_strong_transistor_becomes_several():
    b = discrete(chip(*INVERTER, *FILL, ("nmos", 5, 0, 6, 80, 20), ("pmos", 5, 1, 6, 80, 20)), outside=(2, 6))
    assert b.count() == {"nmos": 3 + 4, "pmos": 3 + 4}


def test_a_switch_between_two_signals_is_two_transistors_back_to_back():
    b = discrete(chip(*INVERTER, *FILL, ("nmos", 2, 3, 6), ("pmos", 4, 3, 6), ("nmos", 6, 0, 7), ("pmos", 6, 1, 7)), outside=(2, 7))
    halves = [p for p in b.parts if p.note == HALF]
    assert len(halves) == 4
    for kind in ("nmos", "pmos"):
        one, two = (p for p in halves if p.kind == kind)
        assert one.pins["S"] == two.pins["S"] and one.pins["D"] != two.pins["D"] and one.pins["G"] == two.pins["G"]
    assert not diodes(b)                           # no diode joins two signals
    assert [p.origin for p in b.parts if p.kind == "R"] == [(6, 7)]       # it keeps data back while the clock changes


def test_a_channel_that_leads_nowhere_is_left_out_and_reported():
    b = discrete(chip(*INVERTER, ("nmos", 3, 0, 6), ("nmos", 0, 0, 3), ("nmos", 2, 3, 3)), outside=(2, 3))
    assert {k: v for k, v in b.left_out.items()} == {"one end leads nowhere": [2], "never conducts": [3], "both ends on the same net": [4]}
    assert len(b.parts) == 2


@needs_compiler
@pytest.mark.parametrize("seed", range(30))
def test_the_compiled_simulator_measures_the_same_times(seed):
    d, script, nets = soup(seed)
    pairs = [(a, z) for a in nets for z in nets if a < z][::7]
    assert fast.measure(d, script, pairs) == fast.measure(d, script, pairs, compiled=False)


def small(name="counter", **k):
    """(design, clock net, board) of a known circuit."""
    d, _ = design(circuits.ALL[name](**k))
    driven = {n for t in d.transistors for n in (t.source, t.drain)}
    free = sorted({t.gate for t in d.transistors} - driven - {d.vdd, d.gnd})
    clock = next(n.id for n in d.nets if n.name in ("clk", "ck", "clock", "CK", "CLK") and n.id in free) if len(free) > 1 else free[0]
    said = {"clock": clock, "hz": 10_000.0, "pulse": None}
    return d, clock, board.build(d, said, outside=[n for n in free if n != clock])


@needs_compiler
@pytest.mark.parametrize("name", ["counter", "reset_counter"])
@pytest.mark.parametrize("spread", [0.0, 0.3])
def test_the_board_counts_like_the_chip(name, spread):
    d, clock, b = small(name)
    read = sorted({t.gate for t in d.transistors} - {d.vdd, d.gnd})
    others = [n for n in read if n != clock and n not in {q for t in d.transistors for q in (t.source, t.drain)}]
    script = [("set", clock, 0), *(("set", n, 1) for n in others), ("clock", clock, 6), *(("set", n, 0) for n in others), ("clock", clock, 80)]
    chip_, ours = fast.trace(d, script, read), fast.trace(as_design(board.bare(b), spread, 1), script, read)

    def late(v):                                   # both have settled into counting by then
        return [q for q in v if q[0] > 40]
    counted = 0
    for n in read:
        assert late(chip_[n]) == late(ours[n]) or [e for e, _ in late(chip_[n])] == [e for e, _ in late(ours[n])], n
        counted += len(late(ours[n])) > 0
    assert counted > 4


@pytest.fixture(scope="module")
def drawn():
    if fast.compiler() is None:
        pytest.skip("no C++ compiler")
    d, _, b = small("counter")
    b = support(b, clock=None)                     # a second supply connector, so that several parts are fixed
    w = max(t.bbox[2] for t in d.transistors)
    h = max(t.bbox[3] for t in d.transistors)
    blocks = [{"name": "Left half", "boxes": [[0, 0, w / 2, h]]}, {"name": "Right half", "boxes": [[w / 2, 0, w, h]]}]
    return layout.route(layout.place(b, blocks=blocks if w > 1 else ()))


def test_every_part_has_a_place_of_its_own(drawn):
    b = drawn.board
    assert sorted(p.part.ref for p in drawn.placed) == sorted(p.ref for p in b.parts)
    yards = [p.box(*p.foot.yard) for p in drawn.placed]
    for i, a in enumerate(yards):
        assert 0 < a[0] and 0 < a[1] and a[2] < drawn.width and a[3] < drawn.height
        for z in yards[i + 1:]:
            assert a[2] <= z[0] + 1e-6 or z[2] <= a[0] + 1e-6 or a[3] <= z[1] + 1e-6 or z[3] <= a[1] + 1e-6


def test_the_tracks_join_every_net_and_keep_their_distance(drawn):
    assert drawn.unrouted == []
    assert layout.faults(drawn) == ([], [])


def test_the_check_of_the_drawing_finds_faults(drawn):
    signal = next(i for i, t in enumerate(drawn.tracks) if t[0] not in (drawn.board.vdd, drawn.board.gnd))
    cut = replace(drawn, tracks=drawn.tracks[:signal] + drawn.tracks[signal + 1:])
    assert layout.faults(cut)[1] == [drawn.tracks[signal][0]]
    a, z = (next(p for p in drawn.placed if p.part.kind == k) for k in ("nmos", "pmos"))
    (na, _, *ra), (nz, _, *rz) = next(a.pads()), next(q for q in z.pads() if q[0] != next(a.pads())[0])
    short = replace(drawn, tracks=[*drawn.tracks, (na, 0, ra[0], ra[1], rz[0], rz[1])])
    assert tuple(sorted((na, nz))) in layout.faults(short)[0]


@needs_compiler
def test_blocks_get_rectangles_that_lie_as_on_the_die():
    rnd, b = random.Random(4), Board("three", 1, 0, names={i: f"n{i}" for i in range(12)})
    spots = {"North west": (0, 0, 900, 900), "North east": (1000, 0, 2000, 900), "South": (0, 1000, 2000, 2000)}
    home = {}
    for i in range(150):
        name = rnd.choice(["North west", "North east", "South", "South"])
        x0, y0, x1, y1 = spots[name]
        g, n = rnd.sample(range(2, 12), 2)
        home[b.add("nmos", "2N7002", {"G": g, "S": 0, "D": n}, (rnd.uniform(x0, x1), rnd.uniform(y0, y1)), (i,)).ref] = name
    q = layout.place(b, blocks=[{"name": n, "boxes": [r]} for n, r in spots.items()], moves=20_000)
    box = {s[0]: s[2:] for s in q.signs}
    assert box["North west"][2] <= box["North east"][0] and box["South"][1] >= max(box["North west"][3], box["North east"][3])
    for p in q.placed:                             # every part stays in the rectangle of its block
        x0, y0, x1, y1 = box[home[p.part.ref]]
        assert x0 < p.x < x1 and y0 < p.y < y1


def test_the_parts_list_counts_every_part(drawn):
    rows = list(csv.DictReader(io.StringIO(pcb.parts_list(drawn.board, {p.part.ref: p.foot for p in drawn.placed}))))
    refs = [r for q in rows for r in q["References"].split()]
    assert sorted(refs) == sorted(p.ref for p in drawn.board.parts)
    assert all(int(q["Quantity"]) == len(q["References"].split()) for q in rows)
    assert not {foot(p).name for p in drawn.board.parts} - {"SOT-23", "R_0603", "C_0603", "C_1206", "D_SOD-123", "Trimmer_3296W", "PinHeader_1x02", "PinHeader_1x01"}


def test_the_file_names_every_part_and_says_what_it_stands_for(drawn):
    t = pcb.text(drawn, "Test")
    assert t.count("(footprint ") == len(drawn.placed) + 4 and t.count("(") == t.count(")")
    p = next(p for p in drawn.placed if p.part.origin)
    assert f'(property "On the chip" "T{p.part.origin[0]}' in t
    assert t == pcb.text(drawn, "Test")            # the same board gives the same file


@needs_kicad
def test_kicad_finds_nothing_wrong_and_reads_the_same_nets(drawn, tmp_path):
    f = tmp_path / "t.kicad_pcb"
    f.write_text(pcb.text(drawn, "Test"))
    f.with_suffix(".kicad_pro").write_text(pcb.rules("t"))
    assert dict(pcb.check(f)) == {}
    out = tmp_path / "t.d356"
    subprocess.run(["kicad-cli", "pcb", "export", "ipcd356", "-o", str(out), str(f)], check=True, capture_output=True)
    pins = {(m[2].strip(), m[3].strip()): m[1].strip() for m in re.finditer(r"^3[12]7(.{14})...(.{6})-(.{4})", out.read_text(), re.M)}
    want = {(p.part.ref, p.foot.pad(pin).number): n for p in drawn.placed for pin, n in p.part.pins.items()}
    assert set(want) <= set(pins)
    names = {}
    for k, n in want.items():
        assert names.setdefault(n, pins[k]) == pins[k]
    assert len(set(names.values())) == len(names)


@pytest.mark.skipif(shutil.which("ngspice") is None, reason="ngspice is not installed")
def test_the_oscillator_starts_and_keeps_its_frequency(tmp_path):
    b = support(Board("osc", 1, 0, names={0: "gnd", 1: "vdd", 2: "osc", 3: "pon"}), clock=2, hz=44_830, pulse=3)
    f = tmp_path / "o.cir"
    f.write_text(spice.deck(b, start=dict.fromkeys(b.names, 0)) + "\n.options reltol=0.005\n.tran 0.05u 500u uic\n.control\nrun\n"
                 "meas tran per trig v(n2) val=2.5 rise=5 targ v(n2) val=2.5 rise=15\nquit\n.endc\n.end\n")
    got = subprocess.run(["ngspice", "-b", str(f)], capture_output=True, text=True, timeout=100).stdout
    assert 10 / float(re.search(r"^per\s*=\s*(\S+)", got, re.M)[1]) == pytest.approx(44_830, rel=0.15)


# ---- the board in the browser page

def test_the_page_gets_every_part_and_every_track(drawn, tmp_path):
    d, _, _ = small("counter")
    q, b = page.data(d, drawn), drawn.board
    index = {n: i for i, n in enumerate(sorted(b.names))}
    assert [p[0] for p in q["parts"]] == [p.part.ref for p in drawn.placed]
    for row, p in zip(q["parts"], drawn.placed, strict=True):
        pads = q["feet"][row[3]][6]
        want = {}
        for z in p.foot.pads:                      # a pad without a net is marked with -1
            pin = next((k for k, v in p.foot.pins if v == z.number), z.number)
            want[pin] = index.get(p.part.pins.get(pin, p.part.pins.get(z.number)), -1)
        assert {k: n for k, n in zip(pads, row[7], strict=True)} == want
        assert row[8] == [next(i for i, t in enumerate(d.transistors) if t.id == o) for o in p.part.origin]
    pieces = sorted((n, k, *sorted((line[i:i + 2], line[i + 2:i + 4]))) for n, k, *line in q["tracks"] for i in range(0, len(line) - 2, 2))
    assert pieces == sorted((index[n], k, *sorted(([round(100 * x0), round(100 * y0)], [round(100 * x1), round(100 * y1)]))) for n, k, x0, y0, x1, y1 in drawn.tracks)
    assert sum(n[0] > 0 for n in q["nets"]) <= len(d.nets) and all(n[0] or n[1] for n in q["nets"])
    text = page.write(d, drawn, tmp_path).read_text()
    assert json.loads(text[text.index("{"):text.rindex("}") + 1]) == json.loads(json.dumps(q))


def test_a_board_of_another_reading_is_not_shown(drawn, tmp_path):
    d, _, _ = small("counter")
    assert "var board = null;" in page.keep(d, tmp_path).read_text()
    text = page.write(d, drawn, tmp_path).read_text()
    assert page.keep(d, tmp_path).read_text() == text
    other = replace(d, transistors=d.transistors[:-1])
    assert "var board = null;" in page.keep(other, tmp_path).read_text()


LEVELS = """const {boardLevels} = require(process.argv[1]), q = JSON.parse(require("fs").readFileSync(0)), c = boardLevels(q.board);
console.log(JSON.stringify(q.looks.map(v => { const at = new Map(q.board.nets.map((n, i) => [n[0], v[i]])); c.read(n => ({v: at.get(n), state: at.get(n) ? "h" : ""})); return [[...c.val], [...c.on]]; })));"""


def latches(stages):
    """Latches of one switch each, whose memory is a weak transistor pair: the board needs resistors and double transistors for them."""
    rows, last = [], 2
    for k in range(stages):
        a, z, hold = 6 + 3 * k, 7 + 3 * k, 8 + 3 * k
        rows += [("nmos", 3 + k % 2, last, a), ("pmos", 4 - k % 2, last, a), ("nmos", a, 0, z), ("pmos", a, 1, z), ("nmos", z, 0, a, 4, 120), ("pmos", z, 1, a, 4, 120), ("nmos", z, 0, hold), ("pmos", z, 1, hold)]
        last = hold
    return chip(*rows, nets=6 + 3 * stages)


@need("node")
@pytest.mark.parametrize("seed", range(4))
def test_wires_that_only_the_board_has_show_the_right_level(seed):
    d = latches(5)
    b = discrete(d, holds={n: 1e-4 for n in (6, 9, 12, 15, 18)}, outside=(2, 3, 4, 5))
    own = [n for n in b.names if n not in {q.id for q in d.nets}]
    assert len(own) >= 10
    made = layout.place(b, moves=500)
    sim, rnd, order, looks, sure = SwitchSim(as_design(b)), random.Random(seed), sorted(b.names), [], []
    clock = 0
    for _ in range(60):
        clock ^= rnd.random() < 0.6
        sim.drive({2: rnd.randrange(2), 3: clock, 4: 1 - clock})
        looks.append([int(sim.v[n]) for n in order])
        sure.append({n for n in order if not sim.floating(n) and not sim.fighting(n)})
    p = subprocess.run(["node", "-e", LEVELS, str(chipsim.VIEWER / "boardview.js")], input=json.dumps({"board": page.data(d, made), "looks": looks}), capture_output=True, text=True, timeout=60)
    assert p.returncode == 0, p.stderr[-800:]
    checked = 0
    for real, known, (val, on) in zip(looks, sure, json.loads(p.stdout), strict=True):
        at = dict(zip(order, real, strict=True))
        for n, v in zip(order, val, strict=True):
            if n in own and n in known:
                assert v == at[n], b.names[n]
                checked += 1
        for q, lit in zip(made.placed, on, strict=True):
            if q.part.kind in ("nmos", "pmos"):
                assert lit == (at[q.part.pins["G"]] == (q.part.kind == "nmos")), q.part.ref
    assert checked > 200
