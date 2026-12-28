"""The readable schematic: symbols, sheets, the KiCad files and the data for the page."""
import itertools
import json
import random
import re
import subprocess
from types import SimpleNamespace

import pytest
from conftest import ROOT, need
from helpers import design

from desiliconizer.backends import Context, chipsim, drawing, kicad, schematic, sheets, symbols
from desiliconizer.recon.blocks import find_blocks
from desiliconizer.recon.elements import Element, Pin, build_elements
from desiliconizer.recon.logic import recognise
from desiliconizer.recon.model import build_model
from desiliconizer.synthdie import circuits
from desiliconizer.verify.emulate import SwitchSim
from desiliconizer.verify.tools import find_tool

CASES = [(circuits.gates, ()), (circuits.shift, (3,)), (circuits.counter, (4,)), (circuits.lfsr, (4,)), (circuits.reset_counter, (3,))]
FUNCTION = {
    "INV": lambda a, s: 1 - a[0], "BUF": lambda a, s: a[0], "NAND": lambda a, s: 1 - min(a), "AND": lambda a, s: min(a), "NOR": lambda a, s: 1 - max(a), "OR": lambda a, s: max(a),
    "XOR": lambda a, s: a[0] ^ a[1], "XNOR": lambda a, s: 1 - (a[0] ^ a[1]), "MUX": lambda a, s: (a[0] if a[2] else a[1]) ^ int(s[0]),
    "SOP": lambda a, s: int(any(all(itertools.islice(i, n)) for i in [iter(a)] for n in s[0])) ^ int(s[1])}


def context(make, args, about=None):
    d, ids = design(make(*args))
    lg = recognise(d)
    find_blocks(d, lg)
    ctx = Context(d, lg, build_model(d, lg))
    ctx.about = about
    return ctx, ids


def two_blocks(ctx):
    """A made-up description that divides the circuit down the middle."""
    b = [t.bbox for t in ctx.design.transistors]
    x0, y0, x1, y1 = min(q[0] for q in b), min(q[1] for q in b), max(q[2] for q in b), max(q[3] for q in b)
    m = (x0 + x1) / 2
    return dict(about="test", size=[500, 100], box=[165, 60], arrows=[{"from": "a", "to": "b", "path": [[185, 30], [300, 30]], "text": "x", "at": [200, 20]}],
                blocks=[dict(id="a", name="Left", at=[20, 0], state="works", prefix="L", boxes=[[x0, y0, m, y1]]), dict(id="b", name="Right", at=[300, 0], state="open", prefix="R", boxes=[[m, y0, x1, y1]])])


@pytest.mark.parametrize("make,args", CASES)
def test_every_transistor_is_drawn_once(make, args):
    ctx, _ = context(make, args)
    E = ctx.drawing.elements
    drawn = [t for e in E.items if e.part_of is None for t in e.transistors]
    assert len(drawn) == len(set(drawn)) and set(drawn) | set(E.hidden) == {t.id for t in ctx.design.transistors} and not set(drawn) & set(E.hidden)
    singles = [p.transistor for s in ctx.drawing.sheets for p in s.parts if p.transistor is not None]
    assert sorted(singles) == sorted(t for e in E.items if e.kind == "MOS" for t in e.transistors)
    assert {p.element for s in ctx.drawing.sheets for p in s.parts} == {e.id for e in E.items}


def test_kinds_are_the_ones_built():
    kinds = lambda make, *args: [e.kind for e in context(make, args)[0].drawing.elements.items]        # noqa: E731
    assert kinds(circuits.counter, 4).count("TFF") == 4
    assert kinds(circuits.reset_counter, 3).count("TFF") == 3
    assert kinds(circuits.shift, 3).count("DFF") == 3
    assert kinds(circuits.lfsr, 4).count("DFF") == 4 and kinds(circuits.lfsr, 4).count("NAND") == 4


@pytest.mark.parametrize("make,args", CASES)
def test_nothing_on_a_sheet_hangs_in_the_air(make, args):
    """A net that some transistor drives has a symbol that drives it, or it is not shown as an input."""
    ctx, _ = context(make, args)
    E, d = ctx.drawing.elements, ctx.design
    made = {p.net for e in E.items for p in e.pins if p.side == "r"} | {d.vdd, d.gnd}
    owner = E.of_transistor()
    ends = {(n, owner.get(t.id)) for t in d.transistors for n in (t.source, t.drain)}
    loose = [(e, p.net) for e in E.items for p in e.pins if p.side == "l" and p.net not in made]        # an input of the chip may end at a pass gate of its reader
    assert not [(e.kind, n) for e, n in loose if any(m == n and o != e.id for m, o in ends)]


@pytest.mark.parametrize("make,args", CASES)
def test_symbols_show_what_the_transistors_do(make, args):
    ctx, _ = context(make, args)
    E, d, rnd = ctx.drawing.elements, ctx.design, random.Random(5)
    s = SwitchSim(d)
    driven = {p.net for e in E.items for p in e.pins if p.side == "r"}
    free = sorted({p.net for e in E.items for p in e.pins if p.side == "l"} - driven - {d.vdd, d.gnd})
    real = [e for e in E.items if e.kind in FUNCTION and all(p.net not in E.inner for p in e.pins)]
    if not real:
        pytest.skip("nothing but registers in this circuit")
    seen = 0
    for _ in range(300):
        s.drive({rnd.choice(free): rnd.randint(0, 1)})
        for e in real:
            if any(s.fighting(p.net) or s.floating(p.net) for p in e.pins):
                continue
            a = [s.v[p.net] ^ p.inv for p in e.pins if p.side == "l"]
            assert FUNCTION[e.kind](a, e.shape) == s.v[e.pins[-1].net], (e.kind, e.pins)
            seen += 1
    assert seen > 200


def touching(s):
    """Groups of points on a sheet that are connected by drawn wires, with the pins, labels and rails on them."""
    root = {}

    def find(p):
        root.setdefault(p, p)
        while root[p] != p:
            p = root[p]
        return p
    ends = {q for _, a, b, c, e in s.wires for q in ((a, b), (c, e))}
    things = [((q.x + p[1], q.y + p[2]), n) for q in s.parts for p, n in zip(q.symbol.pins, q.nets)] + [((q.x, q.y), q.net) for q in s.labels] + [((x, y), n) for n, x, y, _ in s.rails]
    points = ends | {p for p, _ in things}
    for _, a, b, c, e in s.wires:
        assert a == c or b == e, "wires run straight"
        root[find((c, e))] = find((a, b))
        for x, y in points:                                       # whatever lies on a wire touches it
            if min(a, c) <= x <= max(a, c) and min(b, e) <= y <= max(b, e):
                on_end = (x, y) in ((a, b), (c, e))
                assert on_end or (x, y) not in {p for p, _ in things}, "a pin or a label lies in the middle of a wire"
                if on_end:
                    root[find((x, y))] = find((a, b))
    groups = {}
    for p, n in things:
        groups.setdefault(find(p), []).append(n)
    nets = {find((a, b)): n for n, a, b, _, _ in s.wires}
    return groups, nets, {find((q.x, q.y)) for q in s.labels} | {find((x, y)) for _, x, y, _ in s.rails}


def check_wires(dr):
    for s in dr.sheets:
        groups, nets, named = touching(s)
        for g, n in groups.items():
            assert len(set(n)) == 1 and nets.get(g, n[0]) == n[0], "different nets touch"
        pieces = {}
        for g, n in groups.items():
            pieces.setdefault(n[0], []).append(g)
        assert all(len(v) == 1 or set(v) <= named for v in pieces.values()), "a net in several pieces needs its name at each of them"


@pytest.mark.parametrize("blocks", [False, True])
@pytest.mark.parametrize("make,args", CASES)
def test_wires_join_exactly_the_right_pins(make, args, blocks):
    ctx, _ = context(make, args)
    if blocks:
        ctx.about = two_blocks(ctx)
    dr = ctx.drawing
    assert dr.given is blocks
    check_wires(dr)
    for s in dr.sheets:
        for q in s.parts:                                         # no symbol on top of another, all on the sheet
            assert 0 <= q.x and 0 <= q.y and q.x + q.symbol.w <= s.w and q.y + q.symbol.h <= s.h
        for a, b in itertools.combinations(s.parts, 2):
            assert a.x + a.symbol.w <= b.x or b.x + b.symbol.w <= a.x or a.y + a.symbol.h <= b.y or b.y + b.symbol.h <= a.y
    texts = [t for n, t in dr.names.items()]
    assert len(texts) == len(set(texts)), "two nets share a name"


def test_a_wire_between_two_transistors_is_named_if_something_else_uses_it():
    mos = lambda i, g, a, b: SimpleNamespace(id=i, type="nmos", gate=g, source=a, drain=b)             # noqa: E731
    d = SimpleNamespace(transistors=[mos(1, 5, 0, 6), mos(2, 7, 6, 1)])
    items = [Element("MOS", [Pin("G0", 5), Pin("G1", 7), Pin("N0", 6, "r")], [1, 2], id=1, box=(0, 0, 9, 9)),
             Element("INV", [Pin("A", 6), Pin("Y", 9, "r")], [], id=2, box=(20, 0, 29, 9))]
    s = sheets._sheet("x", "X", "", items, d, {n: f"n{n}" for n in range(10)}, set(), {})
    check_wires(SimpleNamespace(sheets=[s]))
    assert sum(q.net == 6 for q in s.labels) == 2


def test_registers_are_numbered_in_their_order():
    ctx, ids = context(circuits.shift, (3,))
    ctx.about = two_blocks(ctx)
    ctx.about["blocks"][0]["boxes"], ctx.about["blocks"] = [[-1e6, -1e6, 1e6, 1e6]], ctx.about["blocks"][:1]
    ctx.about["arrows"] = []
    names, regs = ctx.drawing.names, [e for e in ctx.drawing.elements.items if e.kind == "DFF"]
    at = {names[p.net].strip("~{}"): e for e in regs for p in e.pins if p.side == "r"}
    first = next(e for e in regs if not any(p.net in {q.net for o in regs for q in o.pins if q.side == "r"} for p in e.pins if p.name == "D"))
    assert at.get("L0") is first or not any(k.startswith("L") for k in at)


def test_long_rows_are_folded():
    ctx, _ = context(circuits.shift, (12,))
    assert all(s.w < 1.4 * sheets.WIDE for s in ctx.drawing.sheets)


def test_a_crowd_of_loose_transistors_makes_a_compact_block():
    ts = {i: SimpleNamespace(id=i, type="nmos" if i % 3 else "pmos", gate=i + 10, source=2 + i % 4, drain=200 + i) for i in range(120)}
    names = {n: f"n{n}" for n in range(400)}
    g = sheets._mos(Element("MOS", [], list(ts), id=1), ts, names, set(), (0, 1))
    assert sorted(p.transistor for p in g.parts) == sorted(ts)
    assert 0.8 < g.w / g.h < 3
    spots = [(p.x, p.y) for p in g.parts]
    assert all(abs(a[0] - b[0]) >= 5 or abs(a[1] - b[1]) >= 6 for a, b in itertools.combinations(spots, 2)), "two transistors lie on each other"


def test_symbols_lie_on_the_grid():
    left = lambda n, inv=(): [Pin(f"A{i}", i + 2, inv=i in inv) for i in range(n)]                     # noqa: E731
    out = [Pin("Y", 99, "r")]
    todo = [Element(k, left(n, (1,)) + out, [1]) for k in ("NAND", "NOR", "AND", "OR") for n in range(2, 7)]
    todo += [Element("SOP", left(sum(g)) + out, [1], shape=(g, True)) for g in ((2, 1), (3, 2), (2, 2, 1), (1, 1, 3))]
    todo += [Element("MUX", [Pin("1", 2), Pin("0", 3), Pin("S", 4)] + out, [1], shape=(False,)), Element("INV", [Pin("A", 2)] + out, [1]), Element("XNOR", left(2) + out, [1])]
    for e in todo:
        s = symbols.for_element(e)
        assert [p[0] for p in s.pins] == [p.name for p in e.pins]
        assert all(p[1] == int(p[1]) and p[2] == int(p[2]) for p in s.pins), "KiCad joins pins only on its grid"
        assert len({p[1:3] for p in s.pins}) == len(s.pins)


@pytest.mark.parametrize("make,args", CASES)
def test_kicad_reads_the_same_circuit(make, args, tmp_path):
    ctx, _ = context(make, args, None)
    kicad.write(ctx, tmp_path)
    name, out = kicad.file_name(ctx.design.name), tmp_path / "kicad"
    files, pins = kicad.project_files(ctx.drawing, None, name, ctx.design.name)
    assert {p.name for p in out.iterdir()} - {f"{name}.pdf"} == set(files)
    assert files == kicad.project_files(ctx.drawing, None, name, ctx.design.name)[0]                    # the same circuit, the same files
    for k, text in files.items():
        if k.endswith((".kicad_sch", ".kicad_sym")):
            bare = re.sub(r'"(?:[^"\\]|\\.)*"', "", text)
            assert bare.count("(") == bare.count(")")
    json.loads(files[f"{name}.kicad_pro"])
    if find_tool("kicad-cli") is None:
        pytest.skip("kicad-cli is not installed")
    assert kicad.check(out, name, pins) == []
    a, b = next((p, q) for p, q in itertools.combinations(sorted(pins), 2) if pins[p] != pins[q])
    assert kicad.check(out, name, pins | {a: pins[b]}), "a wrong connection must be noticed"


def test_long_notes_stay_inside_the_title_block():
    text = kicad._head("u", '(paper "A4")', "T", ["one " * 30, "last"])
    lines = re.findall(r'\(comment (\d) "([^"]*)"\)', text)
    assert [n for n, _ in lines] == ["1", "2", "3"] and all(len(t) <= 80 for _, t in lines)
    assert len(lines[0][1]) < len(lines[1][1]) and lines[2][1] == "last", "read from the top"


def test_svg_links_to_nets_and_elements(tmp_path):
    ctx, ids = context(circuits.counter, (4,))
    files = schematic.write(ctx, tmp_path)
    text = files[0].read_text()
    assert files[0].name == "schematic.svg" and {int(n) for n in re.findall(r'data-net="(\d+)"', text)} >= {ids["clk"]}
    assert {int(n) for n in re.findall(r'data-element="(\d+)"', text)} == {e.id for e in ctx.drawing.elements.items}
    import xml.etree.ElementTree as ET
    for f in files:
        ET.parse(f)
    assert drawing.label("~{Q}").count("Q") == 1


def page_data(ctx, folder):
    f = chipsim.write_sheets(ctx, chipsim.numbering(ctx.design), folder)[0]
    return json.loads(f.read_text().split("var sheets = ", 1)[1])


def test_page_gets_its_own_numbers(tmp_path):
    ctx, _ = context(circuits.lfsr, (4,))
    ctx.about = two_blocks(ctx)
    q, d, nid = page_data(ctx, tmp_path), ctx.design, chipsim.numbering(ctx.design)
    assert len(q["elements"]) == len(ctx.drawing.elements.items)
    assert sorted([i for e in q["elements"] if e["part"] is None for i in e["devices"]] + [int(i) for i in q["hidden"]]) == list(range(len(d.transistors)))
    nets = {p[1] for e in q["elements"] for p in e["pins"]}
    assert 0 not in nets and all(n in nid.values() or n < 0 for n in nets)
    assert all(len(q["shapes"][e["symbol"]]["pins"]) == len(e["pins"]) for e in q["elements"] if e["symbol"])
    assert {int(n) for p in q["pages"] for n in re.findall(r'data-net="(-?\d+)"', p["svg"])} >= nets
    drives = {b["id"]: set(b["nets"]) for b in q["blocks"]}
    assert q["arrows"][0]["nets"] and set(q["arrows"][0]["nets"]) <= drives["a"]


PAGE = """
const fs=require("fs"),vm=require("vm"),src=f=>fs.readFileSync(process.argv[1]+"/"+f,"utf8");
for (const f of ["views.js","blocks.js","schematic.js","viewer.js","editor.js","roll.js"]) new vm.Script(src(f),{filename:f});
const html=src("index.html"), ids=new Set([...html.matchAll(/id="([\\w-]+)"/g)].map(m=>m[1])), made=new Set();
for (const f of ["views.js","blocks.js","schematic.js"]) { for (const m of src(f).matchAll(/id="([\\w-]+)"/g)) made.add(m[1]); }
const missing=[]; for (const f of ["views.js","blocks.js","schematic.js"]) for (const m of src(f).matchAll(/\\$\\("#([\\w-]+)"\\)/g)) if(!ids.has(m[1])&&!made.has(m[1])) missing.push(f+" "+m[1]);
const order=[...html.matchAll(/script src="([\\w.]+)"/g)].map(m=>m[1]); console.log(JSON.stringify({missing,order}));
"""


@need("node")
def test_page_scripts_are_complete():
    folder = ROOT / "desiliconizer" / "backends" / "chipsim_viewer"
    q = json.loads(subprocess.run(["node", "-e", PAGE, str(folder)], capture_output=True, text=True, check=True).stdout)
    assert q["missing"] == [] and q["order"].index("sheets.js") < q["order"].index("viewer.js") < q["order"].index("views.js") < q["order"].index("blocks.js") < q["order"].index("schematic.js")
    demo = (ROOT / "scripts" / "build_demo.py").read_text()
    assert all(f'"{f}"' in demo for f in q["order"]), "the demo misses a file of the page"
    assert 'closest("[data-view]' not in (folder / "views.js").read_text(), "the page itself carries data-view: every click would count as one on a button, and no box could be ticked"


def test_description_of_the_um66t_is_sound():
    q = json.loads((ROOT / "projects" / "um66t-19l" / "blocks.json").read_text())
    ids, (bw, bh) = [b["id"] for b in q["blocks"]], q["box"]
    assert len(ids) == len(set(ids)) and all({"name", "role", "at", "state", "boxes"} <= b.keys() for b in q["blocks"])
    at = {b["id"]: b["at"] for b in q["blocks"]}
    edge = lambda p, i: at[i][0] <= p[0] <= at[i][0] + bw and at[i][1] <= p[1] <= at[i][1] + bh              # noqa: E731
    for a in q["arrows"]:
        assert edge(a["path"][0], a["from"]) and (not a["to"] or edge(a["path"][-1], a["to"])), a


def test_context_reads_the_description(tmp_path):
    (tmp_path / "blocks.json").write_text('{"blocks": []}')
    d, _ = design(circuits.counter(2))
    assert Context(d, result=SimpleNamespace(project=SimpleNamespace(folder=tmp_path))).about == {"blocks": []} and Context(d).about is None
    lg = recognise(d)
    find_blocks(d, lg)
    c = Context(d, lg)
    assert c.drawing.sheets and c.model is not None and not c.drawing.given and build_elements(d, lg, c.model).items
