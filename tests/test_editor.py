"""The circuit as it can be edited in the browser page, run in node: circuit.js, melody.js, shapes.js."""
import json
import subprocess

import pytest
from conftest import need
from test_chipsim import load

from desiliconizer.backends import Context, chipsim

pytestmark = need("node")
V = str(chipsim.VIEWER)
HEAD = f"""
const fs = require("fs"), V = {json.dumps(V)}, {{Circuit}} = require(V + "/circuit.js"), {{Melody}} = require(V + "/melody.js"), {{SwitchSim, devicesOf}} = require(V + "/sim.js"), {{trace}} = require(V + "/shapes.js");
const q = JSON.parse(fs.readFileSync(0)), fails = f => {{ try {{ f(); return null; }} catch (e) {{ return e.message; }} }}, out = {{}};
"""


def node(code, data=None):
    p = subprocess.run(["node", "-e", HEAD + code + "\nconsole.log(JSON.stringify(out));"], input=json.dumps(data), capture_output=True, text=True, timeout=60)
    assert p.returncode == 0, p.stderr[-1500:]
    return json.loads(p.stdout.splitlines()[-1])


@pytest.fixture(scope="module")
def page(synth, tmp_path_factory):
    _, r = synth("counter")
    out = tmp_path_factory.mktemp("page")
    chipsim.write(Context(r.design, r.logic, result=r), out)
    return {f: load(out / "chipsim" / f"{f}.js") for f in ("chip", "transdefs", "layout")}


NEW = "const c = new Circuit(q.layout, q.transdefs, q.chip), {vdd, gnd} = q.chip, list = () => JSON.stringify(c.devices.map(d => [d.name, d.gate, d.a, d.b, d.nmos, d.w, d.l]));\n"


def test_without_edits_it_is_the_extracted_circuit(page):
    got = node(NEW + """
      const want = devicesOf(q.transdefs, q.chip);
      out.same = list() === JSON.stringify(want.map(d => [d.name, d.gate, d.a, d.b, d.nmos, d.w, d.l])); out.joined = c.joined.length; out.fresh = c.fresh.size; out.n = want.length;""", page)
    assert got == dict(same=True, joined=0, fresh=0, n=len(page["transdefs"]))


# the longest thin wire of a signal net, cut in the middle and mended
CUT = NEW + """
  const long = p => Math.max(p.box[2] - p.box[0], p.box[3] - p.box[1]), use = n => c.devices.filter(d => d.gate === n || d.a === n || d.b === n).length;
  const w = [...c.parts.values()].filter(p => p.k === "m" && p.net !== vdd && p.net !== gnd && use(p.net) > 2).sort((a, b) => long(b) - long(a))[0], before = list();
  const x = (w.box[0] + w.box[2]) / 2, y = (w.box[1] + w.box[3]) / 2, box = c.cut_box(w, x, y), level = w.box[2] - w.box[0] > w.box[3] - w.box[1];
"""


def test_a_cut_makes_two_nets_and_a_jumper_joins_them_again(page):
    got = node(CUT + """
      out.width = level ? box[3] - box[1] >= w.box[3] - w.box[1] : box[2] - box[0] >= w.box[2] - w.box[0];
      c.edit({op: "cut", layer: "m", box}); out.fresh = c.fresh.size; out.from = [...c.fresh.values()][0] === w.net; out.changed = list() !== before;
      const a = level ? [box[0] - 1, y] : [x, box[1] - 1], b = level ? [box[2] + 1, y] : [x, box[3] + 1];
      c.edit({op: "wire", layer: "j", pts: [a, b]}); out.mended = list() === before;
      c.undo(); out.undone = list() !== before; c.redo(); out.redone = list() === before;
      const file = JSON.parse(JSON.stringify(c.save())); c.replay([]); out.reset = list() === before && !c.ops.length; c.load(file); out.loaded = c.ops.length;
      c.replay([]); c.edit({op: "cut", layer: "m", box}); c.edit({op: "wire", layer: "m", w: 3, pts: [a, b]}); out.metal = list() === before;""", page)
    assert got == dict(width=True, fresh=1, changed=True, mended=True, undone=True, redone=True, reset=True, loaded=2, metal=True, **{"from": True})


def test_power_and_ground_cannot_be_joined_and_nothing_is_left_of_the_attempt(page):
    got = node(NEW + """
      const m = n => { const p = [...c.parts.values()].find(p => p.k === "m" && p.net === n), b = p.box; return [(b[0] + b[2]) / 2, (b[1] + b[3]) / 2]; }, before = list(), links = c.links.length, parts = c.parts.size;
      out.why = fails(() => c.edit({op: "wire", layer: "j", pts: [m(vdd), m(gnd)]})); out.air = fails(() => c.edit({op: "wire", layer: "j", pts: [[-90, -90], m(gnd)]}));
      out.same = list() === before && c.links.length === links && c.parts.size === parts && c.ops.length === 0; c.solve();""", page)
    assert got["same"] and "power and ground" in got["why"] and "jumper" in got["air"]


def test_an_inverter_drawn_by_hand_works(page):
    got = node(NEW + """
      const X = -200, Y = -200, m = n => { const p = [...c.parts.values()].find(p => p.k === "m" && p.net === n), b = p.box; return [(b[0] + b[2]) / 2, (b[1] + b[3]) / 2]; };
      c.edit({op: "transistor", x: X, y: Y, nmos: false, upright: true, w: 12}); c.edit({op: "transistor", x: X, y: Y + 60, nmos: true, upright: true, w: 8});
      out.apart = new Set(c.devices.slice(-2).flatMap(d => [d.gate, d.a, d.b])).size;
      const top = [X + 6, Y - 4], pout = [X + 6, Y + 10], nout = [X + 4, Y + 56], low = [X + 4, Y + 70];
      for (const pts of [[top, m(vdd)], [low, m(gnd)], [pout, nout], [[X + 1, Y + 3], [X + 1, Y + 63]]]) c.edit({op: "wire", layer: "j", pts});
      const [p, n] = c.devices.slice(-2), s = new SwitchSim(c.devices, vdd, gnd), o = [p.a, p.b].find(q => q !== vdd);
      out.types = [p.nmos, n.nmos]; out.wired = p.gate === n.gate && [p.a, p.b].includes(vdd) && [n.a, n.b].includes(gnd) && [n.a, n.b].includes(o);
      out.levels = [0, 1, 0].map(v => { s.drive([[p.gate, v]]); return s.v[o]; });
      c.edit({op: "set", ids: c.fingers[c.fingers.length - 1], w: 99, l: 11}); out.size = [c.devices.at(-1).w, c.devices.at(-1).l];
      c.edit({op: "terminal", ids: c.fingers[c.fingers.length - 1], end: "g", to: [...c.parts.values()].find(q => q.k === "m" && q.net === vdd).id, at: m(vdd)}); out.gate = c.devices.at(-1).gate === vdd;
      c.edit({op: "delete", ids: c.fingers[c.fingers.length - 1]}); out.left = c.devices.length - q.transdefs.length;""", page)
    assert got == dict(apart=6, types=[False, True], wired=True, levels=[1, 0, 1], size=[99, 11], gate=True, left=1)


def test_a_file_for_another_chip_is_refused(page):
    got = node(NEW + """
      const f = c.save(); out.chip = fails(() => c.load({...f, chip: "other"})); out.junk = fails(() => c.load({a: 1}));
      out.old = fails(() => c.load({...f, layout: "x", edits: [{op: "cut", layer: "m", box: [0, 0, 1, 1]}]})); out.ok = fails(() => c.load(f));""", page)
    assert "another chip" in got["chip"] and "not a file" in got["junk"] and "older analysis" in got["old"] and got["ok"] is None


def test_exports(page):
    got = node(NEW + 'out.spice = c.spice(n => n === vdd ? "vdd" : "n" + n); out.svg = c.svg();', page)
    rows = [q.split() for q in got["spice"].splitlines() if q.startswith("M")]
    assert len(rows) == len(page["transdefs"]) and {q[5] for q in rows} == {"nch", "pch"} and all(q[4] == ("0" if q[5] == "nch" else "vdd") for q in rows)
    assert got["svg"].startswith("<svg") and got["svg"].count("<path") >= 5


def test_outlines_enclose_exactly_the_boxes():
    got = node("""
      let s = 7; const r = n => (s = s * 48271 % 2147483647) % n; out.bad = 0;
      for (let k = 0; k < 300; k++) {
        const boxes = Array.from({length: 1 + r(9)}, () => { const x = r(14), y = r(14); return [x, y, x + 1 + r(7), y + 1 + r(7)]; }), cells = new Set();
        for (const b of boxes) for (let x = b[0]; x < b[2]; x++) for (let y = b[1]; y < b[3]; y++) cells.add(x + "," + y);
        let a = 0;
        for (const l of trace(boxes)) l.forEach((p, i) => { const n = l[(i + 1) % l.length], o = l[(i + 2) % l.length]; a += p[0] * n[1] - n[0] * p[1]; if ((p[0] === n[0]) === (n[0] === o[0])) out.bad++; });
        if (a / 2 !== cells.size) out.bad++;
      }""")
    assert got["bad"] == 0


# ---- a small ROM: 6 slots of 4 + 1 bits, 5 tones of 4 bits (one silent), without a circuit
ROM = """
const n = 6 * 5, prog = {tone_bits: 4, lengths: {"0": 1, "1": 2}, unit: 1000, silent: ["0000"], counts: Array.from({length: 16}, (_, i) => 40 + i),
  slots: Array.from({length: 6}, (_, s) => [0, 1, 2, 3, 4].map(b => 5 * s + b)), tones: Object.fromEntries(["1000", "0100", "0010", "0001"].map((c, i) => [c, [0, 1, 2, 3].map(b => n + 4 * i + b)]))};
const die = Array.from({length: n + 16}, (_, i) => i % 3 ? 0 : 1), t = new Melody(prog, 40000, die), bits = e => die.map((b, i) => e.set[i] ?? b);
"""


def test_a_melody_comes_back_from_the_bits_as_it_was_written():
    got = node(ROM + """
      const name = q => q.map(n => (n.midi === null ? "R" : Melody.name(n.midi)) + n.length).join(" ");
      const [low, high] = t.range, a = Melody.name(low + 1), b = Melody.name(low + 4), e = t.encode(`${a}:2 ${b} R ${b}:2 ${b}`, {});
      out.a = a; out.b = b; out.got = name(t.decode(bits(e))); out.used = e.used; out.word = e.word; out.units = e.units;
      out.raw = name(t.decode(bits(t.encode(`${a}:2 ${a}`, {apart: false})))); out.twice = name(t.decode(bits(t.encode(`${a} ${b}`, {repeat: true}))));
      const u = t.encode(Melody.text(t.decode(bits(e))), {apart: false}); out.stable = JSON.stringify(bits(u)) === JSON.stringify(bits(e));
      out.err = ["H4", "C4:0", "C4:3", "", "C1", `${a} `.repeat(7), Array.from({length: 5}, (_, i) => Melody.name(low + i)).join(" ")].map(q => fails(() => t.encode(q, {})));""")
    a, b = got["a"], got["b"]
    assert got["got"] == f"{a}2 {b}1 R1 {b}1 R1 {b}1"                      # the same note twice: a rest between, taken from the first
    assert got["used"] == 6 and got["word"] == [0, 1, 2, 3, 3, 4] and got["units"] == 7 and got["stable"]
    assert got["raw"] == f"{a}2 {a}1 R1 R1 R1 R1" and got["twice"] == " ".join([f"{a}1 {b}1"] * 3)
    for text, e in zip(("not a note", "lasts 1 to 2", "lasts 1 to 2", "empty", "out of reach", "room for 6", "hold 4 different"), got["err"]):
        assert text in e


def test_spelling_of_notes():
    got = node('out.m = Melody.parse("A4 Bb4:2, d#5|R:6\\nC4 e3").map(q => [q.midi, q.length]); out.t = Melody.text(Melody.parse("Eb5:3 r")); out.hz = Melody.hz(69);')
    assert got["m"] == [[69, 1], [70, 2], [75, 1], [None, 4], [None, 2], [60, 1], [52, 1]] and got["t"] == "D#5:3 R" and got["hz"] == 440


def test_the_example_melodies_can_be_read_and_carry_a_clock_the_page_accepts():
    got = node("""for (const [k, {text, hz}] of Object.entries(Melody.EXAMPLES)) { const q = Melody.separate(Melody.parse(text)); out[k] = [q.length, new Set(q.map(n => n.midi)).size, hz ?? null, q.some((n, i) => n.midi !== null && q[i + 1] && q[i + 1].midi === n.midi)]; }""")
    assert len(got) >= 4
    for name, (places, pitches, hz, joined) in got.items():
        assert places <= 64 and pitches <= 15 and not joined, name            # 14 pitches and the rest
        assert hz is None or 20000 <= hz <= 90000, name
