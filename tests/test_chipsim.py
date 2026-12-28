"""The ChipSim files, and the simulator of the browser page against the one in Python."""
import json
import random
import re
import subprocess

import cv2
import numpy as np
import pytest
from conftest import need

from desiliconizer.backends import Context, chipsim
from desiliconizer.ir.model import Design, Evidence, Net, Transistor
from desiliconizer.verify import sound
from desiliconizer.verify.emulate import SwitchSim

RUN = """
const fs = require("fs"), {SwitchSim} = require(process.argv[1]), q = JSON.parse(fs.readFileSync(0));
console.log(JSON.stringify(q.map(c => {
  const s = new SwitchSim(c.devices, c.vdd, c.gnd), out = [c.nets.map(n => s.v[n])];
  for (const [set, free] of c.steps) { for (const n of free) s.release(n); s.drive(set); out.push(c.nets.map(n => s.v[n])); }
  return out;
})));
"""


def load(path):
    """The value of ``var name = ...`` in one of the files. Everything after it is JSON, but for the quotes."""
    text = re.sub(r"(?m)^//.*$", "", path.read_text())
    return json.loads(text[text.index("=") + 1:].strip().rstrip(";").replace("'", '"'))


@pytest.fixture
def written(synth, tmp_path):
    die, r = synth("counter")
    chipsim.write(Context(r.design, r.logic, result=r), tmp_path)
    return r, tmp_path / "chipsim"


def test_files_describe_the_design(written):
    r, out = written
    d, nid = r.design, chipsim.numbering(r.design)
    segs, trans, names, chip = (load(out / f"{f}.js") for f in ("segdefs", "transdefs", "nodenames", "chip"))
    assert min(s[0] for s in segs) > 0 and len(set(nid.values())) == len(d.nets)            # ChipSim has no net 0
    assert [(t[1], t[2], t[3], t[6]) for t in trans] == [(nid[t.gate], nid[t.source], nid[t.drain], t.type == "pmos") for t in d.transistors]
    assert names["gnd"] == nid[d.gnd] and names["vcc"] == names["vdd"] == nid[d.vdd]
    counter = next(b for b in d.blocks if b.type == "ripple_counter")
    assert [names[f"{counter.name}_{k}"] for k in range(len(counter.members["bits"]))] == [nid[q] for q in counter.members["bits"]]
    h, w = r.features.shape[:2]
    drawn = {}
    for s in segs + chip["rails"]:                                                          # shapes cover the metal of their own net
        if s[1] == 0:
            p = np.array(s[2:], np.int32).reshape(-1, 2)
            cv2.fillPoly(drawn.setdefault(s[0], np.zeros((h, w), np.uint8)), [np.c_[p[:, 0], h - p[:, 1]].astype(np.int32)], 1)
    for n in d.nets:
        m = np.isin(r.raw.metal_lbl, n.metal) if n.metal else np.zeros((h, w), bool)
        if m.sum() > 400:
            got = drawn[nid[n.id]] > 0
            assert (m & got).sum() / (m | got).sum() > 0.85, n.name


def python_run(d, steps):
    s = SwitchSim(d)
    out = [[s.v[n.id] for n in d.nets]]
    for put, free in steps:
        for n in free:
            s.forced.pop(n)
            s.settle({n})
        s.drive(dict(put))
        out.append([s.v[n.id] for n in d.nets])
    return out


def random_circuit(rng):
    """Devices joined at random: full of fights, shared charge and loops."""
    n = rng.randint(6, 14)
    ts = [Transistor(i, rng.choice(("nmos", "pmos")), rng.randrange(2, n), *rng.sample(range(n), 2), rng.uniform(5, 60), rng.uniform(5, 30), (0, 0, 1, 1), Evidence("image", 1))
          for i in range(3 * n)]
    d = Design("random", [Net(i, f"n{i}", {0: "ground", 1: "power"}.get(i, "signal")) for i in range(n)], ts)
    held, steps = set(), []
    for _ in range(40):
        free = [q for q in sorted(held) if rng.random() < 0.3]
        put = [(q, rng.randint(0, 1)) for q in rng.sample(range(2, n), 2)]
        held = (held - set(free)) | {q for q, _ in put}
        steps.append((put, free))
    return d, steps


@need("node")
def test_browser_simulator_equals_ours(synth):
    _, r = synth("counter")
    counter = next(b for b in r.design.blocks if b.type == "ripple_counter").members
    clk = counter["clock"]
    rng = random.Random(3)
    cases = [(r.design, [([(clk, i % 2)], []) for i in range(70)])] + [random_circuit(rng) for _ in range(60)]
    jobs = []
    for d, steps in cases:
        nid = chipsim.numbering(d)
        jobs.append(dict(vdd=nid[d.vdd], gnd=nid[d.gnd], nets=[nid[n.id] for n in d.nets], steps=[[[[nid[a], b] for a, b in put], [nid[q] for q in free]] for put, free in steps],
                         devices=[dict(gate=nid[t.gate], a=nid[t.source], b=nid[t.drain], nmos=t.type == "nmos", w=float(t.w), l=float(t.l)) for t in d.transistors]))
    p = subprocess.run(["node", "-e", RUN, str(chipsim.VIEWER / "sim.js")], input=json.dumps(jobs), capture_output=True, text=True, timeout=60)
    assert p.returncode == 0, p.stderr
    mine = [python_run(*c) for c in cases]
    assert json.loads(p.stdout) == mine
    seen = {tuple(v[r.design.nets.index(n)] for n in r.design.nets if n.id in counter["bits"]) for v in mine[0]}
    assert len(seen) == 2 ** len(counter["bits"])                                           # the counter did count


# Runs the program of the page's worker, as text like in the page, with stand-ins for what a browser offers.
LISTEN = """
const fs = require("fs"), vm = require("vm"), {Heap, SwitchSim} = require(process.argv[1] + "/sim.js"), {Player} = require(process.argv[1] + "/player.js");
const q = JSON.parse(fs.readFileSync(0)), got = [], box = {postMessage: c => got.push(c), performance, console};
box.MessageChannel = class { constructor() { this.port1 = {}; this.port2 = {postMessage: () => setImmediate(() => this.port1.onmessage())}; } };
vm.createContext(box);
vm.runInContext(Player.code(Heap, SwitchSim), box);
const say = data => box.onmessage({data});
const until = n => new Promise(r => { const look = () => got.length >= n ? r() : setImmediate(look); look(); });
(async () => {
  say({devices: q.devices, vdd: q.vdd, gnd: q.gnd});
  say({nets: q.sound.outputs, start: {fresh: true, run: 1, sound: q.sound, rate: q.rate, allowed: q.first}});
  await until(q.first);
  const c = got[q.first - 1], made = got.length;                              // pause, then go on from the state on display
  say({stop: true});
  say({nets: q.sound.outputs, start: {fresh: false, run: 2, v: c.v, forced: [[q.sound.clock, c.v[q.sound.clock]]], undefined: c.undefined, ticks: c.ticks, flips: c.flips,
                                      sound: q.sound, rate: q.rate, allowed: q.then}});
  await until(q.first + q.then);
  console.log(JSON.stringify({made, runs: got.map(c => c.run), samples: got.map(c => [...c.samples]), notes: got.map(c => c.notes), ticks: got.map(c => c.ticks), edges: got.map(c => c.edges),
                              flips: got.map(c => c.flips[q.sound.outputs[0]]), levels: got.map(c => [...c.levels.slice(0, c.edges)])}));
})();
"""


@need("node")
def test_the_page_plays_what_the_play_command_writes(synth):
    """A counter as a tone generator: samples, levels and notes against verify/sound.py, before and after a pause."""
    _, r = synth("counter")
    d, nid = r.design, chipsim.numbering(r.design)
    c = next(b for b in d.blocks if b.type == "ripple_counter").members
    said, rate, hz = dict(clock=c["clock"], outputs=[c["bits"][-1]]), 6000, 500.0 * 2 ** len(c["bits"])
    job = dict(vdd=nid[d.vdd], gnd=nid[d.gnd], rate=rate, first=6, then=4, sound=dict(clock=nid[said["clock"]], hz=hz, pulse=None, outputs=[nid[said["outputs"][0]]]),
               devices=[dict(gate=nid[t.gate], a=nid[t.source], b=nid[t.drain], nmos=t.type == "nmos", w=float(t.w), l=float(t.l)) for t in d.transistors])
    p = subprocess.run(["node", "-e", LISTEN, str(chipsim.VIEWER)], input=json.dumps(job), capture_output=True, text=True, timeout=60)
    assert p.returncode == 0, p.stderr
    got = json.loads(p.stdout)
    assert got["made"] == 6 and got["runs"] == [1] * 6 + [2] * 4                                 # never more than was allowed
    want = sound.record(d, said["clock"], said["outputs"], hz=hz, seconds=11 / 30, compiled=False)
    level = np.zeros(got["ticks"][-1] + 1, int)
    for e, v in want.pads[0]:
        level[e:] = v
    assert [q for part in got["levels"] for q in part] == level[1:].tolist()
    assert got["flips"][-1] == int(np.abs(np.diff(level)).sum())
    assert got["ticks"] == np.cumsum(got["edges"]).tolist()
    first = np.concatenate(got["samples"][:6])
    t = np.arange(len(first) + 1) * 2 * hz / rate
    area = np.interp(t, np.arange(len(level) + 1), np.r_[0, np.cumsum(level)])
    mean = np.diff(area) / (2 * hz / rate)
    slow, m = 2 * np.pi * 20 / rate, mean[0]
    for x, y in zip(mean, first):
        m += slow * (x - m)
        assert abs(x - m - y) < 1e-5
    assert {round(n["hz"]) for part in got["notes"] for n in part} == {500}


def test_sound_is_offered_only_if_its_nets_are_named(synth, tmp_path):
    _, r = synth("counter")
    d, nid = r.design, chipsim.numbering(r.design)
    a, b = [n for n in d.nets if n.id not in (d.vdd, d.gnd)][:2]

    class Named:
        clock = {"net": a.name, "hz": 1000, "outputs": [b.name]}
    chipsim.write_program(d, Named, tmp_path)
    assert load(tmp_path / "sound.js") == dict(clock=nid[a.id], hz=1000.0, pulse=None, outputs=[nid[b.id]])
    assert {f.name for f in tmp_path.iterdir()} == {"sound.js", "board.js"} | {f.name for f in chipsim.VIEWER.iterdir() if f.suffix in (".html", ".js")}
    assert load(tmp_path / "board.js") is None             # nobody has drawn one yet
    for clock in (None, {"net": a.name}, {"net": "nowhere", "hz": 1000, "outputs": [b.name]}):
        Named.clock = clock
        chipsim.write_program(d, Named, tmp_path)
        assert load(tmp_path / "sound.js") is None
