// Write other melodies into the ROM of the extracted UM66T and compare what its transistors play with what was written.
//
//     node benchmarks/um66t_melodies.js projects/um66t-19l/output/chipsim [number of random melodies] [first seed]
//
// The ROM is changed as in the browser page: by moving the metal of single gates in the drawing. Random melodies use random
// notes of the whole range, up to 14 of them, so that the chip has to be tuned again as well.
"use strict";
const fs = require("fs"), path = require("path"), {Worker, isMainThread, workerData, parentPort} = require("worker_threads"), V = path.join(__dirname, "../desiliconizer/backends/chipsim_viewer");
const {Circuit} = require(V + "/circuit.js"), {Melody} = require(V + "/melody.js"), {SwitchSim} = require(V + "/sim.js"), {Voice} = require(V + "/player.js");

function load(folder) {
  const q = n => new Function(fs.readFileSync(path.join(folder, n + ".js"), "utf8") + `;return ${n};`)(), [layout, transdefs, chip, program, sound] = ["layout", "transdefs", "chip", "program", "sound"].map(q);
  return {layout, transdefs, chip, program, sound};
}

function random(seed) { let s = seed * 7919 + 1; return n => { s = (s * 48271) % 2147483647; return s % n; }; }
function invent(seed, tune) {
  const r = random(seed), [low, high] = tune.range, pool = Array.from({length: 5 + r(10)}, () => low + r(Math.min(high, 88) - low + 1)), out = [];
  while (out.length < 60) { const q = r(9) ? pool[r(pool.length)] : null; if (!out.length || q !== out[out.length - 1].midi) out.push({midi: q, length: 1 + r(tune.longest)}); }
  return Melody.text(out);
}

// the notes that the pads give, as [start in units, length in units, hertz]
function play({chip, program, sound}, c, units) {
  const s = new SwitchSim(c.devices, chip.vdd, chip.gnd), v = new Voice(s, sound, 6000), out = [];
  v.powerOn();
  while (v.ticks < (units + 1.5) * program.unit) for (const n of v.chunk().notes) { const o = out[out.length - 1]; if (o && o.start === n.start) Object.assign(o, n); else out.push(n); }
  return out.map(n => [n.start / program.unit, (n.end - n.start) / program.unit, n.hz]);
}

function check(q, name, text, hz = q.sound.hz) {
  const tune = new Melody(q.program, q.sound.hz, q.layout.cells.map(c => c[8])), c = new Circuit(q.layout, q.transdefs, q.chip, tune);
  tune.hz = hz;
  const e = tune.encode(text, {});
  c.edit({op: "melody", text, hz});
  const heard = play({...q, sound: {...q.sound, hz}}, c, e.units), want = tune.decode(c.bits).slice(0, e.used), first = heard.length ? heard[0][0] : 0;
  let at = -want.slice(0, want.findIndex(n => n.midi !== null)).reduce((s, n) => s + n.length, 0), right = 0, worst = 0, k = 0;
  const notes = want.filter(n => n.midi !== null).length;
  for (const n of want) {
    const h = heard.find(h => Math.abs(h[0] - first - at - 0) < 0.15);
    if (n.midi !== null) { const off = h ? Math.abs(1200 * Math.log2(h[2] / Melody.hz(n.midi))) : 1e9; if (h && Math.abs(h[1] - n.length) < 0.2 && off < 50) { right++; worst = Math.max(worst, off); } k++; }
    at += n.length;
  }
  return {name, notes, right, heard: heard.filter(h => h[0] - first < at - 0.5).length, tuned: e.tuned, worst: Math.round(worst)};
}

module.exports = {load, invent, play};
if (!isMainThread) { const {folder, name, text, hz} = workerData; parentPort.postMessage(check(load(folder), name, text, hz)); } else if (require.main === module) {
  const [folder, n = 8, seed = 1] = process.argv.slice(2), q = load(folder), tune = new Melody(q.program, q.sound.hz, q.layout.cells.map(c => c[8]));
  const jobs = [["as made", Melody.text(tune.decode(tune.on_die))], ...Object.entries(Melody.EXAMPLES).map(([k, v]) => [k, v.text, v.hz]), ...Array.from({length: +n}, (_, i) => [`random ${+seed + i}`, invent(+seed + i, tune)])];
  let all = [0, 0], bad = 0, left = jobs.length;
  const next = () => {
    const j = jobs.shift();
    if (!j) return;
    new Worker(__filename, {workerData: {folder: path.resolve(folder), name: j[0], text: j[1], hz: j[2]}}).on("message", r => {
      console.log(`${r.name}: ${r.right} of ${r.notes} notes right, ${r.heard} heard, ${r.tuned} tones tuned, at most ${r.worst} cents off`);
      all = [all[0] + r.right, all[1] + r.notes]; if (r.right !== r.notes || r.heard !== r.notes) bad++;
      if (!--left) { console.log(`all: ${all[0]} of ${all[1]} notes right`); process.exitCode = bad ? 1 : 0; } else next();
    });
  };
  for (let i = 0; i < 6; i++) next();
}
