// Draws the layout coloured by the state of the simulator, and lets you run, inspect and force nets.
// `page` is what the editor (editor.js) and the melody (roll.js) work with.
"use strict";
const page = (() => {
  const $ = q => document.querySelector(q), H = chip.height, W = chip.width;
  const C = {high: "#ffb52e", low: "#3f7fd0", loose: "#7b7f8a", fight: "#ff4f9a", busy: "#f3e3b3", metal: "#93a1b8", n: "#2f9a62", p: "#b04c8b", railHigh: "#8a6a2c", railLow: "#2b4668", still: "#3a3f49", pick: "#ffffff"};
  const KEEP = 600;
  // pages written before there was a standard drawing have no layout.js: they show the shapes from the photo and cannot be edited
  const circuit = typeof layout === "undefined" ? null
    : new Circuit(layout, transdefs, chip, typeof program !== "undefined" && program && sound ? new Melody(program, sound.hz, layout.cells.map(c => c[8])) : null);
  const first = devicesOf(transdefs, chip);                                    // as read, before any edit
  let devices = circuit ? circuit.devices : first, voice = sound && {...sound};
  let sim, clock = null, ticks, moved, flips, last, hist, holds, running = false, dirty = true, stale = true, picked = null, view = null, carry = 0;
  const pinned = new Set();
  const player = sound ? new Player(devices, chip, voice) : null;
  let listening = false, begun = false, heard = null, busy = null, whole = true;       // begun: the chip had its power-on pulse; heard: the piece of sound that is out now

  // ---- names
  const isRail = n => n === chip.vdd || n === chip.gnd;
  const label = new Map();
  for (const [k, n] of Object.entries(nodenames)) if (k !== "vcc") label.set(n, k);
  const drawn = typeof sheets === "undefined" ? {} : sheets.names, plainly = t => t.startsWith("~{") ? "/" + t.slice(2, -1) : t;           // names of the schematic
  for (const [n, t] of Object.entries(drawn)) if (+n > 0 && !isRail(+n)) label.set(+n, plainly(t));
  const name = n => label.get(n) || (n > chip.nets ? "new" + (n - circuit.top) : "n" + n);

  // ---- shapes as read from the photo: one path per net and layer, in image pixels (the files have y up)
  const raw = new Map();
  function traced(n, k, s, from) {
    let e = raw.get(n);
    if (!e) raw.set(n, e = {metal: null, n: null, p: null, box: [1e9, 1e9, -1e9, -1e9]});
    const p = e[k] || (e[k] = new Path2D()), b = e.box;
    for (let i = from; i < s.length; i += 2) {
      const x = s[i], y = H - s[i + 1];
      i === from ? p.moveTo(x, y) : p.lineTo(x, y);
      if (x < b[0]) b[0] = x; if (y < b[1]) b[1] = y; if (x > b[2]) b[2] = x; if (y > b[3]) b[3] = y;
    }
    p.closePath();
  }
  const rawWell = new Path2D();
  for (const s of chip.well) { for (let i = 0; i < s.length; i += 2) i ? rawWell.lineTo(s[i], H - s[i + 1]) : rawWell.moveTo(s[i], H - s[i + 1]); rawWell.closePath(); }
  const inWell = document.createElement("canvas").getContext("2d");
  for (const s of [...segdefs, ...chip.rails]) traced(s[0], s[1] === 0 ? "metal" : inWell.isPointInPath(rawWell, s[2] + 1, H - s[3] + 1) ? "n" : "p", s, 2);

  // ---- the same with standard parts: boxes in grid units, and one outline around all that belongs together
  const unit = circuit ? layout.unit : 1, origin = circuit ? layout.origin : [0, 0], um = circuit && layout.um ? unit * layout.um : null;
  const toPx = b => [origin[0] + unit * b[0], origin[1] + unit * b[1], origin[0] + unit * b[2], origin[1] + unit * b[3]];
  let clean = new Map(), cache = new Map(), well = null, contacts = null, jumpers = [];
  function build() {
    clean = new Map(); contacts = new Path2D(); jumpers = [];
    const old = cache, wet = []; cache = new Map();
    for (const p of circuit.parts.values()) {
      if (p.k === "f") { if (p.nmos) wet.push(p.box); continue; }
      const n = circuit.netOf.get(p.id), b = p.box;
      if (p.k === "c") contacts.rect(b[0] + 0.45, b[1] + 0.45, b[2] - b[0] - 0.9, b[3] - b[1] - 0.9);
      if (p.k === "j") { jumpers.push([n, p]); continue; }
      let e = clean.get(n);
      if (!e) clean.set(n, e = {metal: [], n: [], p: [], box: [1e9, 1e9, -1e9, -1e9]});
      if (p.k !== "c") e[p.k === "m" ? "metal" : p.n ? "n" : "p"].push(p);
      if (p.k === "d" && (p.n ? n !== chip.vdd : n === chip.gnd)) wet.push(b);
      const x = e.box; if (b[0] < x[0]) x[0] = b[0]; if (b[1] < x[1]) x[1] = b[1]; if (b[2] > x[2]) x[2] = b[2]; if (b[3] > x[3]) x[3] = b[3];
    }
    const path = (k, list) => {
      const key = k + list.map(p => p.id + p.box).join();
      cache.set(key, old.get(key) || outline(list.map(p => p.box)));
      return cache.get(key);
    };
    for (const e of clean.values()) { for (const k of ["metal", "n", "p"]) e[k] = e[k].length ? path(k, e[k]) : null; e.px = toPx(e.box); }
    well = outline(wet.map(b => [Math.floor((b[0] - 6) / 8) * 8, Math.floor((b[1] - 6) / 8) * 8, Math.ceil((b[2] + 6) / 8) * 8, Math.ceil((b[3] + 6) / 8) * 8]));
  }

  // ---- what depends on the list of transistors
  let boxes, uses;
  const use = n => uses.get(n) || uses.set(n, {gate: [], end: []}).get(n), standard = () => !!circuit && $("#style").value === "standard";
  const rawBoxes = new Map(transdefs.map((t, i) => [t[0], chip.devices[i][5]])), evidence = new Map(transdefs.map((t, i) => [t[0], chip.devices[i]]));
  function wire() {
    uses = new Map();
    devices.forEach((t, i) => { use(t.gate).gate.push(i); use(t.a).end.push(i); if (t.b !== t.a) use(t.b).end.push(i); });
    boxes = standard() ? circuit.boxes.map(q => q.map(toPx)) : devices.map(d => rawBoxes.get(d.name) || []);
  }
  const shapeBox = n => standard() ? (clean.get(n) || {}).px : (raw.get(n) || {}).box;
  let photo = null;
  if (chip.photo) { photo = new Image(); photo.onload = () => { dirty = true; }; photo.src = chip.photo.file; } else $("#photorow").hidden = true;

  // ---- simulation
  function record() {
    const v = Uint8Array.from(sim.v);
    if (last) for (let n = 0; n < v.length; n++) if (v[n] !== last[n]) { moved[n] = ticks; flips[n]++; }
    last = v; hist.push(v); if (hist.length > KEEP) hist.shift();
  }
  function reset() {
    sim = new SwitchSim(devices, chip.vdd, chip.gnd);
    ticks = 0; last = null; hist = []; moved = new Float64Array(sim.n).fill(-1e9); flips = new Uint32Array(sim.n);
    if (clock !== null) sim.drive([[clock, 0]]);
    record(); stale = dirty = true;
  }
  // the sound comes from a second simulator that runs at the speed of the chip; this one shows its states
  function listen(on) {
    if (!player || on === listening) return;
    if (on) {
      setRun(false);
      if (isRail(voice.clock)) return say("The clock of the chip is tied to a supply, so it stands still.", true);
      const fresh = !begun || clock !== voice.clock;
      if (fresh) { setClock(voice.clock); begun = true; if (voice.pulse !== null && !isRail(voice.pulse)) sim.forced.set(voice.pulse, 0); }
      if ($("#notes").hidden) { $("#notes").hidden = false; if (whole) frame([0, 0, W, H]); }
      listening = true;
      player.start(fresh ? null : {v: sim.v, forced: [...sim.forced], undefined: [...sim.undefined], ticks, flips}, traces());
    } else {
      listening = false; heard = busy = null;
      player.stop();
      sim.load(sim.v, sim.forced, sim.undefined);
      last = Uint8Array.from(sim.v); hist = [last];
    }
    $("#listen").textContent = on ? "Pause" : "Listen"; $("#listen").classList.toggle("on", on); $("#busykey").hidden = !on;
    stale = dirty = true;
  }
  function follow() {
    const c = player.due();
    if (!c) return;
    busy = new Uint8Array(sim.n);
    for (let n = 0; n < sim.n; n++) { const k = c.flips[n] - flips[n]; if (k) moved[n] = c.ticks; if (k > 6) busy[n] = 1; }
    sim.v.set(c.v); sim.forced.set(clock, c.v[clock]); sim.undefined = new Set(c.undefined);
    flips = c.flips; ticks = c.ticks; heard = c; stale = dirty = true;
  }
  function restart() { const on = listening; listen(false); begun = false; if (player) player.notes = []; reset(); listen(on); }
  function tick() {
    ticks++;
    sim.drive(clock === null ? [] : [[clock, 1 - sim.v[clock]]]);
    record(); stale = dirty = true;
  }
  function soundNote() { $("#soundnote").textContent = `Not a recording: the transistors run at the speed of the chip while you listen. Pitch and tempo follow from the clock of ${voice.hz} Hz, which was ${voice.hz === sound.hz ? "given by hand" : "set with the melody"}.`; }
  // the circuit was edited: a new simulator goes on from the levels of the old one
  function rebuild() {
    const on = listening, old = sim, had = {moved, flips}, {fresh} = circuit, now = n => circuit.current(n);
    listen(false);
    const stop = running; if (stop) running = false;
    devices = circuit.devices; build(); wire();
    const hz = circuit.text ? circuit.text.hz : sound && sound.hz;
    if (sound) voice = {...sound, hz, clock: now(sound.clock), pulse: sound.pulse === null ? null : now(sound.pulse), outputs: sound.outputs.map(now)};
    sim = new SwitchSim(devices, chip.vdd, chip.gnd);
    const v = new Uint8Array(sim.n); moved = new Float64Array(sim.n).fill(-1e9); flips = new Uint32Array(sim.n);
    for (let n = 0; n < sim.n; n++) { const q = n < old.n && !fresh.has(n) ? n : fresh.has(n) && fresh.get(n) > 0 ? now(fresh.get(n)) : n; if (q < old.n) { v[n] = old.v[q]; moved[n] = had.moved[q]; flips[n] = had.flips[q]; } }
    v[chip.vdd] = 1; v[chip.gnd] = 0;
    const forced = new Map([...old.forced].map(([n, q]) => [now(n), q]).filter(([n]) => !isRail(n) && n < sim.n));
    if (clock !== null) { clock = isRail(now(clock)) ? null : now(clock); if (clock === null) $("#clock").value = ""; }
    sim.load(v, forced, []);
    sim.settle(devices.flatMap(d => [d.a, d.b]).filter(n => !isRail(n)).filter(((seen) => n => !seen.has(n) && seen.add(n))(new Set())));
    last = Uint8Array.from(sim.v); hist = [last];
    if (player) { const other = player.sound.hz !== hz; player.change(devices, voice); if (other) { begun = false; player.notes = []; } }
    if (picked) { const p = picked; picked = null; if (p.name) { const i = devices.findIndex(d => d.name === p.name); if (i >= 0) picked = {device: i, name: p.name}; } else if (p.part && circuit.parts.has(p.part)) picked = {net: circuit.netOf.get(p.part), part: p.part}; if (!picked) pick(null); }
    under = []; stale = dirty = true;
    if (stop) running = true;
    if (on) listen(true);
    if (sound) soundNote();
    title();
  }
  const rate = () => Math.round(2 * Math.pow(10, $("#speed").value / 100 * 3.7));           // clock edges per second

  // ---- drawing
  const cv = $("#die canvas"), g = cv.getContext("2d"), sc = $("#scope canvas"), sg = sc.getContext("2d"), probe = document.createElement("canvas").getContext("2d");
  function fit(c, x) {
    const r = c.getBoundingClientRect(), k = window.devicePixelRatio || 1, w = Math.round(r.width * k), h = Math.round(r.height * k);
    if (c.width !== w || c.height !== h) { c.width = w; c.height = h; }
    x.setTransform(1, 0, 0, 1, 0, 0); x.clearRect(0, 0, w, h);
    return {w, h, k};
  }
  function frame(b, room = 0.06) {
    const r = cv.getBoundingClientRect(), w = b[2] - b[0], h = b[3] - b[1], s = Math.min(r.width / w, r.height / h) * (1 - room);
    view = {s, x: r.width / 2 - s * (b[0] + b[2]) / 2, y: r.height / 2 - s * (b[1] + b[3]) / 2}; dirty = true;
    whole = b[2] - b[0] === W && b[3] - b[1] === H;
  }
  const around = b => { const m = Math.max(150, 0.08 * Math.max(b[2] - b[0], b[3] - b[1])); frame([b[0] - m, b[1] - m, b[2] + m, b[3] + m]); };
  function colour(n, layer) {
    if ($("#paint").value === "layers") return C[layer];
    if (n >= sim.n || n <= 0) return C.loose;                                 // metal that leads nowhere
    if (isRail(n)) return n === chip.vdd ? C.railHigh : C.railLow;
    if ($("#active").checked && ticks - moved[n] > (heard ? 2 * heard.edges : 64)) return C.still;
    if (busy && busy[n]) return C.busy;                                      // a random moment of it would only flicker
    return holds[n] >= 3 ? C.fight : holds[n] === 2 ? C.loose : sim.v[n] ? C.high : C.low;
  }
  let covered = false, marked = [];                                            // another view lies over the layout; places pointed out by it
  let tool = null, extra = [];                                                // of the editor: how it takes the pointer, and what else it draws
  function draw() {
    if (!view) frame([0, 0, W, H]);
    const {w, h, k} = fit(cv, g), s = view.s * k, x0 = -view.x / view.s, y0 = -view.y / view.s, x1 = x0 + w / s, y1 = y0 + h / s, std = standard();
    const seen = b => b[0] < x1 && b[2] > x0 && b[1] < y1 && b[3] > y0, on = q => $(q).checked, ph = photo && photo.complete ? $("#photo").value / 100 : 0;
    g.setTransform(s, 0, 0, s, view.x * k, view.y * k);
    g.fillStyle = "#191c21"; g.fillRect(0, 0, W, H);
    if (ph) { g.globalAlpha = ph; g.drawImage(photo, 0, 0, W, H); g.globalAlpha = 1; }
    const u = std ? s * unit : s, px = k / u, ink = 1 - 0.55 * ph, shapes = std ? clean : raw, fine = std && u / k > 0.9;                   // px: one pixel of the screen
    if (std) g.setTransform(u, 0, 0, u, (view.x + view.s * origin[0]) * k, (view.y + view.s * origin[1]) * k);
    if (!ph) { g.fillStyle = "#20262a"; g.fill(std ? well : rawWell); }
    g.lineJoin = "miter"; g.lineWidth = px;
    for (const [keys, alpha] of [[["n", "p"], 0.5], [["metal"], 0.72]]) {
      if (!on(keys[1] ? "#diff" : "#metal")) continue;
      for (const rails of [true, false]) for (const [n, e] of shapes) {
        if (isRail(n) !== rails || !seen(std ? e.px : e.box)) continue;
        for (const key of keys) {
          if (!e[key]) continue;
          const c = colour(n, key);
          g.globalAlpha = alpha * ink * (rails && ph ? 0.4 : 1); g.fillStyle = c; g.fill(e[key]);
          if (fine) { g.globalAlpha = 0.95 * ink; g.strokeStyle = keys[1] ? C[key] : c; g.stroke(e[key]); }
        }
      }
    }
    if (on("#chan")) channels(std, u, px, x0, y0, x1, y1);
    if (fine && u / k > 1.4 && on("#metal") && on("#diff")) { g.globalAlpha = 0.85; g.fillStyle = "#12151a"; g.fill(contacts); }
    g.globalAlpha = 1; g.lineJoin = "round";
    for (const [n, p] of std ? jumpers : []) { g.strokeStyle = "#14161a"; g.lineWidth = 2.6; line(p.pts); g.strokeStyle = colour(n, "p") === C.p ? "#ff9d3b" : colour(n, "p"); g.lineWidth = 1.4; line(p.pts); for (const q of [p.pts[0], p.pts[p.pts.length - 1]]) { g.beginPath(); g.arc(q[0], q[1], 1.4, 0, 7); g.fillStyle = "#ffffff"; g.fill(); } }
    if (picked) {
      g.strokeStyle = C.pick; g.lineWidth = 2.2 * px;
      const e = shapes.get(picked.net), p = picked.part && circuit.parts.get(picked.part);
      if (picked.device === undefined && e) for (const q of [e.n, e.p, e.metal]) if (q) g.stroke(q);
      if (picked.device !== undefined) for (const b of std ? circuit.boxes[picked.device] : boxes[picked.device]) g.strokeRect(b[0], b[1], b[2] - b[0], b[3] - b[1]);
      if (std && p) { if (p.k === "j") line(p.pts); else { g.fillStyle = "#ffffff"; g.globalAlpha = 0.35; g.fillRect(p.box[0], p.box[1], p.box[2] - p.box[0], p.box[3] - p.box[1]); g.globalAlpha = 1; } }
    }
    if (std) for (const f of extra) f(g, px, u / k);
    g.setTransform(s, 0, 0, s, view.x * k, view.y * k);
    const cur = chip.blocks[$("#block").value];
    for (const b of marked) { g.strokeStyle = "#ffffff"; g.lineWidth = 2 / view.s; g.strokeRect(b[0] - 10, b[1] - 10, b[2] - b[0] + 20, b[3] - b[1] + 20); }
    if (cur && !marked.length) { g.strokeStyle = "#cfd6e4"; g.setLineDash([8 / view.s, 6 / view.s]); g.lineWidth = 1.5 / view.s; g.strokeRect(cur.box[0] - 14, cur.box[1] - 14, cur.box[2] - cur.box[0] + 28, cur.box[3] - cur.box[1] + 28); g.setLineDash([]); }
  }
  function line(pts) { g.beginPath(); pts.forEach((q, i) => i ? g.lineTo(q[0], q[1]) : g.moveTo(q[0], q[1])); g.stroke(); }
  function channels(std, u, px, x0, y0, x1, y1) {
    const open = new Path2D(), shut = new Path2D(), both = new Path2D(), n = new Path2D(), p = new Path2D(), m = std ? 0.5 : 3;
    devices.forEach((t, i) => {
      const q = busy && busy[t.gate] ? both : sim.v[t.gate] === (t.nmos ? 1 : 0) ? open : shut;
      boxes[i].forEach((c, j) => {
        if (c[0] > x1 || c[2] < x0 || c[1] > y1 || c[3] < y0) return;
        const b = std ? circuit.boxes[i][j] : c;
        q.rect(b[0] + m, b[1] + m, b[2] - b[0] - 2 * m, b[3] - b[1] - 2 * m); (t.nmos ? n : p).rect(b[0], b[1], b[2] - b[0], b[3] - b[1]);
      });
    });
    if ($("#paint").value === "layers") { g.globalAlpha = 0.85; g.fillStyle = "#54d18f"; g.fill(n); g.fillStyle = "#e57fc4"; g.fill(p); return; }
    g.globalAlpha = 0.8; g.fillStyle = "#fff6df"; g.fill(open); g.fillStyle = "#8d887c"; g.fill(both); g.globalAlpha = 0.62; g.fillStyle = "#0c0e12"; g.fill(shut);
    if (std && 1 / px > 1.2) { g.globalAlpha = 1; g.lineWidth = 1.2 * px; g.strokeStyle = "#54d18f"; g.stroke(n); g.strokeStyle = "#e57fc4"; g.stroke(p); }
  }
  function traces() {
    const b = chip.blocks[$("#block").value], a = [];
    if (clock !== null) a.push(clock);
    if (listening) for (const q of voice.outputs) if (!a.includes(q)) a.push(q);
    if (b) for (const q of b.bits) if (!a.includes(q)) a.push(q);
    for (const q of pinned) if (!a.includes(q)) a.push(q);
    if (picked && picked.net !== undefined && !isRail(picked.net) && !a.includes(picked.net)) a.push(picked.net);
    return a;
  }
  function drawScope() {
    const {w, h, k} = fit(sc, sg), a = traces(), left = 150 * k, row = Math.min((h - 10 * k) / Math.max(a.length, 1), 24 * k), dx = (w - left - 12 * k) / KEEP;
    if (listening) {
      if (!heard) return;
      if (a.join() !== heard.nets.join()) player.setNets(a);
    }
    const {count, at} = listening ? heardLevels() : {count: hist.length, at: (n, j) => hist[j][n]};
    sg.font = `${Math.min(12 * k, row * 0.8)}px system-ui, sans-serif`; sg.textBaseline = "middle";
    a.forEach((n, i) => {
      const y = 5 * k + row * i, hi = y + row * 0.18, lo = y + row * 0.8;
      sg.fillStyle = "#c4cad6"; sg.fillText(name(n), 10 * k, y + row / 2, left - 18 * k);
      sg.strokeStyle = n === clock ? "#8fc0ff" : C.high; sg.lineWidth = 1.3 * k; sg.beginPath();
      for (let j = 0, y0; j < count; j++) { const p = at(n, j) ? hi : lo, x = left + j * dx; j ? (sg.lineTo(x, y0), sg.lineTo(x, p)) : sg.moveTo(x, p); y0 = p; }
      if (count) sg.lineTo(left + count * dx, at(n, count - 1) ? hi : lo);
      sg.stroke();
    });
  }

  // a stretch of the sound that starts where the first pad rises, so that the picture stands still
  function heardLevels() {
    const {nets, levels, width, edges} = heard, row = new Map(nets.map((n, k) => [n, k * width])), pad = row.get(voice.outputs[0]), room = Math.max(edges - KEEP, 1);
    let from = 1;
    while (pad !== undefined && from < room && !(levels[pad + from] && !levels[pad + from - 1])) from++;
    if (pad === undefined || from === room) from = 0;
    return {count: Math.min(KEEP, edges - from), at: (n, j) => row.has(n) ? levels[row.get(n) + from + j] : 0};
  }
  const SPAN = 12;                                                                         // seconds of notes in view
  function drawNotes() {
    if ($("#notes").hidden) return;
    const c = $("#notes canvas"), x = c.getContext("2d"), {w, h, k} = fit(c, x), perSecond = 2 * voice.hz, now = ticks / perSecond, right = Math.max(now, SPAN), left = 14 * k, wide = w - left - 14 * k;
    const all = player.notes, height = q => 12 * Math.log2(q.hz / 440);
    let lo = 1e9, hi = -1e9;
    for (const q of all) { lo = Math.min(lo, height(q)); hi = Math.max(hi, height(q)); }
    if (hi - lo < 12) { const m = (lo + hi) / 2; lo = m - 6; hi = m + 6; }
    x.font = `${12 * k}px system-ui, sans-serif`; x.textBaseline = "bottom";
    const px = t => left + (t - right + SPAN) / SPAN * wide;
    for (let i = all.length - 1; i >= 0; i--) {
      const q = all[i], a = Math.max(px(q.start / perSecond), left), b = px(Math.min(q.end / perSecond, now)), y = h - 12 * k - (height(q) - lo) / (hi - lo) * (h - 42 * k), current = q === playing();
      if (b < left) break;
      x.fillStyle = current ? C.high : "#5f86b8"; x.fillRect(a, y - 4 * k, Math.max(b - a, 2 * k), 8 * k);
      x.fillStyle = current ? "#ffffff" : "#c4cad6"; if (px(q.start / perSecond) >= left) x.fillText(Player.note(q.hz), a, y - 6 * k);
    }
  }
  const playing = () => { const q = player.notes[player.notes.length - 1]; return listening && q && ticks - q.end < 4 * voice.hz / q.hz + (heard ? heard.edges : 0) ? q : null; };
  function drawSound() {
    if (!player) return;
    drawNotes();
    const q = playing();
    put($("#tone"), q ? `${Player.note(q.hz)} <span class="dim">${Math.round(q.hz)} Hz</span>` : "");
    put($("#played"), begun && (listening || player.notes.length) ? `${(ticks / (2 * voice.hz)).toFixed(1)} s, ${player.notes.length} notes.`
      + (listening && player.slow ? " <b>This computer is too slow for the speed of the chip, so the sound has gaps.</b>" : "") : "");
  }

  // ---- side panel
  const esc = s => String(s).replace(/[&<>"]/g, c => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;"}[c]));
  const lamp = n => `<span class="lamp ${holds[n] >= 3 ? "fight" : holds[n] === 2 ? "loose" : sim.v[n] ? "h" : ""}"></span>`;
  const link = (n, text) => `<a href="#" data-net="${n}">${esc(text || name(n))}</a>`;
  const put = (el, html) => { if (el._html !== html) { el.innerHTML = html; el._html = html; } };     // so a click is not lost to a redraw
  const WHY = {undriven: "It drives gates, but nothing drives it: a wire was missed, or it is an input.", half: "Only its pull-up or only its pull-down was found.",
               conflict: "Power and ground can both reach it: something here was read wrongly.", input: "It comes in through a pass gate and nothing drives it."};
  function panel() {
    let live = 0; for (let n = 0; n < sim.n; n++) if (!isRail(n) && flips[n]) live++;
    put($("#count"), `${ticks} clock edges. <b>${live}</b> of ${chip.nets - 2} nets have moved.` + (sim.undefined.size ? ` ${sim.undefined.size} never settle.` : ""));
    const b = chip.blocks[$("#block").value];
    let t = "";
    if (b && b.bits.length) {
      t = `<table><tr><th>Net</th><th>Level</th><th>Changes</th>${b.type === "ripple_counter" ? '<th title="Half as many as the stage before it, or the clock">Expected</th>' : ""}</tr>`;
      b.bits.forEach((q, i) => {
        const exp = flips[i ? b.bits[i - 1] : b.clock] / 2;                 // a stage halves what comes in
        t += `<tr data-net="${q}"><td>${esc(name(q))}</td><td>${lamp(q)} ${sim.v[q]}</td><td>${flips[q]}</td>${b.type === "ripple_counter" ? `<td>${sim.forced.has(q) ? "forced" : Math.floor(exp) + (exp % 1 ? " or " + Math.ceil(exp) : "")}</td>` : ""}</tr>`;
      });
      t += "</table>";
    }
    if (b) t += `<p class="dim">Confidence ${b.conf.toFixed(2)}${b.clock ? `, clock ${link(b.clock)}` : ""}</p>`;
    put($("#bits"), t);
    put($("#more"), picked ? append.map(f => f(picked)).join("") : "");
    if (!picked) return;
    const said = describe.map(f => f(picked)).find(q => q);
    if (said) return put($("#pick"), said);
    if (picked.device !== undefined) {
      const i = picked.device, d = devices[i], e = evidence.get(d.name), size = q => um ? `${(q * layout.um).toFixed(1)} µm` : `${q.toFixed(0)} px`, on = sim.v[d.gate] === (d.nmos ? 1 : 0);
      put($("#pick"), `<p><b>${d.name}</b>, ${d.nmos ? "NMOS" : "PMOS"}, ${on ? "conducting" : "off"}</p><table><tr><td>Gate</td><td>${lamp(d.gate)} ${link(d.gate)}</td></tr><tr><td>Ends</td><td>${lamp(d.a)} ${link(d.a)} &nbsp; ${lamp(d.b)} ${link(d.b)}</td></tr>`
        + `<tr><td>W / L</td><td>${size(d.w)} / ${size(d.l)}</td></tr><tr><td>Evidence</td><td>${e ? `${esc(e[2])} ${e[3].toFixed(2)}` : "drawn by hand"}</td></tr></table>${e ? `<p class="dim">${esc(e[4])}</p>` : ""}`);
      return;
    }
    const n = picked.net, u = use(n), nowhere = !u.gate.length && !u.end.length;
    if (nowhere || n >= sim.n) return put($("#pick"), `<p><b>${esc(name(n))}</b>: no transistor is connected to it.</p>`);
    const rail = isRail(n), f = sim.forced.get(n), few = (a, fn) => a.slice(0, 12).map(fn).join(", ") + (a.length > 12 ? ` and ${a.length - 12} more` : "");
    const dev = i => `<a href="#" data-dev="${i}">${devices[i].name}</a>`, pull = u.end.filter(i => sim.v[devices[i].gate] === (devices[i].nmos ? 1 : 0));
    let q = `<p><b>${esc(name(n))}</b>${label.has(n) && !rail ? ` (n${n})` : ""}: ${rail ? "supply" : `${lamp(n)} ${sim.v[n] ? "high" : "low"}, ` + ["", "driven", "driven by nothing now", "power and ground at once", "never settles"][holds[n]]}</p>`;
    if (!rail) {
      q += `<div class="row"><button data-set="1" class="${f === 1 && n !== clock ? "on" : ""}">Force high</button><button data-set="0" class="${f === 0 && n !== clock ? "on" : ""}">Force low</button><button data-set="x" ${f === undefined ? "disabled" : ""}>Release</button></div>`
        + `<div class="row"><button data-set="clock">Use as clock</button><button data-set="pin">${pinned.has(n) ? "Remove trace" : "Keep trace"}</button></div>`;
      for (const [k, text] of Object.entries(WHY)) if (chip.notes[k].includes(n)) q += `<p>${text}</p>`;
      q += `<p>Conducting now: ${pull.length ? few(pull, dev) : "none"}</p>`;
    }
    put($("#pick"), q + `<p>Switches ${u.gate.length ? few(u.gate, dev) : "no transistor"}</p><p>Ends of ${u.end.length ? few(u.end, dev) : "no transistor"}</p>`);
  }
  const describe = [], append = [];                                           // more to say about a selection: instead of, or after what stands here
  const chosen = [];                                                          // who wants to know what is selected
  function pick(p, move) {
    if (p && p.device !== undefined) p = {device: p.device, name: devices[p.device].name};
    picked = p; dirty = true;
    marked = [];
    if (p && move) { const e = p.device !== undefined ? boxes[p.device][0] : shapeBox(p.net); if (e) around(e); }
    if (!p) put($("#pick"), `<p class="dim">${covered ? "Click a part of the drawing." : "Click a wire or a transistor."}</p>`);
    for (const f of chosen) f(p);
    if (p) requestAnimationFrame(() => $("#edit").scrollIntoView({block: "nearest"}));            // after the panel is filled
  }
  function setClock(n) {
    listen(false); begun = false;
    if (clock !== null) sim.release(clock);
    clock = n;
    const s = $("#clock");
    if (n !== null && ![...s.options].some(o => +o.value === n && o.value !== "")) s.add(new Option(name(n), n));
    s.value = n === null ? "" : n; reset();
  }

  // ---- what lies under a point: device first, then metal, then diffusion; clicking again goes one deeper
  let under = [];
  function at(px, py) {
    const x = (px - view.x) / view.s, y = (py - view.y) / view.s, out = [], hit = [];
    if (standard()) return circuit.at(...grid(px, py)).filter(q => q.device !== undefined ? $("#chan").checked : $(q.part && circuit.parts.get(q.part).k === "d" ? "#diff" : "#metal").checked);
    if ($("#chan").checked) boxes.forEach((q, i) => { if (q.some(b => x >= b[0] && x <= b[2] && y >= b[1] && y <= b[3])) out.push({device: i}); });
    for (const k of ["metal", "n", "p"]) if ($(k === "metal" ? "#metal" : "#diff").checked) for (const [n, e] of raw) {
      const b = e.box;
      if (e[k] && x >= b[0] && x <= b[2] && y >= b[1] && y <= b[3] && !hit.includes(n) && probe.isPointInPath(e[k], x, y)) { hit.push(n); out.push({net: n}); }
    }
    return out;
  }
  const grid = (px, py) => [((px - view.x) / view.s - origin[0]) / unit, ((py - view.y) / view.s - origin[1]) / unit];
  const same = (p, q) => p && q && p.net === q.net && p.device === q.device && p.part === q.part;

  // ---- input
  let drag = null;
  const zoom = (f, px, py) => { whole = false; const s = Math.min(Math.max(view.s * f, 0.02), 12); view.x = px - (px - view.x) * s / view.s; view.y = py - (py - view.y) * s / view.s; view.s = s; dirty = true; };
  const mid = f => { const r = cv.getBoundingClientRect(); zoom(f, r.width / 2, r.height / 2); };
  cv.addEventListener("wheel", e => { e.preventDefault(); zoom(Math.exp(-e.deltaY * (e.deltaMode ? 0.05 : 0.0015)), e.offsetX, e.offsetY); }, {passive: false});
  cv.addEventListener("pointerdown", e => { cv.setPointerCapture(e.pointerId); drag = {x: e.offsetX, y: e.offsetY, far: 0}; });
  cv.addEventListener("pointermove", e => {
    if (circuit) { const q = grid(e.offsetX, e.offsetY); if (tool && !drag) { tool.hover(...q); dirty = true; } $("#where").textContent = standard() ? q.map(v => um ? `${(v * um).toFixed(0)} µm` : v.toFixed(0)).join(", ") : ""; }
    if (!drag) return; const a = e.offsetX - drag.x, b = e.offsetY - drag.y; drag.far += Math.abs(a) + Math.abs(b); view.x += a; view.y += b; whole = false; drag.x = e.offsetX; drag.y = e.offsetY; dirty = true;
  });
  cv.addEventListener("pointerup", e => {
    const d = drag; drag = null;
    if (!d || d.far > 5) return;
    if (tool && standard()) { tool.click(...grid(e.offsetX, e.offsetY), e); dirty = true; return; }
    const a = at(e.offsetX, e.offsetY), i = a.length && a.length === under.length && a.every((q, j) => same(q, under[j])) ? a.findIndex(q => same(q, picked)) : -1;
    under = a; pick(a.length ? a[(i + 1) % a.length] : null);
  });
  cv.addEventListener("pointercancel", () => { drag = null; });
  document.addEventListener("click", e => {
    const q = e.target.closest("[data-net],[data-dev],[data-set],[data-do]");
    if (!q || q.disabled) return;
    e.preventDefault();
    const s = q.dataset;
    if (s.do) return s.do === "fit" ? frame([0, 0, W, H]) : mid(s.do === "in" ? 1.5 : 1 / 1.5);
    if (s.dev) return pick({device: +s.dev}, true);
    if (s.net) return pick({net: +s.net}, true);
    const n = picked.net;
    if (s.set === "clock") setClock(n);
    else if (s.set === "pin") pinned.has(n) ? pinned.delete(n) : pinned.add(n);
    else {
      if (n === clock) { listen(false); clock = null; $("#clock").value = ""; }
      if (listening) {                                                       // heard a moment later
        s.set === "x" ? (sim.forced.delete(n), player.free(n)) : (sim.forced.set(n, +s.set), player.force(n, +s.set));
      } else { s.set === "x" ? sim.release(n) : sim.drive([[n, +s.set]]); record(); }
      stale = true;
    }
    dirty = true;
  });
  const setRun = on => { if (on) listen(false); running = on; carry = 0; $("#run").textContent = on ? "Pause" : "Run"; $("#run").classList.toggle("on", on); };
  $("#run").onclick = () => setRun(!running);
  const step = () => { listen(false); setRun(false); tick(); };
  $("#step").onclick = step;
  $("#reset").onclick = restart;
  $("#listen").onclick = () => listen(!listening);
  $("#volume").oninput = () => { player.setVolume($("#volume").value / 100); words(); };
  $("#clock").onchange = e => setClock(e.target.value === "" ? null : +e.target.value);
  $("#block").onchange = () => { const b = chip.blocks[$("#block").value]; if (b) around(b.box); dirty = true; };
  const titles = new Map(Object.entries(drawn).filter(([n]) => +n > 0).map(([n, t]) => [plainly(t).toLowerCase(), +n]));
  $("#find").onchange = e => {
    const q = e.target.value.trim(), t = devices.findIndex(d => d.name === q.toLowerCase()), n = q in nodenames ? nodenames[q] : titles.has(q.toLowerCase()) ? titles.get(q.toLowerCase()) : /^n?\d+$/i.test(q) ? +q.replace(/\D/g, "") : -1;
    if (t >= 0) pick({device: t}, true); else if (uses.has(n) || raw.has(n)) pick({net: n}, true); else if (q) { pick(null); put($("#pick"), `<p>Nothing is called ${esc(q)}.</p>`); }
  };
  const words = () => { $("#speedv").textContent = `${rate()} / s`; $("#photov").textContent = `${$("#photo").value} %`; $("#volumev").textContent = `${$("#volume").value} %`; dirty = true; };
  for (const q of ["#speed", "#photo", "#active", "#metal", "#diff", "#chan"]) $(q).addEventListener("input", words);
  $("#style").onchange = () => { under = []; pick(null); wire(); dirty = true; if (!standard()) setTool(null); };
  $("#paint").onchange = () => { const q = $("#paint").value === "layers"; $("#levelkey").hidden = q; $("#layerkey").hidden = !q; dirty = true; };
  // does this key belong to the field that has the focus? A box takes only the space bar, the other keys keep working after a click on it
  const typing = e => e.target.type === "checkbox" ? e.key === " " : /INPUT|SELECT|TEXTAREA/.test(e.target.tagName);
  document.addEventListener("keydown", e => {
    if (e.defaultPrevented || typing(e) || e.target.tagName === "BUTTON" || e.ctrlKey || e.metaKey || e.altKey) return;
    if (tool && tool.key && tool.key(e.key)) { e.preventDefault(); dirty = true; return; }
    const f = {" ": () => setRun(!running), ".": step, r: restart, R: restart, l: () => listen(!listening), L: () => listen(!listening), f: () => frame([0, 0, W, H]), F: () => frame([0, 0, W, H]), "+": () => mid(1.5), "-": () => mid(1 / 1.5), Escape: () => tool ? setTool(null) : pick(null)}[e.key];
    if (f) { e.preventDefault(); f(); }
  });
  new ResizeObserver(() => { if (whole) frame([0, 0, W, H]); dirty = true; }).observe($("#die"));

  // ---- for the editor
  const toolChange = [];
  function setTool(t) { tool = t; $("#die").classList.toggle("tool", !!t); for (const f of toolChange) f(t); dirty = true; }
  let quiet = 0;
  function say(text, bad = false) { const e = $("#say"); e.textContent = text; e.classList.toggle("bad", bad); e.hidden = !text; clearTimeout(quiet); if (text && !bad) quiet = setTimeout(() => { e.hidden = true; }, 7000); }
  // which place of the ROM is played now, in the order of play, or -1
  const slot = () => { if (!begun || typeof program === "undefined" || !program || !program.address.length) return -1; return program.order.indexOf(program.address.reduce((s, n, i) => s + (sim.v[circuit.current(n)] << i), 0)); };

  // ---- start
  if (circuit) { build(); } else { $("#stylerow").hidden = true; $("#style").value = "photo"; }
  wire();
  if (player) {
    $("#sound").hidden = false;
    soundNote();
  }
  document.title = `${chip.name}: chip simulation`; $("#name").textContent = chip.name;
  function title() {
    const n = circuit ? circuit.ops.length : 0;
    $("#size").textContent = `${transdefs.length} transistors and ${chip.nets} nets, read from the photograph and run as switches.` + (n ? ` ${n === 1 ? "One edit" : n + " edits"} by hand since then${devices.length !== transdefs.length ? `; ${devices.length} transistors now` : ""}.` : "");
  }
  title();
  const N = chip.notes, plural = (n, a) => `<li><b>${n}</b> ${a}</li>`;
  $("#limits").innerHTML = "<p>The page runs what was read, mistakes included.</p><ul>" + plural(N.undriven.length, "nets have no driver, so what follows them stands still.") + plural(N.half.length, "nets have only half a driver.")
    + plural(N.conflict.length, "nets can be tied to power and ground at once.") + "</ul><p>This page supplies the clock; it does not come from the chip. Only the order of events is simulated, not real time or voltages.</p>";
  const sel = $("#clock"), clocks = [...new Set(chip.blocks.map(b => b.clock).filter(c => c))];
  sel.add(new Option("none", "")); for (const n of clocks) sel.add(new Option(name(n), n));
  chip.blocks.forEach((b, i) => $("#block").add(new Option(`${b.name}${b.type === "ripple_counter" ? ` (divides by ${2 ** b.bits.length})` : ""}`, i)));
  const best = chip.blocks.reduce((m, b, i) => b.bits.length > (m < 0 ? 0 : chip.blocks[m].bits.length) ? i : m, -1);
  if (best >= 0) $("#block").value = best; else if (!chip.blocks.length) $("#block").add(new Option("none", ""));
  const ask = new URLSearchParams(location.hash.slice(1));                 // e.g. index.html#steps=600&photo=40&find=n12&block=1
  setClock(best >= 0 ? chip.blocks[best].clock : clocks.length ? clocks[0] : null);
  for (const k of ["style", "paint"]) if (ask.has(k)) { $("#" + k).value = ask.get(k); $("#" + k).onchange(); }
  for (const k of ["photo", "speed"]) if (ask.has(k)) $("#" + k).value = ask.get(k);
  if (ask.has("active")) $("#active").checked = true;
  for (let i = +ask.get("steps") || 0; i > 0; i--) tick();
  if (ask.has("find")) { $("#find").value = ask.get("find"); $("#find").onchange({target: $("#find")}); }
  if (ask.has("zoom")) $("#block").onchange();
  words(); setRun(!ask.has("steps") && clock !== null);
  const frames = [];                                                          // drawn along with the rest
  let before = performance.now();
  (function loop(now) {
    const dt = Math.min(now - before, 100); before = now;
    if (listening) follow();
    if (running) {
      carry += dt / 1000 * rate();
      const end = performance.now() + 14;
      while (carry >= 1 && performance.now() < end) { tick(); carry--; }
      if (carry > 1) carry = 1;                                            // slower than asked for: do not pile up
    }
    if (dirty) { if (stale) { holds = sim.holds(); stale = false; } if (!covered) draw(); drawScope(); panel(); drawSound(); for (const f of frames) f(); dirty = false; }
    requestAnimationFrame(loop);
  })(before);
  const level = n => ({v: sim.v[n] || 0, flips: flips[n] || 0, state: n >= sim.n ? "loose" : busy && busy[n] ? "busy" : isRail(n) ? (n === chip.vdd ? "h" : "") : !holds ? "" : holds[n] >= 3 ? "fight" : holds[n] === 2 ? "loose" : sim.v[n] ? "h" : ""});
  const where = (x, y) => [view.x + view.s * (origin[0] + unit * x), view.y + view.s * (origin[1] + unit * y)];           // grid units to pixels of the canvas
  return {$, typing, circuit, where, frame: b => frame(b, 0), chip, name, isRail, um, unit, toPx, esc, player, say, pick, rebuild, listen, restart, setTool, around, slot, frames, chosen, toolChange, extra, outline, standard, first, level, playing, describe, append,
    cover(on) { covered = on; dirty = true; if (!picked) pick(null); }, mark(b) { marked = b; dirty = true; }, get ticks() { return ticks; },
    get picked() { return picked; }, get devices() { return devices; }, get listening() { return listening; }, get voice() { return voice; }, get tool() { return tool; },
    redraw() { dirty = true; }, showStandard() { if (!standard()) { $("#style").value = "standard"; $("#style").onchange(); } }};
})();
