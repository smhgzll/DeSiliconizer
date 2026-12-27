// Draws the layout coloured by the state of the simulator, and lets you run, inspect and force nets.
"use strict";
(() => {
  const $ = q => document.querySelector(q), H = chip.height, W = chip.width;
  const C = {high: "#ffb52e", low: "#3f7fd0", loose: "#7b7f8a", fight: "#ff4f9a", busy: "#f3e3b3", railHigh: "#8a6a2c", railLow: "#2b4668", still: "#3a3f49", pick: "#ffffff"};
  const devices = devicesOf(transdefs, chip), KEEP = 600;
  let sim, clock = null, ticks, moved, flips, last, hist, holds, running = false, dirty = true, stale = true, picked = null, view = null, carry = 0;
  const pinned = new Set();
  const player = sound ? new Player(devices, chip, sound) : null;
  let listening = false, begun = false, heard = null, busy = null, whole = true;       // begun: the chip had its power-on pulse; heard: the piece of sound that is out now

  // ---- names
  const label = new Map();
  for (const [k, n] of Object.entries(nodenames)) if (k !== "vcc") label.set(n, k);
  const name = n => label.get(n) || "n" + n;
  const isRail = n => n === chip.vdd || n === chip.gnd;

  // ---- shapes: one path per net and layer, in image pixels (the files have y up)
  const shapes = new Map();
  for (const s of [...segdefs, ...chip.rails]) {
    let e = shapes.get(s[0]);
    if (!e) shapes.set(s[0], e = {metal: null, diff: null, box: [1e9, 1e9, -1e9, -1e9]});
    const k = s[1] === 0 ? "metal" : "diff", p = e[k] || (e[k] = new Path2D()), b = e.box;
    for (let i = 2; i < s.length; i += 2) {
      const x = s[i], y = H - s[i + 1];
      i === 2 ? p.moveTo(x, y) : p.lineTo(x, y);
      if (x < b[0]) b[0] = x; if (y < b[1]) b[1] = y; if (x > b[2]) b[2] = x; if (y > b[3]) b[3] = y;
    }
    p.closePath();
  }
  const well = new Path2D();
  for (const s of chip.well) { for (let i = 0; i < s.length; i += 2) i ? well.lineTo(s[i], H - s[i + 1]) : well.moveTo(s[i], H - s[i + 1]); well.closePath(); }
  const boxes = chip.devices.map(q => q[5]);
  const uses = new Map(), use = n => uses.get(n) || uses.set(n, {gate: [], end: []}).get(n);
  devices.forEach((t, i) => { use(t.gate).gate.push(i); use(t.a).end.push(i); if (t.b !== t.a) use(t.b).end.push(i); });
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
      const fresh = !begun || clock !== sound.clock;
      if (fresh) { setClock(sound.clock); begun = true; if (sound.pulse !== null) sim.forced.set(sound.pulse, 0); }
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
  function colour(n) {
    if (isRail(n)) return n === chip.vdd ? C.railHigh : C.railLow;
    if ($("#active").checked && ticks - moved[n] > (heard ? 2 * heard.edges : 64)) return C.still;
    if (busy && busy[n]) return C.busy;                                      // a random moment of it would only flicker
    return holds[n] >= 3 ? C.fight : holds[n] === 2 ? C.loose : sim.v[n] ? C.high : C.low;
  }
  function draw() {
    if (!view) frame([0, 0, W, H]);
    if (stale) { holds = sim.holds(); stale = false; }
    const {w, h, k} = fit(cv, g), s = view.s * k, x0 = -view.x / view.s, y0 = -view.y / view.s, x1 = x0 + w / s, y1 = y0 + h / s;
    const seen = b => b[0] < x1 && b[2] > x0 && b[1] < y1 && b[3] > y0, on = q => $(q).checked, ph = photo && photo.complete ? $("#photo").value / 100 : 0;
    g.setTransform(s, 0, 0, s, view.x * k, view.y * k);
    g.fillStyle = "#191c21"; g.fillRect(0, 0, W, H);
    g.fillStyle = "#20262a"; g.fill(well);
    if (ph) { g.globalAlpha = ph; g.drawImage(photo, 0, 0, W, H); }
    const ink = 1 - 0.55 * ph;
    for (const [key, alpha] of [["diff", 0.55], ["metal", 0.8]]) {
      if (!on("#" + key)) continue;
      for (const rails of [true, false]) for (const [n, e] of shapes) {
        if (!e[key] || isRail(n) !== rails || !seen(e.box)) continue;
        g.globalAlpha = alpha * ink * (rails && ph ? 0.4 : 1); g.fillStyle = colour(n); g.fill(e[key]);
      }
    }
    if (on("#chan")) {
      const open = new Path2D(), shut = new Path2D(), both = new Path2D();
      devices.forEach((t, i) => { const p = busy && busy[t.gate] ? both : sim.v[t.gate] === (t.nmos ? 1 : 0) ? open : shut; for (const b of boxes[i]) if (seen(b)) p.rect(b[0] + 3, b[1] + 3, b[2] - b[0] - 6, b[3] - b[1] - 6); });
      g.globalAlpha = 0.75; g.fillStyle = "#fff6df"; g.fill(open); g.fillStyle = "#8d887c"; g.fill(both); g.globalAlpha = 0.6; g.fillStyle = "#0c0e12"; g.fill(shut);
    }
    g.globalAlpha = 1; g.lineJoin = "round";
    const cur = chip.blocks[$("#block").value];
    if (cur) { g.strokeStyle = "#cfd6e4"; g.setLineDash([8 / view.s, 6 / view.s]); g.lineWidth = 1.5 / view.s; g.strokeRect(cur.box[0] - 14, cur.box[1] - 14, cur.box[2] - cur.box[0] + 28, cur.box[3] - cur.box[1] + 28); g.setLineDash([]); }
    if (picked) {
      g.strokeStyle = C.pick; g.lineWidth = 2.2 / view.s;
      const e = shapes.get(picked.net);
      if (picked.device === undefined && e) for (const q of [e.diff, e.metal]) if (q) g.stroke(q);
      if (picked.device !== undefined) for (const b of boxes[picked.device]) g.strokeRect(b[0], b[1], b[2] - b[0], b[3] - b[1]);
    }
  }
  function traces() {
    const b = chip.blocks[$("#block").value], a = [];
    if (clock !== null) a.push(clock);
    if (listening) for (const q of sound.outputs) if (!a.includes(q)) a.push(q);
    if (b) for (const q of b.bits) if (!a.includes(q)) a.push(q);
    for (const q of pinned) if (!a.includes(q)) a.push(q);
    if (picked && picked.device === undefined && !isRail(picked.net) && !a.includes(picked.net)) a.push(picked.net);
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
    const {nets, levels, width, edges} = heard, row = new Map(nets.map((n, k) => [n, k * width])), pad = row.get(sound.outputs[0]), room = Math.max(edges - KEEP, 1);
    let from = 1;
    while (pad !== undefined && from < room && !(levels[pad + from] && !levels[pad + from - 1])) from++;
    if (pad === undefined || from === room) from = 0;
    return {count: Math.min(KEEP, edges - from), at: (n, j) => row.has(n) ? levels[row.get(n) + from + j] : 0};
  }
  const SPAN = 12;                                                                         // seconds of notes in view
  function drawNotes() {
    if ($("#notes").hidden) return;
    const c = $("#notes canvas"), x = c.getContext("2d"), {w, h, k} = fit(c, x), perSecond = 2 * sound.hz, now = ticks / perSecond, right = Math.max(now, SPAN), left = 14 * k, wide = w - left - 14 * k;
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
  const playing = () => { const q = player.notes[player.notes.length - 1]; return listening && q && ticks - q.end < 4 * sound.hz / q.hz + (heard ? heard.edges : 0) ? q : null; };
  function drawSound() {
    if (!player) return;
    drawNotes();
    const q = playing();
    put($("#tone"), q ? `${Player.note(q.hz)} <span class="dim">${Math.round(q.hz)} Hz</span>` : "");
    put($("#played"), begun && (listening || player.notes.length) ? `${(ticks / (2 * sound.hz)).toFixed(1)} s, ${player.notes.length} notes.`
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
    if (!picked) return;
    if (picked.device !== undefined) {
      const i = picked.device, d = devices[i], e = chip.devices[i], on = sim.v[d.gate] === (d.nmos ? 1 : 0);
      put($("#pick"), `<p><b>${d.name}</b>, ${d.nmos ? "NMOS" : "PMOS"}, ${on ? "conducting" : "off"}</p><table><tr><td>Gate</td><td>${lamp(d.gate)} ${link(d.gate)}</td></tr><tr><td>Ends</td><td>${lamp(d.a)} ${link(d.a)} &nbsp; ${lamp(d.b)} ${link(d.b)}</td></tr>`
        + `<tr><td>W / L</td><td>${e[0]} / ${e[1]} px</td></tr><tr><td>Evidence</td><td>${esc(e[2])} ${e[3].toFixed(2)}</td></tr></table><p class="dim">${esc(e[4])}</p>`);
      return;
    }
    const n = picked.net, u = use(n), rail = isRail(n), f = sim.forced.get(n), few = (a, fn) => a.slice(0, 12).map(fn).join(", ") + (a.length > 12 ? ` and ${a.length - 12} more` : "");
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
  function pick(p, move) {
    picked = p; dirty = true;
    if (p && move) { const e = p.device !== undefined ? boxes[p.device][0] : (shapes.get(p.net) || {}).box; if (e) around(e); }
    if (!p) put($("#pick"), '<p class="dim">Click a wire or a transistor.</p>');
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
    if ($("#chan").checked) boxes.forEach((q, i) => { if (q.some(b => x >= b[0] && x <= b[2] && y >= b[1] && y <= b[3])) out.push({device: i}); });
    for (const k of ["metal", "diff"]) if ($("#" + k).checked) for (const [n, e] of shapes) {
      const b = e.box;
      if (e[k] && x >= b[0] && x <= b[2] && y >= b[1] && y <= b[3] && !hit.includes(n) && probe.isPointInPath(e[k], x, y)) { hit.push(n); out.push({net: n}); }
    }
    return out;
  }
  const same = (p, q) => p && q && p.net === q.net && p.device === q.device;

  // ---- input
  let drag = null;
  const zoom = (f, px, py) => { whole = false; const s = Math.min(Math.max(view.s * f, 0.02), 12); view.x = px - (px - view.x) * s / view.s; view.y = py - (py - view.y) * s / view.s; view.s = s; dirty = true; };
  const mid = f => { const r = cv.getBoundingClientRect(); zoom(f, r.width / 2, r.height / 2); };
  cv.addEventListener("wheel", e => { e.preventDefault(); zoom(Math.exp(-e.deltaY * (e.deltaMode ? 0.05 : 0.0015)), e.offsetX, e.offsetY); }, {passive: false});
  cv.addEventListener("pointerdown", e => { cv.setPointerCapture(e.pointerId); drag = {x: e.offsetX, y: e.offsetY, far: 0}; });
  cv.addEventListener("pointermove", e => { if (!drag) return; const a = e.offsetX - drag.x, b = e.offsetY - drag.y; drag.far += Math.abs(a) + Math.abs(b); view.x += a; view.y += b; whole = false; drag.x = e.offsetX; drag.y = e.offsetY; dirty = true; });
  cv.addEventListener("pointerup", e => {
    const d = drag; drag = null;
    if (!d || d.far > 5) return;
    const a = at(e.offsetX, e.offsetY), i = a.length && a.length === under.length && a.every((q, j) => same(q, under[j])) ? a.findIndex(q => same(q, picked)) : -1;
    under = a; pick(a.length ? a[(i + 1) % a.length] : null);
  });
  cv.addEventListener("pointercancel", () => { drag = null; });
  document.addEventListener("click", e => {
    const q = e.target.closest("[data-net],[data-dev],[data-set],[data-do]");
    if (!q) return;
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
  $("#find").onchange = e => {
    const q = e.target.value.trim(), t = devices.findIndex(d => d.name === q.toLowerCase()), n = q in nodenames ? nodenames[q] : /^n?\d+$/i.test(q) ? +q.replace(/\D/g, "") : -1;
    if (t >= 0) pick({device: t}, true); else if (uses.has(n) || shapes.has(n)) pick({net: n}, true); else if (q) { pick(null); put($("#pick"), `<p>Nothing is called ${esc(q)}.</p>`); }
  };
  const words = () => { $("#speedv").textContent = `${rate()} / s`; $("#photov").textContent = `${$("#photo").value} %`; $("#volumev").textContent = `${$("#volume").value} %`; dirty = true; };
  for (const q of ["#speed", "#photo", "#active", "#metal", "#diff", "#chan"]) $(q).addEventListener("input", words);
  document.addEventListener("keydown", e => {
    if (/INPUT|SELECT|BUTTON/.test(e.target.tagName) || e.ctrlKey || e.metaKey || e.altKey) return;
    const f = {" ": () => setRun(!running), ".": step, r: restart, R: restart, l: () => listen(!listening), L: () => listen(!listening), f: () => frame([0, 0, W, H]), F: () => frame([0, 0, W, H]), "+": () => mid(1.5), "-": () => mid(1 / 1.5), Escape: () => pick(null)}[e.key];
    if (f) { e.preventDefault(); f(); }
  });
  new ResizeObserver(() => { dirty = true; }).observe($("#die"));

  // ---- start
  if (player) {
    $("#sound").hidden = false;
    $("#soundnote").textContent = `Not a recording: the transistors run at the speed of the chip while you listen. Pitch and tempo follow from the clock of ${sound.hz} Hz, which was given by hand.`;
  }
  document.title = `${chip.name}: chip simulation`; $("#name").textContent = chip.name;
  $("#size").textContent = `${devices.length} transistors and ${chip.nets} nets, read from the photograph and run as switches.`;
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
  for (const k of ["photo", "speed"]) if (ask.has(k)) $("#" + k).value = ask.get(k);
  if (ask.has("active")) $("#active").checked = true;
  for (let i = +ask.get("steps") || 0; i > 0; i--) tick();
  if (ask.has("find")) { $("#find").value = ask.get("find"); $("#find").onchange({target: $("#find")}); }
  if (ask.has("zoom")) $("#block").onchange();
  words(); setRun(!ask.has("steps") && clock !== null);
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
    if (dirty) { draw(); drawScope(); panel(); drawSound(); dirty = false; }
    requestAnimationFrame(loop);
  })(before);
})();
