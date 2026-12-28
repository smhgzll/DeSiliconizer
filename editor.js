// The tools: draw, cut and delete parts, place transistors, undo, and keep the edits. All changes go through Circuit.edit (circuit.js).
"use strict";
const editor = (() => {
  const {$, circuit, chip, say, name} = page;
  if (!circuit) return null;
  $("#edittools").hidden = $("#filetools").hidden = false;
  const KEY = `desiliconizer:${chip.name}`, esc = page.esc, options = $("#options"), um = page.um || 1, long = v => page.um ? `${(v * um).toFixed(0)} µm` : `${Math.round(v)} units`;
  const listeners = [];
  let marks = [];                                                             // boxes to point out, in grid units

  // ---- edits
  const sizes = () => [circuit.joined.map(String), circuit.fresh.size];
  function told([joined, fresh]) {                                            // what an edit did to the nets
    const now = circuit.joined.filter(q => !joined.includes(String(q))).map(q => q.map(n => n === chip.vdd ? "VDD" : n === chip.gnd ? "GND" : name(n)).join(" and "));
    const more = circuit.fresh.size - fresh;
    return (now.length ? ` It connects ${now.slice(0, 3).join("; ")}${now.length > 3 ? " and more" : ""}.` : "") + (more > 0 ? ` ${more === 1 ? "One new net" : more + " new nets"}.` : "");
  }
  function apply(op, text) {
    const before = sizes();
    try { circuit.edit(op); } catch (e) { say(e.message, true); return false; }
    done(text + told(before));
    return true;
  }
  function done(text) {
    page.rebuild(); keep(); refresh();
    say(text);
    for (const f of listeners) f();
  }
  function keep() { try { circuit.ops.length ? localStorage.setItem(KEY, JSON.stringify(circuit.save())) : localStorage.removeItem(KEY); } catch (e) { /* private window: the file still works */ } }
  const step = (f, text) => { f.call(circuit) ? done(text) : say(text === "Undone." ? "Nothing to undo." : "Nothing to redo."); };
  const undo = () => step(circuit.undo, "Undone."), redo = () => step(circuit.redo, "Done again.");

  // ---- tools: x and y come in grid units, not rounded
  const box = (g, b, px, colour, fill) => { g.strokeStyle = colour; g.lineWidth = 1.8 * px; if (fill) { g.globalAlpha = 0.3; g.fillStyle = colour; g.fillRect(b[0], b[1], b[2] - b[0], b[3] - b[1]); g.globalAlpha = 1; } g.strokeRect(b[0], b[1], b[2] - b[0], b[3] - b[1]); };
  const GREEN = "#7df0b2", RED = "#ff6b8a", state = {layer: "j", width: 3, nmos: true, upright: true, w: 8, l: null};
  const shown = () => ($("#metal").checked ? "m" : "") + ($("#diff").checked ? "d" : "");
  const wire = {
    name: "wire", pts: [], at: null,
    html: () => `<label><span>Layer</span><select id="o-layer"><option value="j">Jumper</option><option value="m">Metal</option><option value="n">N diffusion</option><option value="p">P diffusion</option></select></label>`
      + (state.layer === "j" ? "" : `<label><span>Width</span><input type="number" id="o-width" min="2" max="40" value="${state.width}"></label>`)
      + `<span class="dim">${state.layer === "j" ? "Click where it begins and where it ends. It crosses everything else without contact." : "Click the corners; double-click or Enter ends it. It joins all of its layer that it touches."}</span>`,
    snap(x, y) {
      const q = [Math.round(x - 0.5) + 0.5, Math.round(y - 0.5) + 0.5], a = this.pts[this.pts.length - 1];
      if (a && state.layer !== "j") Math.abs(q[0] - a[0]) >= Math.abs(q[1] - a[1]) ? q[1] = a[1] : q[0] = a[0];
      return q;
    },
    route() { const p = this.at ? [...this.pts, this.at] : this.pts; return state.layer === "j" && p.length === 2 ? [p[0], [p[1][0], p[0][1]], p[1]].filter((q, i, a) => !i || q[0] !== a[i - 1][0] || q[1] !== a[i - 1][1]) : p; },
    hover(x, y) { this.at = this.snap(x, y); },
    click(x, y) {
      const q = this.snap(x, y), a = this.pts[this.pts.length - 1];
      this.at = q;
      if (a && a[0] === q[0] && a[1] === q[1]) return this.finish();
      if (state.layer === "j") {
        if (!circuit.top_at(...q)) return say("A jumper begins and ends on a wire, a strip or a contact.", true);
        if (a) { const pts = this.route(); this.pts = []; apply({op: "wire", layer: "j", pts}, "Jumper drawn."); return; }
      }
      this.pts.push(q);
    },
    finish() {
      const pts = this.pts; this.pts = [];
      if (pts.length < 2) return;
      apply({op: "wire", layer: state.layer === "m" ? "m" : "d", n: state.layer === "n", w: state.width, pts}, "Wire drawn.");
    },
    key(k) { if (k === "Enter" && this.pts.length) { this.finish(); return true; } if (k === "Escape" && this.pts.length) { this.pts = []; return true; } return false; },
    draw(g, px) {
      const p = this.route();
      if (!p.length) return;
      g.strokeStyle = GREEN; g.globalAlpha = 0.75; g.lineWidth = state.layer === "j" ? 1.4 : state.width; g.lineCap = state.layer === "j" ? "butt" : "square"; g.lineJoin = "miter";
      g.beginPath(); p.forEach((q, i) => i ? g.lineTo(q[0], q[1]) : g.moveTo(q[0], q[1])); if (p.length === 1) g.lineTo(p[0][0] + 0.01, p[0][1]); g.stroke(); g.globalAlpha = 1; g.lineCap = "butt";
    },
  };
  const contact = {
    name: "contact", html: () => '<span class="dim">Click where a wire lies over a strip.</span>', b: null,
    hover(x, y) { this.b = [Math.round(x - 1.5), Math.round(y - 1.5)]; },
    click(x, y) {
      this.hover(x, y);
      const [a, b] = this.b, near = [...circuit.index.near([a, b, a + 3, b + 3])].filter(p => overlap(p.box, [a, b, a + 3, b + 3]));
      if (!near.some(p => p.k === "m") || !near.some(p => p.k === "d")) return say("A contact needs metal and a strip at the same place.", true);
      apply({op: "contact", x: a, y: b}, "Contact made.");
    },
    draw(g, px) { if (this.b) box(g, [this.b[0], this.b[1], this.b[0] + 3, this.b[1] + 3], px, GREEN, true); },
  };
  const transistor = {
    name: "transistor", c: null,
    html: () => `<label><span>Type</span><select id="o-type"><option value="n">NMOS</option><option value="p">PMOS</option></select></label><label><span>Width</span><input type="number" id="o-w" min="4" max="60" value="${state.w}"></label><button id="o-turn" title="Q">Turn</button><span class="dim">Click to place it, then connect its ends with the wire tool.</span>`,
    size() { return state.upright ? [state.w, 6] : [6, state.w]; },
    hover(x, y) { const s = this.size(); this.c = [Math.round(x - s[0] / 2), Math.round(y - s[1] / 2)]; },
    click(x, y) { this.hover(x, y); apply({op: "transistor", x: this.c[0], y: this.c[1], nmos: state.nmos, upright: state.upright, w: state.w}, `${state.nmos ? "NMOS" : "PMOS"} placed.`); },
    key(k) { if (k !== "q" && k !== "Q") return false; state.upright = !state.upright; this.c = null; return true; },
    draw(g, px) {
      if (!this.c) return;
      const [x, y] = this.c, [w, h] = this.size(), c = state.nmos ? "#54d18f" : "#e57fc4";
      box(g, state.upright ? [x, y - 7, x + w, y + h + 7] : [x - 7, y, x + w + 7, y + h], px, c, true); box(g, state.upright ? [x - 2, y, x + w + 2, y + h] : [x, y - 2, x + w, y + h + 2], px, GREEN, true);
    },
  };
  const cut = {
    name: "cut", html: () => '<span class="dim">Click a wire or a strip. Hide the metal to reach the diffusion below it.</span>', b: null, p: null,
    hover(x, y) { this.p = circuit.top_at(x, y, null, shown()); this.b = this.p && circuit.cut_box(this.p, x, y); },
    click(x, y) { this.hover(x, y); if (!this.p) return say("There is no wire here.", true); apply({op: "cut", layer: this.p.k, box: this.b}, `${this.p.k === "m" ? "Wire" : "Strip"} cut.`); this.b = this.p = null; },
    draw(g, px) { if (this.b) box(g, this.b, px, RED, true); },
  };
  const rewire = {                                                            // started from the panel of a transistor
    name: "rewire", ids: [], end: "g", b: null, html: () => `<b>Click the wire that the ${rewire.end === "g" ? "gate" : "end"} should go to.</b><button id="o-stop">Cancel</button>`,
    hover(x, y) { this.p = circuit.top_at(x, y); },
    click(x, y) { const p = circuit.top_at(x, y); if (!p) return say("There is no wire here.", true); if (apply({op: "terminal", ids: this.ids, end: this.end, to: p.id, at: [Math.round(x), Math.round(y)]}, "Connected.")) page.setTool(null); },
    draw(g, px) { if (this.p) box(g, this.p.box, px, GREEN, true); },
  };
  const TOOLS = {select: null, wire, contact, transistor, cut};
  function use(t) { if (document.activeElement) document.activeElement.blur(); if (page.tool && page.tool.pts) page.tool.pts = []; page.showStandard(); if (t) page.pick(null); page.setTool(t); }
  page.toolChange.push(t => {
    for (const b of document.querySelectorAll("[data-tool]")) b.classList.toggle("on", (TOOLS[b.dataset.tool] || null) === t);
    options.innerHTML = t ? t.html() : ""; options.hidden = !t;
    const on = (id, f) => { const e = $(id); if (e) e.oninput = () => f(e); };
    if ($("#o-layer")) $("#o-layer").value = state.layer;
    if ($("#o-type")) $("#o-type").value = state.nmos ? "n" : "p";
    const number = (e, lo, hi) => Math.min(Math.max(Math.round(+e.value) || lo, lo), hi);
    on("#o-layer", e => { state.layer = e.value; wire.pts = []; page.setTool(wire); });
    on("#o-width", e => { state.width = number(e, 2, 40); }); on("#o-w", e => { state.w = number(e, 4, 60); }); on("#o-type", e => { state.nmos = e.value === "n"; });
    if ($("#o-turn")) $("#o-turn").onclick = () => transistor.key("q");
    if ($("#o-stop")) $("#o-stop").onclick = () => page.setTool(null);
  });
  page.extra.push((g, px, size) => {
    if (page.tool && size >= 7) {                                             // the grid, once its lines are apart
      const m = g.getTransform().inverse(), a = m.transformPoint({x: 0, y: 0}), b = m.transformPoint({x: g.canvas.width, y: g.canvas.height});
      g.strokeStyle = "#ffffff"; g.globalAlpha = 0.07; g.lineWidth = px; g.beginPath();
      for (let x = Math.floor(a.x); x < b.x; x++) { g.moveTo(x, a.y); g.lineTo(x, b.y); } for (let y = Math.floor(a.y); y < b.y; y++) { g.moveTo(a.x, y); g.lineTo(b.x, y); }
      g.stroke(); g.globalAlpha = 1;
    }
    for (const b of marks) box(g, b, px, "#ffffff", true);
    if (page.tool) page.tool.draw(g, px);
  });

  // ---- what is selected
  const ids = i => circuit.fingers[i];
  function remove() {
    const p = page.picked;
    if (!p || (p.device === undefined && !p.part)) return say("Select a wire, a strip, a contact or a transistor first.", true);
    // a transistor that was placed by hand goes with its strips and contacts
    const own = i => { const n = circuit.parts.get(ids(i)[0]).of; return n[0] === "x" ? [...circuit.parts.keys()].filter(q => q.startsWith(n + ":")) : []; };
    if (p.device !== undefined) return apply({op: "delete", ids: [...ids(p.device), ...own(p.device)]}, `${page.devices[p.device].name} deleted.`);
    apply({op: "delete", ids: [p.part]}, "Piece deleted.");
  }
  const KIND = {m: "Metal", c: "Contact", j: "Jumper"};
  function refresh() {
    $("#undo").disabled = !circuit.ops.length; $("#redo").disabled = !circuit.undone.length;
    const p = page.picked, e = $("#edit");
    $("#remove").disabled = !p || (p.device === undefined && !p.part);
    if (!p || !page.standard()) { e.innerHTML = p && !page.standard() ? '<p class="dim">Editing works on the standard parts, see Drawing.</p>' : ""; return; }
    if (p.device !== undefined) {
      const d = page.devices[p.device], s = q => (page.um ? q * layout.um : q).toFixed(1);
      e.innerHTML = `<div class="row"><select id="e-type" aria-label="Type" style="width:auto"><option value="n">NMOS</option><option value="p">PMOS</option></select><label style="margin:0"><span style="min-width:0">W</span><input type="number" id="e-w" style="width:74px" min="1" step="0.5" value="${s(d.w)}"></label><label style="margin:0"><span style="min-width:0">L</span><input type="number" id="e-l" style="width:74px" min="1" step="0.5" value="${s(d.l)}"></label></div>
        <div class="row"><button data-end="g">Connect gate</button><button data-end="a">Connect ${esc(name(d.a))}</button><button data-end="b">Connect ${esc(name(d.b))}</button></div>`;
      $("#e-type").value = d.nmos ? "n" : "p";
      const set = q => apply({op: "set", ids: ids(p.device), ...q}, `${d.name} changed.`), px = v => Math.max(+v, 0.5) / (page.um ? layout.um : 1);
      $("#e-type").onchange = q => set({nmos: q.target.value === "n"}); $("#e-w").onchange = q => +q.target.value > 0 && set({w: px(q.target.value)}); $("#e-l").onchange = q => +q.target.value > 0 && set({l: px(q.target.value)});
      for (const b of e.querySelectorAll("[data-end]")) b.onclick = () => { Object.assign(rewire, {ids: ids(p.device), end: b.dataset.end, p: null}); page.setTool(rewire); };
      return;
    }
    const q = p.part && circuit.parts.get(p.part);
    if (!q) { e.innerHTML = ""; return; }
    const w = q.box[2] - q.box[0], h = q.box[3] - q.box[1], kind = KIND[q.k] || (q.n ? "N diffusion" : "P diffusion");
    let html = `<p class="dim">This piece: ${kind}${q.k === "j" ? "" : `, ${long(Math.min(w, h))} wide, ${long(Math.max(w, h))} long`}</p>`;
    if (q.cell !== undefined) html += `<p>Place ${q.cell} of the ROM holds <b>${circuit.bits[q.cell] === null ? "nothing" : circuit.bits[q.cell]}</b>. <button id="e-bit">Write ${circuit.bits[q.cell] ? 0 : 1}</button></p>`;
    e.innerHTML = html;
    if ($("#e-bit")) $("#e-bit").onclick = () => { const v = circuit.bits[q.cell] ? 0 : 1; apply({op: "bits", set: {[q.cell]: v}}, `Place ${q.cell} holds ${v} now.`); };
  }
  page.chosen.push(refresh);

  // ---- files
  const wait = t => new Promise(r => setTimeout(r, t));
  function hand(blob, file) { const a = document.createElement("a"); a.href = URL.createObjectURL(blob); a.download = file; a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 30000); }
  const base = chip.name.replace(/[^\w.-]+/g, "_"), text = (s, type, file) => hand(new Blob([s], {type}), file);
  function take(q, from) {
    const note = circuit.load(q);
    done(`${from} ${circuit.ops.length === 1 ? "One edit" : circuit.ops.length + " edits"} in place. ${note}`);
  }
  const FILE = {
    save() { text(JSON.stringify(circuit.save(), null, 1), "application/json", `${base}-edits.json`); say(circuit.ops.length ? "Saved. Open the file here to get the edits back." : "Saved, but there are no edits yet."); },
    open() { $("#open").click(); },
    svg() { text(circuit.svg(), "image/svg+xml", `${base}.svg`); say("Drawing saved."); },
    spice() { text(circuit.spice(n => n === chip.vdd ? "vdd" : name(n)), "text/plain", `${base}.spice`); say("Netlist saved."); },
    async wav() {
      const b = $("#towav"), seconds = circuit.melody ? 0.4 + circuit.melody.decode(circuit.bits).reduce((s, q) => s + q.length, 0) * circuit.melody.seconds : 30, short = roll && roll.seconds ? roll.seconds() : seconds;
      page.listen(false); b.disabled = true;
      try { hand(await page.player.render(short, p => say(`The chip plays into the file: ${Math.round(100 * p)} %`)), `${base}.wav`); say(`Sound saved, ${short.toFixed(0)} seconds.`); } catch (e) { say(e.message, true); }
      b.disabled = false;
    },
    drop() { if (!circuit.ops.length) return say("There are no edits."); if (confirm(`Discard ${circuit.ops.length === 1 ? "the edit" : `all ${circuit.ops.length} edits`} and go back to the chip as it was read?`)) { circuit.replay([]); circuit.undone = []; done("The chip is as it was read from the photograph."); } },
  };
  if (!page.player) $("#towav").hidden = true;
  const menu = on => { $("#filemenu").hidden = !on; $("#file").setAttribute("aria-expanded", on); };
  $("#file").onclick = () => menu($("#filemenu").hidden);
  document.addEventListener("click", e => { if (!e.target.closest(".menu")) menu(false); const b = e.target.closest("[data-file]"); if (b) { menu(false); FILE[b.dataset.file](); } });
  async function read(f) { if (f) try { take(JSON.parse(await f.text()), "Opened."); } catch (e) { say(e instanceof SyntaxError ? "This is not a file of edits from this page." : e.message, true); } }
  $("#open").onchange = e => { read(e.target.files[0]); e.target.value = ""; };
  addEventListener("dragover", e => e.preventDefault()); addEventListener("drop", e => { e.preventDefault(); read(e.dataTransfer.files[0]); });

  // ---- buttons and keys
  for (const b of document.querySelectorAll("[data-tool]")) b.onclick = () => use(TOOLS[b.dataset.tool]);
  $("#undo").onclick = undo; $("#redo").onclick = redo; $("#remove").onclick = remove;
  document.addEventListener("keydown", e => {
    const typing = /INPUT|SELECT|TEXTAREA/.test(e.target.tagName), k = e.key.toLowerCase();
    if (e.ctrlKey || e.metaKey) {
      const f = {z: e.shiftKey ? redo : undo, y: redo, s: FILE.save}[k];
      if (f && !(typing && k !== "s")) { e.preventDefault(); f(); }
      return;
    }
    if (typing || e.altKey || e.defaultPrevented) return;
    if (page.tool && page.tool.key && page.tool.key(e.key)) { e.preventDefault(); page.redraw(); return; }
    const f = {v: () => use(null), w: () => use(wire), c: () => use(contact), t: () => use(transistor), x: () => use(cut), delete: remove, backspace: remove}[k];
    if (f) { e.preventDefault(); f(); }
  });
  page.setTool(null); refresh();
  function begin() {                                                          // the edits of the last visit
    let q = null;
    try { q = JSON.parse(localStorage.getItem(KEY)); } catch (e) { return; }
    if (q && q.edits.length) try { take(q, "Welcome back."); } catch (e) { say(`The edits of your last visit could not be used: ${e.message}`, true); }
  }
  return {apply, done, begin, listeners, mark(b) { marks = b; page.redraw(); }};
})();
