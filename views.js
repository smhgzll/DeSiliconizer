// Four ways to look at the same chip: the block diagram, the schematic, the layout, the circuit board. `sheets` (sheets.js) holds the first two, `board` (board.js) the last.
// This file switches between them and explains blocks, symbols and nets in the side panel.
"use strict";
const views = (() => {
  if (typeof sheets === "undefined" || !page) return null;                      // written before there were sheets
  const {$, esc} = page, S = sheets, watch = [];
  let now = "layout";
  const cur = n => page.circuit ? page.circuit.current(n) : n;                  // nets may have been joined or cut by hand since
  const inner = new Map(), owner = new Map(), drives = new Map(), reads = new Map();
  const put = (m, n, i) => { if (!m.has(n)) m.set(n, []); if (!m.get(n).includes(i)) m.get(n).push(i); };
  S.elements.forEach((e, i) => {
    if (e.part === null) for (const d of e.devices) owner.set(d, i);
    for (const [, n, side] of e.pins) { put(side === "r" ? drives : reads, n, i); if (n < 0 && side === "r") inner.set(n, i); }
    if (e.kind === "MOS") for (const d of e.devices) put(reads, page.first[d].gate, i);
  });
  const pageOf = id => S.pages.find(p => p.id === id), netName = n => n < 0 ? "inside the register" : page.name(cur(n));

  // ---- levels. Wires inside a register exist only in the drawing: their level follows from the gate that is drawn there
  const both = i => S.elements[i].pins.filter(p => p[2] === "l").map(([, n, , inv]) => value(n) ^ inv);
  function value(n) {
    if (n >= 0) return page.level(cur(n)).v;
    const e = S.elements[inner.get(n)], a = both(inner.get(n));
    switch (e.kind) {
      case "INV": return 1 - a[0];
      case "NAND": return +!a.every(q => q);
      case "AND": return +a.every(q => q);
      case "NOR": return +!a.some(q => q);
      case "OR": return +a.some(q => q);
      case "XOR": return a[0] ^ a[1];
      case "XNOR": return 1 - (a[0] ^ a[1]);
      case "MUX": return (a[2] ? a[0] : a[1]) ^ +e.shape[0];
      case "SOP": { let k = 0, q = 0; for (const g of e.shape[0]) { q |= +a.slice(k, k + g).every(v => v); k += g; } return q ^ +e.shape[1]; }
      default: return a[0] || 0;
    }
  }
  function state(n) {                                                           // a class name for colours
    if (n >= 0) return page.level(cur(n)).state;
    return S.elements[inner.get(n)].pins.some(p => p[2] === "l" && state(p[1]) === "busy") ? "busy" : value(n) ? "h" : "";
  }

  // ---- side panel
  // the text stays as it is while the levels change, so that a click on a link is not lost
  page.frames.push(() => { for (const q of document.querySelectorAll("#pick [data-lamp], #more [data-lamp]")) { const c = `lampdot ${state(+q.dataset.lamp)}`; if (q.getAttribute("class") !== c) q.setAttribute("class", c); } });
  const go = (id, text, more = "") => `<a href="#" data-sheet="${id}"${more}>${esc(text)}</a>`;
  function symbolHtml(e) {
    const s = S.shapes[e.symbol];
    if (!s) return "";
    const text = e.pins.map(([, n, side], i) => {
      const [x, y] = s.pins[i], l = side === "l", t = netName(n);
      return `<circle class="lampdot" data-lamp="${n}" cx="${x * 10}" cy="${y * 10}" r="4"/><text x="${x * 10 + (l ? -8 : 8)}" y="${y * 10 + 4}" text-anchor="${l ? "end" : "start"}">${esc(t.length > 15 ? t.slice(0, 14) + "…" : t)}</text>`;
    }).join("");
    const w = s.w * 10 + 230, h = s.h * 10 + 16;
    return `<svg class="s one" viewBox="-115 -8 ${w} ${h}" style="max-height:${Math.min(1.5 * h, 230)}px" role="img" aria-label="Symbol">${s.svg}${text}</svg>`;
  }
  const NAMES = {INV: "Inverter", BUF: "Buffer", MUX: "Selector (MUX)", DFF: "Flip-flop", TFF: "Divider by two", LATCH: "Latch", SR: "Set-reset latch", ROM: "Mask ROM", MOS: "Transistors", PULL: "Pull resistor", TG: "Transmission gate",
                 STORE: "Storage wire", PNAND: "Precharged NAND", SOP: "Complex gate"};
  const kind = e => NAMES[e.kind] || `${e.kind} gate`;
  function elementHtml(i, short) {
    const e = S.elements[i];
    return `<p><b>${kind(e)}</b>, on the sheet ${go(e.page, pageOf(e.page).name, ` data-element="${i}"`)}</p>${symbolHtml(e)}<p>${esc(e.words)}</p>`
      + (short ? "" : `<p class="dim">${e.devices.length ? `${e.devices.length} transistor${e.devices.length > 1 ? "s" : ""}, confidence ${e.conf.toFixed(2)}.` : "Its transistors belong to the register behind it."}${e.note ? " " + esc(e.note) : ""}</p>`)
      + (e.box && !short ? `<div class="row"><button data-place="e${i}">Show on the chip</button></div>` : "");
  }
  const WHAT = {works: "Works in the simulation.", analog: "Analog: not simulated.", open: "Not examined yet."};
  function blockHtml(id) {
    const b = S.blocks.find(q => q.id === id);
    return `<p><b>${esc(b.name)}</b></p><p>${esc(b.role)}</p>${b.more ? `<p>${esc(b.more)}</p>` : ""}<p class="dim">${b.transistors} transistors, drawn as ${b.symbols} symbol${b.symbols > 1 ? "s" : ""}. ${WHAT[b.state] || ""}</p>`
      + `<div class="row">${pageOf(id) ? `<button data-sheet="${id}">Open its schematic</button>` : ""}${b.boxes.length ? `<button data-place="b${id}">Show on the chip</button>` : ""}</div>`
      + (S.given ? '<p class="dim">Name and text were written by hand. The transistors and wires were read from the photo.</p>' : "");
  }
  page.describe.push(p => p.element !== undefined ? elementHtml(p.element) : p.block !== undefined ? blockHtml(p.block) : null);
  page.append.push(p => {
    if (p.device !== undefined) {
      const i = p.name && p.name[0] === "t" ? page.first.findIndex(d => d.name === p.name) : -1, own = owner.get(i);
      if (own !== undefined) return `<h2>The gate it belongs to</h2>${elementHtml(own, true)}`;
      return i in S.hidden ? `<p class="dim">Not drawn in the schematic: ${esc(S.hidden[i])}.</p>` : "";
    }
    if (p.net === undefined || page.isRail(p.net)) return "";
    const list = m => [...new Set((m.get(p.net) || []).map(i => S.elements[i].page))].map(id => go(id, pageOf(id).name, ` data-show="${p.net}"`)).join(", "), a = list(drives), b = list(reads), said = S.signals[S.names[p.net]];
    return (said ? `<p>${esc(said[0].toUpperCase() + said.slice(1))}. <span class="dim">Named by hand.</span></p>` : "") + (a || b ? `<p>In the schematic: ${a ? `made in ${a}` : "made nowhere"}${b ? `, read in ${b}` : ""}.</p>` : "");
  });

  // ---- switching
  function show(name) {
    if (name === now || document.querySelector(`[data-view="${name}"]`).hidden) return;   // nobody has described the parts of this chip, or no board was drawn
    now = name;
    for (const b of document.querySelectorAll("[data-view]")) { b.classList.toggle("on", b.dataset.view === name); b.setAttribute("aria-pressed", b.dataset.view === name); }
    document.body.dataset.view = name;
    $("#diagram").hidden = name !== "blocks"; $("#schem").hidden = name !== "schematic"; $("#board").hidden = name !== "board";
    page.cover(name !== "layout");
    if (name !== "layout" && page.tool) page.setTool(null);
    for (const f of watch) f(name);
    page.redraw();
  }
  function place(boxes) { show("layout"); const b = boxes.reduce((a, q) => [Math.min(a[0], q[0]), Math.min(a[1], q[1]), Math.max(a[2], q[2]), Math.max(a[3], q[3])]); page.around(b); page.mark(boxes); }
  document.addEventListener("click", e => {
    const q = e.target.closest("button[data-view],[data-place]");
    if (!q) return;
    e.preventDefault();
    if (q.dataset.view) return show(q.dataset.view);
    const w = q.dataset.place;
    place(w[0] === "e" ? [S.elements[+w.slice(1)].box] : S.blocks.find(b => b.id === w.slice(1)).boxes);
  });
  document.addEventListener("keydown", e => {
    if (e.defaultPrevented || /INPUT|SELECT|TEXTAREA/.test(e.target.tagName) || e.ctrlKey || e.metaKey || e.altKey) return;
    const v = {1: "blocks", 2: "schematic", 3: "layout", 4: "board"}[e.key];
    if (v) { e.preventDefault(); show(v); }
  });
  page.chosen.push(p => { if (p && now === "blocks" && (p.net !== undefined || p.device !== undefined)) show("layout"); });
  page.toolChange.push(t => { if (t) show("layout"); });
  $("#views").hidden = false;
  if (!S.given) document.querySelector('[data-view="blocks"]').hidden = true;
  return {show, value, state, cur, netName, pageOf, watch, elementHtml, get now() { return now; }};
})();
