// The schematic: one sheet at a time, drawn in Python (sheets.js), coloured here by the levels of the simulator.
"use strict";
const schematic = views ? (() => {
  const {$, esc} = page, S = sheets, box = $("#schem"), NS = "http://www.w3.org/2000/svg";
  box.innerHTML = `<div class="head"><label><span>Sheet</span><select id="sheet">${S.pages.map(p => `<option value="${p.id}">${esc(p.name)}</option>`).join("")}</select></label><span id="sheetnote"></span></div>`
    + '<svg class="s" tabindex="0" aria-label="Schematic"><g id="ink"></g></svg>';
  const svg = box.querySelector("svg"), ink = $("#ink");
  let page_ = null, nets = new Map(), view = null, whole = true;

  function open(id, focus) {
    views.show("schematic");
    if (!page_ || page_.id !== id) {
      page_ = views.pageOf(id); $("#sheet").value = id;
      ink.innerHTML = page_.svg; nets = new Map();
      const d = new Map(), of = n => nets.get(n) || nets.set(n, {els: [], was: null}).get(n);
      for (const q of ink.querySelectorAll("path.w")) { const n = +q.dataset.net; d.set(n, (d.get(n) || "") + q.getAttribute("d")); q.remove(); }
      for (const [n, path] of d) for (const cls of ["w", "hit"]) {                       // one path per net, and a wide invisible one to click
        const q = document.createElementNS(NS, "path"); q.setAttribute("d", path); q.setAttribute("data-net", n); q.setAttribute("class", cls);
        ink.prepend(q); if (cls === "w") of(n).els.push([q, cls]);
      }
      for (const q of ink.querySelectorAll(".d,.l,.r")) of(+q.dataset.net).els.push([q, q.getAttribute("class")]);
      fit();
    }
    if (focus) centre(focus);
    colour(); mark();
  }
  const room = () => { const r = svg.getBoundingClientRect(); return [Math.max(r.width, 50), Math.max(r.height, 50)]; };
  function apply() { ink.setAttribute("transform", `translate(${view.x} ${view.y}) scale(${view.s})`); }
  function fit() { const [w, h] = room(), s = Math.min(w / page_.w, h / page_.h, 1.6) * 0.98; view = {s, x: (w - s * page_.w) / 2, y: Math.max((h - s * page_.h) / 2, 0)}; whole = true; apply(); }
  function zoom(f, x, y) { const s = Math.min(Math.max(view.s * f, 0.15), 6); view = {s, x: x - (x - view.x) * s / view.s, y: y - (y - view.y) * s / view.s}; whole = false; apply(); }
  function centre(b) {                                                                  // moves only if it is out of sight or too small to read
    const [w, h] = room(), s = Math.max(view.s, 0.8), x = 10 * (b[0] + b[2]) / 2, y = 10 * (b[1] + b[3]) / 2, u = view.x + view.s * x, v = view.y + view.s * y;
    if (s === view.s && u > 60 && u < w - 60 && v > 40 && v < h - 40) return;
    view = {s, x: w / 2 - s * x, y: h / 2 - s * y}; whole = false; apply();
  }

  function colour() {
    for (const [n, e] of nets) {
      const c = n >= 0 && page.isRail(views.cur(n)) ? "rail" : views.state(n) || "lo";
      if (c === e.was) continue;
      e.was = c;
      for (const [q, base] of e.els) q.setAttribute("class", `${base} ${c}${q.classList.contains("sel") ? " sel" : ""}`);
    }
  }
  function mark() {
    const p = page.picked;
    for (const q of ink.querySelectorAll(".sel")) q.classList.remove("sel");
    if (!p) return;
    if (p.net !== undefined) for (const [n, e] of nets) if (n >= 0 && views.cur(n) === p.net) for (const [q] of e.els) q.classList.add("sel");
    const i = p.element !== undefined ? p.element : p.device !== undefined ? S.elements.findIndex(e => e.part === null && e.devices.includes(p.device)) : -1;
    if (i >= 0) for (const q of ink.querySelectorAll(`[data-element="${i}"]`)) q.classList.add("sel");
  }
  page.frames.push(() => {
    if (views.now !== "schematic") return;
    colour();
    const n = page.circuit ? page.circuit.ops.filter(o => o.op !== "melody").length : 0;
    const t = n ? `The chip as it was read. Your ${n === 1 ? "edit" : n + " edits"} of the layout ${n === 1 ? "is" : "are"} not drawn here, but the levels are those of the edited chip.` : `${page_.note} Names in a box lead to another sheet.`;
    if ($("#sheetnote").textContent !== t) $("#sheetnote").textContent = t;
  });
  const made = n => S.elements.find(e => e.pins.some(p => p[1] === n && p[2] === "r")), readers = n => S.elements.filter(e => e.pins.some(p => p[1] === n && p[2] === "l"));
  page.chosen.push(p => {
    if (views.now !== "schematic") return;
    if (p && p.net !== undefined && ![...nets.keys()].some(n => n >= 0 && views.cur(n) === p.net)) { const e = made(p.net) || readers(p.net)[0]; if (e) return open(e.page, e.at); }
    if (p && p.device !== undefined) { const e = S.elements.find(q => q.part === null && q.devices.includes(p.device)); if (e && e.page !== page_.id) return open(e.page, e.at); }
    mark();
  });

  // ---- input
  let drag = null;
  svg.addEventListener("wheel", e => { e.preventDefault(); const r = svg.getBoundingClientRect(); zoom(Math.exp(-e.deltaY * (e.deltaMode ? 0.05 : 0.0015)), e.clientX - r.x, e.clientY - r.y); }, {passive: false});
  svg.addEventListener("pointerdown", e => { drag = {x: e.clientX, y: e.clientY, far: 0, on: e.target}; svg.setPointerCapture(e.pointerId); });
  svg.addEventListener("pointermove", e => { if (!drag) return; const a = e.clientX - drag.x, b = e.clientY - drag.y; drag.far += Math.abs(a) + Math.abs(b); if (drag.far > 5) { view.x += a; view.y += b; whole = false; apply(); } drag.x = e.clientX; drag.y = e.clientY; });
  svg.addEventListener("pointercancel", () => { drag = null; });
  svg.addEventListener("pointerup", () => {
    const d = drag; drag = null;
    if (!d || d.far > 5) return;
    const label = d.on.closest(".l"), part = d.on.closest(".p"), wire = d.on.closest("[data-net]");
    if (label) {
      const n = +label.dataset.net;
      if (n < 0) return;
      const from = made(n), far = label.classList.contains("far") && (label.dataset.side === "l" ? from : readers(n).find(e => e.page !== page_.id));
      page.pick(page.isRail(n) ? null : {net: views.cur(n)});
      if (far && far.page !== page_.id) open(far.page, far.at);                          // follow the signal to where it comes from, or to who reads it
      else if (label.dataset.side === "l" && from) centre(from.at);
    } else if (part) page.pick({element: +part.dataset.element});
    else if (wire && +wire.dataset.net >= 0) page.pick({net: views.cur(+wire.dataset.net)});
    else page.pick(null);
  });
  svg.addEventListener("click", e => e.stopPropagation());                                // the page would move the layout to the net
  document.addEventListener("click", e => {
    const q = e.target.closest("[data-sheet]"), z = e.target.closest("[data-do]");
    if (q) {
      e.preventDefault(); e.stopPropagation();
      const n = q.dataset.show, i = q.dataset.element, e_ = i !== undefined ? S.elements[+i] : n !== undefined ? S.elements.find(k => k.page === q.dataset.sheet && k.pins.some(p => p[1] === +n)) : null;
      open(q.dataset.sheet, e_ && e_.at);
      if (i !== undefined && page.picked && page.picked.device === undefined) page.pick({element: +i});
    } else if (z && views.now === "schematic") {
      e.preventDefault(); e.stopPropagation();
      const [w, h] = room(); z.dataset.do === "fit" ? fit() : zoom(z.dataset.do === "in" ? 1.4 : 1 / 1.4, w / 2, h / 2);
    }
  }, true);
  document.addEventListener("keydown", e => {
    if (views.now !== "schematic" || /INPUT|SELECT|TEXTAREA/.test(e.target.tagName) || e.ctrlKey || e.metaKey || e.altKey) return;
    const [w, h] = room(), f = {f: fit, F: fit, "+": () => zoom(1.4, w / 2, h / 2), "-": () => zoom(1 / 1.4, w / 2, h / 2)}[e.key];
    if (f) { e.preventDefault(); e.stopPropagation(); f(); }
  }, true);
  $("#sheet").onchange = e => { page.pick(null); open(e.target.value); };
  new ResizeObserver(() => { if (page_ && whole && views.now === "schematic") fit(); }).observe(svg);
  views.watch.push(name => { if (name === "schematic") { const p = page.picked, e = p && (p.element !== undefined ? S.elements[p.element] : p.device !== undefined ? S.elements.find(q => q.part === null && q.devices.includes(p.device)) : p.net !== undefined ? made(p.net) : null);
    open(p && p.block && views.pageOf(p.block) ? p.block : e ? e.page : page_ ? page_.id : S.pages[0].id, e && e.at); } });
  return {open, get sheet() { return page_; }, get nets() { return nets; }, place(q) { const r = q.getBoundingClientRect(); return {x: r.x + r.width / 2, y: r.y + r.height / 2}; }};
})() : null;
if (views) {
  const ask = new URLSearchParams(location.hash.slice(1)), v = ask.get("view") || (ask.has("sheet") ? "schematic" : sheets.given && !["find", "zoom", "photo", "style", "paint", "melody"].some(k => ask.has(k)) ? "blocks" : "layout");
  views.show(v);
  if (ask.has("sheet") && views.pageOf(ask.get("sheet"))) schematic.open(ask.get("sheet"));
}
