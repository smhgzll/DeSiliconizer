// The block diagram. A block lights up while nets inside it switch, an arrow while the nets it stands for do.
"use strict";
const diagram = views && sheets.given ? (() => {
  const {$, esc} = page, S = sheets, [bw, bh] = S.box, [w, h] = S.size;
  const rect = (b, cls, m = 0) => `<rect class="${cls}" x="${b.at[0] - m}" y="${b.at[1] - m}" width="${bw + 2 * m}" height="${bh + 2 * m}" rx="${6 + m}"/>`;
  const arrow = (a, i) => {
    const p = a.path, [x, y] = p[p.length - 1], [u, v] = p[p.length - 2], n = Math.hypot(x - u, y - v), s = a.wide ? 11 : 9, ex = (x - u) / n, ey = (y - v) / n;
    return `<g class="arrow${a.wide ? " wide" : ""}" data-arrow="${i}"><title>${esc(a.nets.length ? `${a.nets.length} net${a.nets.length > 1 ? "s" : ""}: ${a.nets.map(views.netName).join(", ")}` : "to the outside")}</title>`
      + `<path d="M${p.slice(0, -1).map(q => q.join(" ")).join("L")}L${x - ex * s} ${y - ey * s}"/><path class="tip" d="M${x} ${y}L${x - ex * s - ey * s / 2} ${y - ey * s + ex * s / 2}L${x - ex * s + ey * s / 2} ${y - ey * s - ex * s / 2}Z"/>`
      + (a.text ? `<text x="${a.at[0]}" y="${a.at[1]}">${esc(a.text)}</text>` : "") + "</g>";
  };
  const block = b => {
    const x = b.at[0] + bw / 2, y = b.at[1], live = b.lamps.length, up = b.sub || live ? 0 : 9;
    return `<g class="block ${b.state}" data-block="${b.id}" tabindex="0" role="button" aria-label="${esc(b.name)}: ${esc(b.role)}"><title>${esc(b.role)}</title>${rect(b, "back")}${rect(b, "glow")}${rect(b, "ring", 4)}`
      + `<text class="name" x="${x}" y="${y + 22 + up - (live ? 1 : -4)}">${esc(b.name)}</text><text class="sub" x="${x}" y="${y + 38 - (live ? 1 : -4)}">${esc(b.sub)}</text>`
      + b.lamps.map((n, i) => `<circle class="lampdot" cx="${x + (i - (live - 1) / 2) * 13}" cy="${y + 49}" r="4"/>`).join("") + "</g>";
  };
  const key = [["works", "works in the simulation"], ["analog", "analog: the page gives its clock"], ["open", "not examined yet"]];
  $("#diagram").innerHTML = `<div class="head"><button class="listenbig" id="listen2" ${page.player ? "" : "hidden"}>Listen to the chip</button><span>The parts light up while they work. Click one to see what it does.</span></div>`
    + `<svg viewBox="0 10 ${w} ${h + 22}" role="group" aria-label="Block diagram">${S.arrows.map(arrow).join("")}${S.blocks.map(block).join("")}`
    + key.map(([k, t], i) => `<g class="block ${k}"><rect class="back" x="${20 + i * 240}" y="${h + 6}" width="22" height="13" rx="3"/><text class="legend" x="${50 + i * 240}" y="${h + 17}">${t}</text></g>`).join("") + "</svg>";
  const at = new Map(S.blocks.map(b => [b.id, $(`#diagram [data-block="${b.id}"]`)])), lines = S.arrows.map((a, i) => $(`#diagram [data-arrow="${i}"]`));
  let seen = null, when = 0;
  const sum = list => { let k = 0; for (const n of list) k += page.level(views.cur(n)).flips; return k; };
  function text(el, s) { if (el.textContent !== s) el.textContent = s; }
  page.frames.push(() => {
    if (views.now !== "blocks") { seen = null; return; }
    const now = S.blocks.map(b => sum(b.nets)), wires = S.arrows.map(a => sum(a.nets)), t = page.ticks, note = page.playing(), slot = page.slot();
    if (seen && t !== when) {
      const edges = Math.max(Math.abs(t - when), 1);
      S.blocks.forEach((b, i) => {
        const k = now[i] - seen.now[i], q = at.get(b.id).querySelector(".glow");
        q.style.opacity = k > 0 ? 0.45 + 0.55 * Math.min(1, 6 * k / edges / b.nets.length) : 0;      // the slow parts glow less than the fast ones
      });
      lines.forEach((el, i) => el.classList.toggle("on", wires[i] > seen.wires[i]));
    }
    if (!seen || t !== when) { seen = {now, wires}; when = t; }
    for (const b of S.blocks) {
      const g = at.get(b.id), d = g.querySelectorAll(".lampdot");
      b.lamps.forEach((n, i) => { const c = `lampdot ${views.state(n)}`; if (d[i].getAttribute("class") !== c) d[i].setAttribute("class", c); });
      if (b.show === "note") text(g.querySelector(".sub"), note ? `${Player.note(note.hz)}  ${Math.round(note.hz)} Hz` : b.sub);
      if (b.show === "slot") text(g.querySelector(".sub"), slot >= 0 && page.listening ? `note ${slot + 1} of ${program.order.length}` : b.sub);
      g.classList.toggle("sel", !!page.picked && page.picked.block === b.id);
    }
    text($("#listen2"), page.listening ? "Pause" : "Listen to the chip"); $("#listen2").classList.toggle("on", page.listening);
  });
  views.watch.push(() => { for (const g of at.values()) g.querySelector(".glow").style.opacity = 0; });
  const root = $("#diagram"), hit = e => e.target.closest("[data-block]");
  root.addEventListener("click", e => { const g = hit(e); if (g) page.pick({block: g.dataset.block}); else if (!e.target.closest("button")) page.pick(null); });
  root.addEventListener("dblclick", e => { const g = hit(e); if (g && schematic) schematic.open(g.dataset.block); });
  root.addEventListener("keydown", e => { const g = hit(e); if (g && (e.key === "Enter" || e.key === " ")) { e.preventDefault(); e.stopPropagation(); page.pick({block: g.dataset.block}); } });
  $("#listen2").onclick = () => page.listen(!page.listening);
  return {at};
})() : null;
