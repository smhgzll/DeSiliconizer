// The melody in the ROM as notes to move, or as text. Every change is written into the ROM at once, as an edit like any other.
"use strict";
const roll = (() => {
  const {$, circuit} = page, tune = circuit && circuit.melody;
  if (!editor || !tune) return null;
  const view = $("#rollview"), cv = view.querySelector("canvas"), g = cv.getContext("2d"), score = $("#score"), LEFT = 40, longest = tune.longest;
  $("#melody").hidden = false;
  $("#length").innerHTML = Object.values(program.lengths).sort().map(v => `<option>${v}</option>`).join("");
  let notes = [], word = [], chosen = -1, drag = null, last = {midi: 76, length: 1}, now = -1, wrong = "";

  // ---- from the chip to the screen
  function sync() {
    const t = circuit.text;
    if (t) { notes = Melody.parse(t.text, longest); word = tune.encode(t.text, t).word; }
    else {
      notes = tune.decode(circuit.bits).map(q => ({midi: q.midi, length: q.length})); word = notes.map((_, i) => i);
      while (notes.length > 1 && notes[notes.length - 1].midi === null) notes.pop();
      word = word.map(i => i < notes.length ? i : -1);
    }
    score.value = t ? t.text : Melody.text(notes);
    $("#repeat").checked = !!t && t.repeat; $("#hz").value = tune.hz;
    chosen = Math.min(chosen, notes.length - 1); wrong = "";
    fresh(); page.redraw();
  }
  const total = () => notes.reduce((s, q) => s + q.length, 0), pitches = () => new Set(notes.map(q => q.midi).filter(q => q !== null)).size;
  function fresh() {
    const used = word.filter(i => i >= 0).length, q = notes[chosen];
    $("#room").textContent = `${used} of ${tune.size} places, ${pitches()} of ${tune.codes.length} pitches, ${(word.length ? units() * tune.seconds : 0).toFixed(1)} s`;
    $("#length").disabled = chosen < 0; if (q) $("#length").value = q.length;
    for (const b of ["rest", "remove"]) $(`[data-roll="${b}"]`).disabled = chosen < 0;
    const same = notes.findIndex((n, i) => n.midi !== null && n.length === 1 && notes[i + 1] && notes[i + 1].midi === n.midi);           // no room for a gap, see Melody.separate
    const e = $("#scorenote"); e.textContent = wrong || (same >= 0 ? `Notes ${same + 1} and ${same + 2} sound as one: make the first 2 long.` : "E5, D#5, R for a rest; :2 for the length."); e.classList.toggle("bad", !!wrong);
    editor.mark(chosen < 0 || $("#roll").hidden ? [] : word.flatMap((w, s) => w === chosen ? program.slots[s] : []).map(i => { const c = layout.cells[i]; return [c[2] - 1, c[3] - 1, c[2] + 11, c[3] + 7]; }));
  }
  function units() { const all = tune.decode(circuit.bits); return word.reduce((s, w, i) => s + (w >= 0 ? all[i].length : 0), 0); }

  // ---- from the screen to the chip
  const settings = () => ({repeat: $("#repeat").checked, apart: true, hz: tune.hz});
  function write(text, more = {}) {
    const op = {op: "melody", text, ...settings(), ...more}, was = tune.hz;
    let e;
    try { tune.hz = op.hz; e = tune.encode(text, op); } catch (x) { tune.hz = was; wrong = x.message; fresh(); page.redraw(); return false; }
    tune.hz = was;
    const n = Object.entries(e.set).filter(([i, v]) => circuit.bits[i] !== v).length;
    if (!n && op.hz === was && circuit.text && circuit.text.text === text && circuit.text.repeat === op.repeat) return true;
    return editor.apply(op, `Melody written: ${n} of ${circuit.bits.length} places of the ROM changed${e.tuned ? `, ${e.tuned} tones tuned` : ""}.`);
  }
  function commit() { const i = chosen; if (!notes.length) notes = [{midi: null, length: 1}]; if (!write(Melody.text(notes))) { const w = wrong; sync(); wrong = w; fresh(); } chosen = Math.min(i, notes.length - 1); fresh(); }

  // a short sound of the note that is being moved
  function hint(midi) {
    if (midi === null || page.listening) return;
    const c = hint.c || (hint.c = new AudioContext()), o = c.createOscillator(), v = c.createGain(), t = c.currentTime;
    c.resume(); if (hint.o) hint.o.stop(); hint.o = o;
    o.type = "square"; o.frequency.value = tune.hz / 2 / tune.tuning(midi).count; v.gain.setValueAtTime(0.12 * $("#volume").value / 50, t); v.gain.setTargetAtTime(0, t + 0.12, 0.03);
    o.connect(v).connect(c.destination); o.start(); o.stop(t + 0.3);
  }

  // ---- drawing
  let wide = 10, high = 10, low = 60, top = 84;
  function scale() {
    if (!drag) {
      const m = notes.map(q => q.midi).filter(q => q !== null), [a, b] = tune.range;
      low = Math.max(Math.min(...m, 74) - 3, a); top = Math.min(Math.max(...m, 72) + 3, b);
      while (top - low < 15) { if (low > a) low--; if (top < b) top++; if (low === a && top === b) break; }
    }
    const k = window.devicePixelRatio || 1, w = Math.max(view.clientWidth, LEFT + (total() + 5) * 9), h = view.clientHeight;
    if (cv.width !== Math.round(w * k) || cv.height !== Math.round(h * k)) { cv.width = Math.round(w * k); cv.height = Math.round(h * k); cv.style.width = w + "px"; }
    wide = (w - LEFT) / (total() + 5); high = (h - 18) / (top - low + 1);
    g.setTransform(k, 0, 0, k, 0, 0);
    return [w, h];
  }
  const y = m => (top - m) * high, starts = () => { let s = 0; return notes.map(q => (s += q.length) - q.length); };
  function draw() {
    if ($("#roll").hidden) return;
    const [w, h] = scale(), at = starts(), black = m => Melody.name(m).includes("#"), slot = page.slot(), playing = slot >= 0 ? word[slot] : -1;
    g.fillStyle = "#14161a"; g.fillRect(0, 0, w, h);
    g.font = `${Math.min(11, high * 0.95)}px system-ui, sans-serif`; g.textBaseline = "middle";
    for (let m = low; m <= top; m++) {
      g.fillStyle = black(m) ? "#181b21" : "#1e222a"; g.fillRect(LEFT, y(m), w, high - 0.5);
      if (high >= 8 || !black(m)) { g.fillStyle = "#a0a7b4"; g.fillText(Melody.name(m), 6, y(m) + high / 2); }
    }
    notes.forEach((q, i) => {
      const x = LEFT + at[i] * wide, long = q.length * wide, on = i === chosen, hot = i === playing;
      if (on) { g.fillStyle = "#ffffff14"; g.fillRect(x, 0, long, h - 18); }
      if (q.midi === null) { g.strokeStyle = on ? "#ffffff" : hot ? "#ffb52e" : "#4a5160"; g.setLineDash([3, 3]); g.strokeRect(x + 1.5, h - 40, long - 3, 14); g.setLineDash([]); }
      else {
        const up = Math.max(high - 1, 5);
        g.fillStyle = hot ? "#ffb52e" : on ? "#b9d4ff" : "#6f9bd6"; g.beginPath(); g.roundRect(x + 1, y(q.midi) + (high - up) / 2, long - 2, up, 2.5); g.fill();
        if (on) { g.strokeStyle = "#ffffff"; g.lineWidth = 1.5; g.stroke(); g.lineWidth = 1; }
      }
      if (hot) { g.fillStyle = "#ffb52e"; g.fillRect(x, h - 18, long, 3); if (playing !== now && view.scrollWidth > view.clientWidth) view.scrollLeft = x - view.clientWidth / 2; }
      if (i % 8 === 0) { g.fillStyle = "#a0a7b4"; g.font = "11px system-ui, sans-serif"; g.fillText(i + 1, x + 2, h - 7); }
    });
    now = playing;
  }
  page.frames.push(draw);

  // ---- pointer and keys
  const place = e => { const x = (e.offsetX - LEFT) / wide, at = starts(), i = at.findIndex((s, k) => x >= s && x < s + notes[k].length); return {x, i, end: i >= 0 && notes[i].length * wide - (x - at[i]) * wide < Math.min(6, wide / 3), midi: Math.min(Math.max(top - Math.floor(e.offsetY / high), low), top)}; };
  cv.addEventListener("pointerdown", e => {
    if (e.offsetX < LEFT) return hint(place(e).midi);
    const p = place(e); cv.focus({preventScroll: true}); cv.setPointerCapture(e.pointerId);
    if (p.i < 0) { if (p.x < total()) return; notes.push({midi: p.midi, length: last.length}); chosen = notes.length - 1; drag = {kind: "pitch"}; hint(p.midi); word = word.map(q => q); }
    else {
      chosen = p.i; const q = notes[p.i];
      if (p.end) drag = {kind: "length", from: p.x, was: q.length}; else { drag = {kind: "pitch", still: q.midi === p.midi}; if (q.midi !== p.midi) q.midi = p.midi; hint(q.midi); }
    }
    fresh(); page.redraw();
  });
  cv.addEventListener("pointermove", e => {
    const p = place(e);
    if (!drag) { cv.style.cursor = p.end ? "ew-resize" : "pointer"; return; }
    const q = notes[chosen], before = q.midi + "," + q.length;
    if (drag.kind === "length") q.length = Math.min(Math.max(Math.round(drag.was + p.x - drag.from), 1), longest); else if (q.midi !== p.midi) { q.midi = p.midi; hint(q.midi); }
    if (before !== q.midi + "," + q.length) { drag.still = false; fresh(); page.redraw(); }
  });
  const drop = () => { if (!drag) return; const d = drag; drag = null; last = {midi: notes[chosen].midi || last.midi, length: notes[chosen].length}; if (!d.still) commit(); else { fresh(); page.redraw(); } };
  cv.addEventListener("pointerup", drop); cv.addEventListener("pointercancel", () => { drag = null; sync(); });
  const set = f => { if (chosen < 0) return; f(notes[chosen]); const m = notes[chosen].midi; if (m !== null) { hint(m); last = {...notes[chosen]}; } commit(); };
  const ACT = {
    insert() { const q = chosen >= 0 ? notes[chosen] : last; notes.splice(chosen < 0 ? notes.length : chosen + 1, 0, {midi: q.midi === null ? last.midi : q.midi, length: q.length}); chosen = chosen < 0 ? notes.length - 1 : chosen + 1; commit(); },
    rest() { set(q => { q.midi = q.midi === null ? last.midi : null; }); },
    remove() { if (chosen < 0) return; notes.splice(chosen, 1); commit(); },
    play() { page.listen(false); page.restart(); page.listen(true); },
  };
  for (const b of document.querySelectorAll("[data-roll]")) b.onclick = () => ACT[b.dataset.roll]();
  const [lowest, highest] = [() => tune.range[0], () => tune.range[1]], move = k => set(q => { q.midi = Math.min(Math.max((q.midi === null ? last.midi : q.midi) + k, lowest()), highest()); });
  cv.addEventListener("keydown", e => {
    if (e.ctrlKey || e.metaKey || e.altKey) return;
    const go = k => { chosen = Math.min(Math.max(chosen + k, 0), notes.length - 1); const x = LEFT + starts()[chosen] * wide; if (x < view.scrollLeft + LEFT || x > view.scrollLeft + view.clientWidth - 60) view.scrollLeft = x - view.clientWidth / 2; hint(notes[chosen].midi); fresh(); page.redraw(); };
    const f = {ArrowLeft: () => go(-1), ArrowRight: () => go(1), ArrowUp: () => move(e.shiftKey ? 12 : 1), ArrowDown: () => move(e.shiftKey ? -12 : -1), Enter: ACT.insert, Insert: ACT.insert, Delete: ACT.remove, Backspace: ACT.remove, r: ACT.rest, R: ACT.rest, Escape: () => { chosen = -1; fresh(); page.redraw(); }}[e.key]
      || (/^[1-9]$/.test(e.key) && +e.key <= longest ? () => set(q => { q.length = +e.key; }) : null);
    if (f) { e.preventDefault(); e.stopPropagation(); f(); }
  });
  $("#length").onchange = e => set(q => { q.length = +e.target.value; });
  $("#write").onclick = () => { chosen = -1; write(score.value.trim()); };
  score.addEventListener("keydown", e => { if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) { e.preventDefault(); $("#write").click(); } });
  $("#repeat").onchange = () => write(circuit.text ? circuit.text.text : Melody.text(notes));
  $("#hz").onchange = e => { const v = Math.min(Math.max(Math.round(+e.target.value) || tune.own_hz, 20000), 90000); if (!write(circuit.text ? circuit.text.text : Melody.text(notes), {hz: v})) e.target.value = tune.hz; };
  const own = "On the chip as made", list = $("#example");
  list.innerHTML = ["Examples", own, ...Object.keys(Melody.EXAMPLES)].map((q, i) => `<option value="${i ? q : ""}">${q}</option>`).join("");
  list.onchange = () => { const q = list.value; list.value = ""; chosen = -1; if (q === own) { const hz = tune.hz; tune.hz = tune.own_hz; const t = Melody.text(tune.decode(tune.on_die)).replace(/( R(:\d)?)+$/, ""); tune.hz = hz; write(t, {hz: tune.own_hz, repeat: false}); } else if (q) { const {text, hz = tune.own_hz} = Melody.EXAMPLES[q]; write(text, {hz}); } };

  function show(on) {
    $("#roll").hidden = !on; $("#melody").classList.toggle("on", on); if (on) { $("#sound").hidden = false; $("#notes").classList.add("away"); } else $("#notes").classList.remove("away");
    fresh(); page.redraw();
  }
  $("#melody").onclick = () => show($("#roll").hidden);
  document.addEventListener("keydown", e => { if (/^m$/i.test(e.key) && !e.ctrlKey && !e.metaKey && !e.altKey && !/INPUT|SELECT|TEXTAREA/.test(e.target.tagName)) show($("#roll").hidden); });
  new ResizeObserver(() => page.redraw()).observe(view);
  editor.listeners.push(sync);
  sync();
  const where = i => { const r = cv.getBoundingClientRect(), q = notes[i]; return {x: r.x + LEFT + (starts()[i] + q.length / 2) * wide, y: r.y + y(q.midi) + high / 2, h: high, w: q.length * wide}; };
  return {show, place: where, seconds: () => 0.4 + units() * tune.seconds + 0.2};
})();
if (editor) editor.begin();
if (roll && new URLSearchParams(location.hash.slice(1)).has("melody")) roll.show(true);
