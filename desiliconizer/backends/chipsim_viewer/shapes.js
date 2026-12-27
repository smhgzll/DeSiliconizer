// Boxes on the grid -> the outline around all of them, so that the parts of a net show as one clean shape.
"use strict";

// loops of corners; outer borders and holes run in opposite directions
function trace(boxes) {
  if (boxes.length === 1) { const [a, b, c, d] = boxes[0]; return [[[a, b], [c, b], [c, d], [a, d]]]; }
  const xs = [...new Set(boxes.flatMap(b => [b[0], b[2]]))].sort((a, b) => a - b), ys = [...new Set(boxes.flatMap(b => [b[1], b[3]]))].sort((a, b) => a - b);
  const ix = new Map(xs.map((x, i) => [x, i])), iy = new Map(ys.map((y, i) => [y, i])), w = xs.length + 1, h = ys.length + 1, full = new Uint8Array(w * h);        // with an empty border
  for (const b of boxes) for (let j = iy.get(b[1]), e = iy.get(b[3]); j < e; j++) full.fill(1, (j + 1) * w + ix.get(b[0]) + 1, (j + 1) * w + ix.get(b[2]) + 1);
  const out = new Map(), edge = (a, b) => { const q = out.get(a); q ? q.push(b) : out.set(a, [b]); };            // from corner to corner, corner = row * w + column
  for (let j = 1; j < h; j++) for (let i = 1, k = j * w + 1; i < w; i++, k++) {
    if (!full[k]) continue;
    const c = (j - 1) * w + i - 1;
    if (!full[k - w]) edge(c, c + 1);
    if (!full[k + 1]) edge(c + 1, c + 1 + w);
    if (!full[k + w]) edge(c + 1 + w, c + w);
    if (!full[k - 1]) edge(c + w, c);
  }
  const loops = [];
  for (const [start, q] of out) while (q.length) {
    const loop = [];
    let at = start, step = 0;
    do {
      const n = out.get(at);
      let i = 0;
      if (n.length > 1) i = Math.max(n.findIndex(b => b - at === (step === 1 ? w : step === w ? -1 : step === -1 ? -w : 1)), 0);        // two corners meet: stay on the same shape
      const next = n.splice(i, 1)[0];
      if (next - at !== step) loop.push([xs[at % w], ys[Math.floor(at / w)]]);
      step = next - at; at = next;
    } while (at !== start);
    if (loop.length > 1 && (loop[0][0] === loop[1][0]) === (loop[0][0] === loop[loop.length - 1][0])) loop.shift();                // the start lay in the middle of a side
    loops.push(loop);
  }
  return loops;
}

function outline(boxes) {
  const p = new Path2D();
  for (const loop of trace(boxes)) { loop.forEach((q, i) => i ? p.lineTo(q[0], q[1]) : p.moveTo(q[0], q[1])); p.closePath(); }
  return p;
}

if (typeof module !== "undefined") module.exports = {trace};
