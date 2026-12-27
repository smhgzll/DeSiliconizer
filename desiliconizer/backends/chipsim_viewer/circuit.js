// The circuit as parts on a grid: wires, strips, contacts and transistors that can be cut, joined, added and taken away.
//
// Without edits the nets are exactly those of the analysis. Every part knows what it touches; after an edit the nets are found anew
// from these links, so a wire that is cut falls into two nets and a wire that is drawn joins what it touches. Where the analysis
// joined parts that do not touch in the drawing (through the substrate, or by a rule), a link to the hub of the net stands for it.
"use strict";

const WIRE = 3, GATE = 6, CUT = 3;                 // grid units
const touch = (a, b) => { const x = Math.min(a[2], b[2]) - Math.max(a[0], b[0]), y = Math.min(a[3], b[3]) - Math.max(a[1], b[1]); return x >= 0 && y >= 0 && Math.max(x, y) > 0; };   // more than a corner
const overlap = (a, b) => Math.min(a[2], b[2]) > Math.max(a[0], b[0]) && Math.min(a[3], b[3]) > Math.max(a[1], b[1]);
const within = (b, x, y) => x >= b[0] && x <= b[2] && y >= b[1] && y <= b[3];
const middle = (a, b) => [(Math.max(a[0], b[0]) + Math.min(a[2], b[2])) / 2, (Math.max(a[1], b[1]) + Math.min(a[3], b[3])) / 2];
const away = (b, x, y) => Math.max(b[0] - x, x - b[2], 0) + Math.max(b[1] - y, y - b[3], 0);

class Index {                                      // which boxes lie near a place
  constructor(size = 48) { this.size = size; this.at = new Map(); }
  *keys(b) { const s = this.size; for (let i = Math.floor(b[0] / s); i <= Math.floor(b[2] / s); i++) for (let j = Math.floor(b[1] / s); j <= Math.floor(b[3] / s); j++) yield i * 65536 + j; }
  add(p) { for (const k of this.keys(p.box)) this.at.has(k) ? this.at.get(k).add(p) : this.at.set(k, new Set([p])); }
  remove(p) { for (const k of this.keys(p.box)) if (this.at.has(k)) this.at.get(k).delete(p); }
  near(b) { const out = new Set(); for (const k of this.keys(b)) for (const p of this.at.get(k) || []) out.add(p); return out; }
}

class Circuit {
  // program: what the places of a mask ROM mean, see melody.js, or null
  constructor(layout, transdefs, chip, melody = null) {
    Object.assign(this, {layout, chip, melody});
    this.original = transdefs.map((t, i) => ({name: t[0], gate: t[1], a: t[2], b: t[3], nmos: !t[6], w: chip.devices[i][0], l: chip.devices[i][1]}));
    this.top = Math.max(chip.vdd, chip.gnd, chip.nets, ...this.original.map(t => Math.max(t.gate, t.a, t.b)), ...layout.metal.map(q => q[0]), ...layout.diff.map(q => q[0]));
    this.base();
    this.ops = []; this.undone = [];
    this.restart(); this.solve();
  }

  // ---- parts: {id, k, box, net, ...} with k: m metal, d diffusion, c contact, f one channel of a transistor, j jumper
  base() {
    const parts = this.parts = new Map(), {layout, chip} = this, put = p => { parts.set(p.id, p); return p; };
    this.links = []; this.index = new Index(); this.gone = new Set();
    layout.metal.forEach((q, i) => put({id: "m" + i, k: "m", net: q[0], box: q.slice(1, 5)}));
    layout.diff.forEach((q, i) => put({id: "d" + i, k: "d", net: q[0], n: !!q[1], box: q.slice(2, 6)}));
    layout.contacts.forEach((q, i) => put({id: "c" + i, k: "c", net: q[0], box: [q[1], q[2], q[1] + WIRE, q[2] + WIRE], conf: q[3]}));
    this.bits = layout.cells.map(c => c[8]);
    layout.cells.forEach((c, i) => {
      put({id: "p" + i, k: "m", net: c[8] ? c[7] : this.rail(c), box: [c[2], c[3], c[2] + 10, c[3] + GATE], cell: i});
      put(this.neck(i, c[8]));
    });
    this.original.forEach((t, i) => {
      const f = layout.devices[i], size = f.map(b => Math.max(...b.map(q => q[4] ? q[2] - q[0] : q[3] - q[1]), 1)), all = size.reduce((a, b) => a + b, 0);
      f.forEach((b, k) => put({id: `${t.name}#${k}`, k: "f", of: t.name, nmos: t.nmos, w: t.w * (f.length > 1 ? size[k] / all : 1), l: t.l, whole: t, boxes: b,
                               box: [Math.min(...b.map(q => q[0])), Math.min(...b.map(q => q[1])), Math.max(...b.map(q => q[2])), Math.max(...b.map(q => q[3]))]}));
    });
    for (const p of parts.values()) this.index.add(p);
    const link = (a, b, at) => this.links.push([a, b, at[0], at[1]]);
    for (const p of parts.values()) {
      if (p.k === "f") {
        const t = p.whole;
        for (const [end, k, net] of [["g", "m", t.gate], ["a", "d", t.a], ["b", "d", t.b]]) {
          let any = false;
          for (const q of this.index.near(p.box)) if (q.k === k && q.net === net) {
            const b = p.boxes.find(b => k === "m" ? overlap(b, q.box) : touch(b, q.box));
            if (b) { link(`${p.id}:${end}`, q.id, middle(b, q.box)); any = true; }
          }
          if (!any) link(`${p.id}:${end}`, "N" + net, [p.box[0], p.box[1]]);
        }
      } else for (const q of this.index.near(p.box)) {
        if (q.id <= p.id || q.net !== p.net || q.k === "f") continue;
        if (q.k === p.k || p.k === "c" || q.k === "c") if (touch(p.box, q.box)) link(p.id, q.id, middle(p.box, q.box));
      }
    }
    // one hub for every net: it holds the piece with the largest part, and all pieces that do not touch it
    const uf = this.union(), piece = new Map();
    for (const p of parts.values()) {
      if (p.k === "f" || !p.net) continue;
      const r = uf.find(p.id), a = (p.box[2] - p.box[0]) * (p.box[3] - p.box[1]), old = piece.get(r);
      if (!old || a > old[0]) piece.set(r, [a, p]);
    }
    for (const [, p] of piece.values()) link(p.id, "N" + p.net, [p.box[0], p.box[1]]);
    this.first = {parts: new Map(parts), links: this.links.slice(), bits: this.bits.slice()};
  }

  rail(c) { const t = this.original[c[0]]; return t.nmos ? this.chip.gnd : this.chip.vdd; }

  // the short wire between the gate of a place and the line (1) or the wire that keeps it off (0)
  neck(i, bit) {
    const c = this.layout.cells[i], y = c[3] + (GATE - WIRE) / 2, y0 = Math.floor(y), right = bit ? c[4] > 0 : c[4] < 0, x = bit ? c[5] : c[6];
    return {id: "k" + i, k: "m", net: bit ? c[7] : this.rail(c), box: right ? [c[2] + 10, y0, x, y0 + WIRE] : [x, y0, c[2], y0 + WIRE], cell: i};
  }

  union() {
    const up = new Map();
    const find = i => {
      let r = i;
      while (up.has(r)) r = up.get(r);
      while (up.has(i)) { const n = up.get(i); if (n !== r) up.set(i, r); i = n; if (i === r) break; }
      return r;
    };
    for (const [a, b] of this.links) { const x = find(a), y = find(b); if (x !== y) up.set(x, y); }
    return {find};
  }

  restart() {
    this.parts = new Map(this.first.parts); this.links = this.first.links.slice(); this.bits = this.first.bits.slice();
    this.index = new Index(); for (const p of this.parts.values()) this.index.add(p);
    this.count = 0; this.text = null;
    if (this.melody) this.melody.hz = this.melody.own_hz;
  }

  // ---- nets
  solve() {
    const uf = this.union(), hubs = new Map(), {vdd, gnd} = this.chip;
    const netOf = this.netOf = new Map(), seen = new Set();
    for (const [a, b] of this.links) for (const h of [a, b]) if (h[0] === "N" && !seen.has(h)) {
      seen.add(h);
      const r = uf.find(h); hubs.has(r) ? hubs.get(r).push(+h.slice(1)) : hubs.set(r, [+h.slice(1)]);
    }
    this.joined = []; this.fresh = new Map(); this.renamed = new Map();
    let next = this.top;
    const number = new Map();
    for (const [r, h] of hubs) {
      h.sort((p, q) => p - q);
      if (h.includes(vdd) && h.includes(gnd)) throw new Error("This would connect power and ground.");
      number.set(r, h.includes(vdd) ? vdd : h.includes(gnd) ? gnd : h[0]);
      if (h.length > 1) { this.joined.push(h); for (const q of h) this.renamed.set(q, number.get(r)); }
    }
    const net = (id, from) => {                                                     // from: the net it was cut from, -1 for none
      const r = uf.find(id);
      if (!number.has(r)) { number.set(r, from ? ++next : 0); if (from) this.fresh.set(next, from); }
      return number.get(r);
    };
    const all = [...this.parts.values()], wires = all.filter(p => p.k !== "f");
    for (const p of wires) if (p.net) net(p.id, p.net);
    for (const p of all) if (p.k === "f") for (const e of "gab") net(`${p.id}:${e}`, -1);
    for (const p of wires) if (p.id[0] === "x") net(p.id, -1);
    for (const p of wires) netOf.set(p.id, net(p.id, 0));                           // 0: metal that never led anywhere
    this.devices = []; this.boxes = []; this.fingers = [];
    let last = null;
    for (const p of this.parts.values()) if (p.k === "f") {
      const g = net(p.id + ":g", -1), a = net(p.id + ":a", -1), b = net(p.id + ":b", -1);
      if (last && last.of === p.of) {
        const same = last.sets.find(d => d.gate === g && d.a === a && d.b === b);
        if (same) { same.w += p.w; same.n++; const i = this.devices.indexOf(same, last.at); this.boxes[i].push(...p.boxes); this.fingers[i].push(p.id); continue; }
      } else last = {of: p.of, sets: [], at: this.devices.length};
      const d = {name: p.of, gate: g, a, b, nmos: p.nmos, w: p.w, l: p.l, n: 1, whole: p.whole};
      last.sets.push(d); this.devices.push(d); this.boxes.push([...p.boxes]); this.fingers.push([p.id]);
      if (last.sets.length > 1) d.name = `${p.of}.${last.sets.length - 1}`;
    }
    for (const d of this.devices) {                                                 // the numbers of the analysis, not a sum of shares
      if (d.whole && d.n === this.layout.devices[+d.whole.name.slice(1)].length) d.w = d.whole.w;
      delete d.n; delete d.whole;
    }
    this.last = next;
    return this;
  }

  current(n) { return this.renamed.has(n) ? this.renamed.get(n) : n; }               // the net that a net of the analysis belongs to now

  // ---- edits; every op is plain data, so a list of them can be stored, repeated and undone
  put(p) { this.parts.set(p.id, p); this.index.add(p); }
  drop(id) { const p = this.parts.get(id); this.index.remove(p); this.parts.delete(id); }
  unlink(ids) {
    const own = q => ids.has(q) || ids.has(q.split(":")[0]);
    this.links = this.links.filter(q => !own(q[0]) && !own(q[1]));
  }

  connect(p) {                                                                       // a new part is joined to all that it touches
    for (const q of this.index.near(p.box)) {
      if (q === p) continue;
      if (q.k === "f") {
        if (p.k === "m" && q.boxes.some(b => overlap(b, p.box))) this.links.push([p.id, q.id + ":g", ...middle(p.box, q.box)]);
      } else if (q.k !== "j" && (q.k === p.k ? p.k !== "d" || p.n === q.n : p.k === "c" || q.k === "c") && touch(p.box, q.box)) this.links.push([p.id, q.id, ...middle(p.box, q.box)]);
    }
  }

  // the conductor that lies on top at a place
  top_at(x, y, skip, kinds = "mcd") {
    let best = null;
    const rank = {m: 3, c: 2, d: 1};
    for (const q of this.index.near([x, y, x, y])) if (kinds.includes(q.k) && q !== skip && within(q.box, x, y) && (!best || rank[q.k] > rank[best.k])) best = q;
    return best;
  }

  perform(op) {
    if (op.op === "bits") return this.write(op.set);
    if (op.op === "melody") { this.melody.hz = op.hz; this.write(this.melody.encode(op.text, op).set); this.text = op; return; }
    const id = "x" + this.count++;                                                   // only edits that can make parts are counted
    if (op.op === "wire") {
      const {pts, w = WIRE, layer} = op;
      if (layer === "j") {
        const p = {id, k: "j", net: 0, pts, box: [Math.min(...pts.map(q => q[0])), Math.min(...pts.map(q => q[1])), Math.max(...pts.map(q => q[0])), Math.max(...pts.map(q => q[1]))]};
        const ends = [pts[0], pts[pts.length - 1]].map(q => this.top_at(...q));
        if (!ends[0] || !ends[1]) throw new Error("A jumper has to begin and end on a wire, a strip or a contact.");
        this.put(p); ends.forEach((q, i) => this.links.push([id, q.id, ...(i ? pts[pts.length - 1] : pts[0])]));
        return;
      }
      const made = [];
      for (let i = 1; i < pts.length; i++) {
        const [a, b] = [pts[i - 1], pts[i]], h = w / 2, p = {id: `${id}.${i}`, k: layer, net: 0, box: [Math.min(a[0], b[0]) - h, Math.min(a[1], b[1]) - h, Math.max(a[0], b[0]) + h, Math.max(a[1], b[1]) + h].map(Math.round)};
        if (layer === "d") p.n = !!op.n;
        this.put(p); this.connect(p); made.push(p);
      }
      return;
    }
    if (op.op === "contact") { const p = {id, k: "c", net: 0, conf: null, box: [op.x, op.y, op.x + WIRE, op.y + WIRE]}; this.put(p); this.connect(p); return; }
    if (op.op === "transistor") return this.transistor(id, op);
    if (op.op === "delete") {
      const ids = new Set(op.ids.filter(i => this.parts.has(i)));
      if (!ids.size) throw new Error("There is nothing to delete.");
      this.unlink(ids);
      for (const i of ids) { this.spoil(this.parts.get(i)); this.drop(i); }
      return;
    }
    if (op.op === "cut") return this.cut(op.layer, op.box, id);
    if (op.op === "set") {
      for (const i of op.ids) {
        const p = this.parts.get(i);
        if (!p || p.k !== "f") throw new Error("This transistor is gone.");
        const q = {...p, whole: null}; if (op.nmos !== undefined) q.nmos = op.nmos; if (op.w) q.w = op.w / op.ids.length; if (op.l) q.l = op.l;
        this.parts.set(i, q); this.index.remove(p); this.index.add(q);
      }
      return;
    }
    if (op.op === "terminal") return this.terminal(id, op);
    throw new Error(`Unknown edit "${op.op}".`);
  }

  // one end of a transistor goes to another part; the new connection is drawn like a jumper
  terminal(id, {ids, end, to, at}) {
    if (!this.parts.has(to)) throw new Error("There is nothing to connect to.");
    const from = ids.map(i => this.parts.get(i));
    if (from.some(p => !p)) throw new Error("This transistor is gone.");
    const own = new Set(ids.map(i => `${i}:${end}`)), old = this.links.filter(q => own.has(q[0]) || own.has(q[1])).map(q => own.has(q[0]) ? q[1] : q[0]).filter(q => this.parts.has(q) && this.parts.get(q).wired);
    this.links = this.links.filter(q => !own.has(q[0]) && !own.has(q[1]));
    for (const q of old) { this.unlink(new Set([q])); this.drop(q); }                // a jumper that did the same before
    from.forEach((p, i) => {
      const b = p.box, a = [Math.round((b[0] + b[2]) / 2), Math.round((b[1] + b[3]) / 2)];
      const j = {id: `${id}.${i}`, k: "j", net: 0, wired: true, pts: [a, [at[0], a[1]], at], box: [Math.min(a[0], at[0]), Math.min(a[1], at[1]), Math.max(a[0], at[0]), Math.max(a[1], at[1])]};
      this.put(j); this.links.push([`${p.id}:${end}`, j.id, ...a], [j.id, to, ...at]);
    });
  }

  spoil(p) { if (p.cell !== undefined && p.id[0] !== "p") this.bits[p.cell] = null; }          // its wire was cut or deleted: the bit has to be written again

  // a standard transistor: gate over the channel, a strip with a contact at both ends. x, y: corner of the channel
  transistor(id, {x, y, nmos, upright, w, l}) {
    const u = this.layout.unit, W = w || 8, turn = b => upright ? [x + b[0], y + b[1], x + b[2], y + b[3]] : [x + b[1], y + b[0], x + b[3], y + b[2]], E = 7, m = Math.floor((W - WIRE) / 2);
    const parts = [{id: id + ":G", k: "m", box: turn([-2, 0, W + 2, GATE])}, {id: id + ":A", k: "d", n: nmos, box: turn([0, -E, W, 0])}, {id: id + ":B", k: "d", n: nmos, box: turn([0, GATE, W, GATE + E])},
      {id: id + ":CA", k: "c", conf: null, box: turn([m, -E + 1, m + WIRE, -E + 1 + WIRE])}, {id: id + ":CB", k: "c", conf: null, box: turn([m, GATE + E - 1 - WIRE, m + WIRE, GATE + E - 1])}];
    parts.push({id: id + ":MA", k: "m", box: parts[3].box.slice()}, {id: id + ":MB", k: "m", box: parts[4].box.slice()});
    for (const p of parts) { p.net = 0; this.put(p); this.connect(p); }
    const f = {id: id + "#0", k: "f", of: id, nmos, w: W * u, l: l || 9 * u, whole: null, boxes: [[...turn([0, 0, W, GATE]), upright ? 1 : 0]], box: turn([0, 0, W, GATE])};
    this.put(f);
    this.links.push([f.id + ":g", id + ":G", x, y], [f.id + ":a", id + ":A", x, y], [f.id + ":b", id + ":B", x, y]);
  }

  // take away all of a layer inside a box; what is left keeps its links
  cut(layer, box, id) {
    let n = 0, any = false;
    for (const p of [...this.index.near(box)]) {
      if (p.k !== layer || !overlap(p.box, box)) continue;
      any = true;
      const b = p.box, left = [[b[0], b[1], Math.max(box[0], b[0]), b[3]], [Math.min(box[2], b[2]), b[1], b[2], b[3]],
        [Math.max(b[0], box[0]), b[1], Math.min(b[2], box[2]), box[1]], [Math.max(b[0], box[0]), box[3], Math.min(b[2], box[2]), b[3]]].filter(q => q[2] > q[0] && q[3] > q[1]);
      const made = left.map(q => ({...p, id: `${id}.${n++}`, box: q}));
      this.spoil(p); this.drop(p.id);
      const old = this.links.filter(q => q[0] === p.id || q[1] === p.id);
      this.unlink(new Set([p.id]));
      for (const q of made) this.put(q);
      for (const [a, c, x, y] of old) {
        const near = made.reduce((m, q) => !m || away(q.box, x, y) < away(m.box, x, y) ? q : m, null), other = a === p.id ? c : a, o = this.parts.get(other.split(":")[0]);
        if (!near) continue;
        // a part that lies along the cut wire may touch both ends of it
        const all = o && o.k !== "f" ? made.filter(q => touch(q.box, o.box)) : [near];
        for (const q of all.length ? all : other[0] === "N" ? [near] : []) this.links.push([q.id, other, x, y]);
      }
      made.forEach((q, i) => made.forEach((o, j) => { if (i < j && touch(q.box, o.box)) this.links.push([q.id, o.id, ...middle(q.box, o.box)]); }));
    }
    if (!any) throw new Error("There is nothing to cut here.");
  }

  // the piece that the cut tool takes out of a wire at this place: all of its width
  cut_box(p, x, y) {
    const level = p.box[2] - p.box[0] >= p.box[3] - p.box[1], k = level ? 0 : 1, c = Math.round((level ? x : y) - CUT / 2), lo = Math.min(Math.max(c, p.box[k]), Math.max(p.box[k + 2] - CUT, p.box[k]));
    const b = level ? [lo, p.box[1], lo + CUT, p.box[3]] : [p.box[0], lo, p.box[2], lo + CUT];
    for (const q of this.index.near(b)) if (q.k === p.k && this.netOf.get(q.id) === this.netOf.get(p.id) && overlap(q.box, b) && (q.box[k + 2] - q.box[k]) > (q.box[3 - k] - q.box[1 - k])) {
      b[1 - k] = Math.min(b[1 - k], q.box[1 - k]); b[3 - k] = Math.max(b[3 - k], q.box[3 - k]);
    }
    return b;
  }

  write(set) {                                                                        // bits of the mask ROM: {place: 0 or 1}
    const change = Object.entries(set).filter(([i, v]) => this.bits[i] !== v), ids = new Set();
    for (const [i] of change) for (const v of [0, 1]) for (const p of this.index.near(this.neck(+i, v).box)) if (p.cell === +i && p.id[0] !== "p") ids.add(p.id);
    this.unlink(ids);
    for (const i of ids) this.drop(i);
    for (const [i, v] of change) {
      if (!this.parts.has("p" + i)) { this.bits[i] = null; continue; }                // somebody deleted this gate
      const p = this.neck(+i, v); this.bits[i] = v;
      this.put(p); this.connect(p);
    }
  }

  // one more edit. If it is not possible nothing changes, and the reason is thrown
  edit(op) {
    const keep = [new Map(this.parts), this.links.slice(), this.bits.slice(), this.count, this.text];
    try { this.perform(op); this.solve(); } catch (e) {
      [this.parts, this.links, this.bits, this.count, this.text] = keep;
      this.index = new Index(); for (const p of this.parts.values()) this.index.add(p);
      this.solve();
      throw e;
    }
    this.ops.push(op); this.undone = [];
    return this;
  }
  replay(ops) { this.restart(); for (const op of ops) this.perform(op); this.ops = ops; this.solve(); return this; }
  undo() { if (!this.ops.length) return false; this.undone.push(this.ops[this.ops.length - 1]); this.replay(this.ops.slice(0, -1)); return true; }
  redo() { const op = this.undone.pop(); if (!op) return false; const u = this.undone; this.replay([...this.ops, op]); this.undone = u; return true; }

  // ---- what lies at a place, the topmost first; x and y in grid units
  at(x, y) {
    const out = [], near = [...this.index.near([x, y, x, y])];
    this.fingers.forEach((f, i) => { if (this.boxes[i].some(b => within(b, x, y))) out.push({device: i}); });
    for (const k of ["j", "c", "m", "d"]) for (const p of near) {
      if (p.k !== k || !(k === "j" ? p.pts.some((q, i) => i && away([Math.min(q[0], p.pts[i - 1][0]), Math.min(q[1], p.pts[i - 1][1]), Math.max(q[0], p.pts[i - 1][0]), Math.max(q[1], p.pts[i - 1][1])], x, y) <= 1) : within(p.box, x, y))) continue;
      out.push({net: this.netOf.get(p.id), part: p.id});
    }
    return out;
  }

  // ---- files
  save() {
    const edits = this.ops.filter((q, i) => !(q.op === "melody" && this.ops[i + 1] && this.ops[i + 1].op === "melody"));             // a melody replaces the one before it
    return {format: "desiliconizer-edits", version: 1, chip: this.chip.name, layout: this.layout.id, edits};
  }
  load(q) {
    if (!q || q.format !== "desiliconizer-edits" || !Array.isArray(q.edits)) throw new Error("This is not a file of edits from this page.");
    if (q.chip !== this.chip.name) throw new Error(`These edits belong to another chip, "${q.chip}".`);
    let ops = q.edits, note = "";
    if (q.layout !== this.layout.id) {                                                // places have moved since; only a melody still means the same
      ops = this.melody ? ops.filter(o => o.op === "melody") : [];
      if (!ops.length) throw new Error("These edits were made on an older analysis of this chip and do not fit the drawing any more.");
      note = "The drawing has changed since these edits were saved, so only the melody was taken over.";
    }
    const old = this.ops;
    try { this.replay(ops); } catch (e) { this.replay(old); throw e; }
    this.undone = [];
    return note;
  }

  spice(name) {
    const u = this.layout.um, size = v => u ? `${(v * u).toFixed(2)}u` : `${v.toFixed(1)}u`, word = n => n === this.chip.gnd ? "0" : name(n).replace(/[^A-Za-z0-9_]/g, "_");
    const rows = this.devices.map(d => `M${d.name.replace(".", "_")} ${word(d.b)} ${word(d.gate)} ${word(d.a)} ${d.nmos ? "0" : word(this.chip.vdd)} ${d.nmos ? "nch" : "pch"} W=${size(d.w)} L=${size(d.l)}`);
    return [`* ${this.chip.name}, read from die photographs by DeSiliconizer, with ${this.ops.length} edits made by hand`, `* Sizes ${u ? "come from the scale of the photograph" : "are in pixels, written as micrometres"}. The models are placeholders.`,
      ".model nch nmos level=1 vto=0.8 kp=20u", ".model pch pmos level=1 vto=-0.8 kp=8u", ...rows, ".end", ""].join("\n");
  }

  svg() {
    const css = {pwell: "#23302c", ndiff: "#2c7a4e", pdiff: "#86386a", metal: "#a9b1bd", channel: "#f0d77a", contact: "#14161a", jumper: "#ff9d3b"}, by = Object.fromEntries(Object.keys(css).map(k => [k, []]));
    const r = b => `M${b[0]} ${b[1]}H${b[2]}V${b[3]}H${b[0]}Z`;
    let x1 = 0, y1 = 0;
    for (const p of this.parts.values()) {
      x1 = Math.max(x1, p.box[2]); y1 = Math.max(y1, p.box[3]);
      if (p.k === "f") for (const b of p.boxes) by.channel.push(r(b)); else if (p.k === "j") by.jumper.push("M" + p.pts.map(q => q.join(" ")).join("L"));
      else by[p.k === "m" ? "metal" : p.k === "c" ? "contact" : p.n ? "ndiff" : "pdiff"].push(r(p.box));
    }
    const o = this.layout.um ? this.layout.unit * this.layout.um : null;
    return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="-10 -10 ${x1 + 20} ${y1 + 20}"${o ? ` width="${((x1 + 20) * o / 1000 * 10).toFixed(1)}cm"` : ""}>\n<title>${this.chip.name}</title>\n<rect x="-10" y="-10" width="100%" height="100%" fill="#14161a"/>\n`
      + Object.entries(by).filter(([, v]) => v.length).map(([k, v]) => k === "jumper" ? `<path id="${k}" fill="none" stroke="${css[k]}" stroke-width="1.6" d="${v.join("")}"/>` : `<path id="${k}" fill="${css[k]}"${k === "metal" ? ' fill-opacity=".72"' : k === "channel" ? ' fill-opacity=".8"' : ""} d="${v.join("")}"/>`).join("\n") + "\n</svg>\n";
  }
}

if (typeof module !== "undefined") module.exports = {Circuit, Index, touch, overlap};
