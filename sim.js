// Switch-level simulator: the same rules and constants as desiliconizer/verify/emulate.py (SwitchSim).
// A test runs both side by side; change them together.
//
// Sound needs the chip at full speed, about 90,000 clock edges a second. The circuit falls into some hundred small parts that
// take the same few states again and again. What a part does in a state is worked out once, by group() and targets(), and kept.
// Every state also remembers which state follows if one net switches, so a running chip mostly follows links.
"use strict";

class Heap {                                   // smallest first; entries are arrays, compared in order
  constructor() { this.a = []; }
  get size() { return this.a.length; }
  get top() { return this.a[0]; }
  static less(p, q) {
    for (let i = 0; i < p.length; i++) if (p[i] !== q[i]) return p[i] < q[i];
    return false;
  }
  push(e) {
    const a = this.a; let i = a.push(e) - 1;
    while (i > 0) {
      const p = (i - 1) >> 1;
      if (!Heap.less(e, a[p])) break;
      a[i] = a[p]; i = p;
    }
    a[i] = e;
  }
  pop() {
    const a = this.a, out = a[0], e = a.pop(), n = a.length;
    if (n) {
      let i = 0;
      for (;;) {
        let c = 2 * i + 1;
        if (c >= n) break;
        if (c + 1 < n && Heap.less(a[c + 1], a[c])) c++;
        if (!Heap.less(a[c], e)) break;
        a[i] = a[c]; i = c;
      }
      a[i] = e;
    }
    return out;
  }
}

class SwitchSim {
  static CLOCK = 0.02;                           // delay of a net that switches pass gates, against any other
  static P_SLOWER = 2.5;
  static STRONG = 0.65;
  static LATCH = 12;
  static MEMORY = 2e7;                           // numbers kept about all states; with more it starts afresh

  // devices: [{gate, a, b, nmos, w, l}], a and b being the two ends of the channel
  constructor(devices, vdd, gnd) {
    this.devices = devices; this.vdd = vdd; this.gnd = gnd;
    let top = Math.max(vdd, gnd);
    for (const t of devices) top = Math.max(top, t.gate, t.a, t.b);
    const n = this.n = top + 1;
    this.chan = Array.from({length: n}, () => []);
    this.gates = Array.from({length: n}, () => []);
    this.cap = new Float64Array(n).fill(0.2);
    this.slow = new Float64Array(n).fill(1);
    const rail = q => q === vdd || q === gnd;
    for (const t of devices) {
      const r = Math.max(t.l, 1) / Math.max(t.w, 1) * (t.nmos ? 1 : SwitchSim.P_SLOWER), on = t.nmos ? 1 : 0;
      this.chan[t.a].push([t.b, t.gate, on, r]);
      this.chan[t.b].push([t.a, t.gate, on, r]);
      this.gates[t.gate].push(t);
      this.cap[t.gate] += t.w * t.l / 1000;
      this.cap[t.a] += t.w / 200;
      this.cap[t.b] += t.w / 200;
      if (!rail(t.a) && !rail(t.b)) this.slow[t.gate] = SwitchSim.CLOCK;
    }
    this.v = new Uint8Array(n);
    this.v[vdd] = 1;
    this.forced = new Map();
    this.undefined = new Set();
    this.changed = []; this.changes = 0;         // the first `changes` entries: nets that switched in the last call, some more than once
    this.flips = new Uint8Array(n);
    this.dueAt = new Float64Array(n);
    this.dueTo = new Int8Array(n).fill(-1);      // -1: no change on its way
    this.at = new Float64Array(1024); this.what = new Int32Array(1024);        // changes on their way, 2 * net + level, the next one last
    this.wake = []; this.woken = 0;
    this.parts();
    const all = [];
    for (let q = 0; q < n; q++) if (this.chan[q].length || this.gates[q].length) all.push(q);
    this.settle(all);
  }

  // Parts: nets joined by channels, conducting or not, with the rails as borders. A part depends on the levels of its nets and
  // gates and on which of its nets are forced. A cause is a reason to look at a part again: one of its gates switched, which
  // concerns the ends of those channels, or somebody asked for one of its nets.
  parts() {
    const n = this.n, rail = q => q === this.vdd || q === this.gnd, part = this.part = new Int32Array(n).fill(-1), of = [], slot = [];
    this.reads = []; this.asks = [];             // of every part: the nets it depends on, and the nets behind every cause
    const moves = Array.from({length: n}, () => []), wakes = Array.from({length: n}, () => []);
    this.self = new Int32Array(n).fill(-1);      // the cause "somebody asked" of every net
    for (let s = 0; s < n; s++) {
      if (part[s] >= 0 || rail(s)) continue;
      const c = this.reads.length, nets = [s], ends = new Map();
      part[s] = c;
      for (let i = 0; i < nets.length; i++) for (const [m, g] of this.chan[nets[i]]) {
        if (!rail(g)) ends.has(g) ? ends.get(g).add(nets[i]) : ends.set(g, new Set([nets[i]]));
        if (!rail(m) && part[m] < 0) { part[m] = c; nets.push(m); }
      }
      const reads = [...new Set([...nets, ...ends.keys()])], asks = [];
      const cause = w => { of.push(c); slot.push(reads.length + asks.length); asks.push(w); return of.length - 1; };
      reads.forEach((q, i) => moves[q].push(c, i));
      for (const q of nets) this.self[q] = cause([q]);
      for (const [g, w] of ends) wakes[g].push(cause([...w]));
      this.reads.push(reads); this.asks.push(asks);
    }
    const flat = w => { const start = new Int32Array(n + 1); w.forEach((q, i) => { start[i + 1] = start[i] + q.length; }); return [start, Int32Array.from(w.flat())]; };
    this.causePart = Int32Array.from(of); this.causeSlot = Int32Array.from(slot);
    [this.moveAt, this.moves] = flat(moves); [this.wakeAt, this.wakes] = flat(wakes);
    this.now = new Int32Array(this.reads.length);
    this.links = new Int32Array(1 << 16); this.plans = new Int32Array(1 << 16); this.waits = new Float64Array(1 << 15);
    this.forgetAll();
  }

  // links holds for every state the states after a switch of each net it depends on, then the plans for each cause; 0: not known yet.
  // plans holds: number of nets that switch, number that stay, 2 * net + level of the first, the others. waits: their delays.
  forgetAll() {
    this.tables = this.reads.map(() => new Map());
    this.linked = this.planned = this.waited = 1;
    for (let c = 0; c < this.now.length; c++) this.now[c] = this.stateOf(c);
  }
  static room(a, need) { if (need <= a.length) return a; const b = new a.constructor(Math.max(2 * a.length, need)); b.set(a); return b; }

  // the state in which a part is, new or met before
  stateOf(c) {
    let key = "";
    for (const q of this.reads[c]) key += this.v[q];
    let s = this.tables[c].get(key);
    if (s === undefined) {
      const size = this.reads[c].length + this.asks[c].length;
      s = this.linked;
      this.links = SwitchSim.room(this.links, this.linked += size);
      this.links.fill(0, s, s + size);
      this.tables[c].set(key, s);
    }
    return s;
  }

  // what follows from a cause in the present state
  plan(cause) {
    const c = this.causePart[cause], k = this.causeSlot[cause], seen = new Set(), stay = [], go = [], wait = [];
    for (const n of this.asks[c][k - this.reads[c].length]) {
      if (seen.has(n)) continue;
      const grp = this.group(n).nets;
      for (const q of grp) seen.add(q);
      for (const [q, val, w] of this.targets(grp)) if (val === this.v[q]) stay.push(q); else { go.push(2 * q + val); wait.push(w); }
    }
    const p = this.planned, w = this.waited;
    this.plans = SwitchSim.room(this.plans, this.planned += 3 + go.length + stay.length);
    this.waits = SwitchSim.room(this.waits, this.waited += go.length);
    this.plans.set([go.length, stay.length, w, ...go, ...stay], p);
    this.waits.set(wait, w);
    return this.links[this.now[c] + k] = p;
  }

  change(q, val) {
    this.v[q] = val;
    this.changed[this.changes++] = q;
    const {moves, now, wake, wakes} = this;
    for (let i = this.moveAt[q], end = this.moveAt[q + 1]; i < end; i += 2) {
      const c = moves[i], a = now[c] + moves[i + 1], s = this.links[a];
      if (s) now[c] = s; else { now[c] = this.stateOf(c); this.links[a] = now[c]; }
    }
    for (let i = this.wakeAt[q], end = this.wakeAt[q + 1]; i < end; i++) wake[this.woken++] = wakes[i];
  }

  // nets joined to n by conducting channels, and the rails they reach
  group(n) {
    const seen = new Set([n]), todo = [n];
    let up = false, down = false;
    while (todo.length) {
      const q = todo.pop();
      for (const [m, g, on] of this.chan[q]) {
        if (this.v[g] !== on) continue;
        if (m === this.vdd) up = true;
        else if (m === this.gnd) down = true;
        else if (!seen.has(m)) { seen.add(m); todo.push(m); }
      }
    }
    return {nets: seen, up, down};
  }

  // resistance from every net of a group to the nearest source of that level;
  // with well only over channels that pass this level completely: 1 over PMOS, 0 over NMOS
  pull(grp, level, well = false) {
    const rail = level ? this.vdd : this.gnd, best = new Map(), heap = new Heap();
    for (const q of grp) {
      if (this.forced.get(q) === level) heap.push([0.01, q]);
      for (const [m, g, on, r] of this.chan[q]) if (m === rail && this.v[g] === on && !(well && on === level)) heap.push([r, q]);
    }
    while (heap.size) {
      const [w, q] = heap.pop();
      if (best.has(q)) continue;
      best.set(q, w);
      for (const [m, g, on, r] of this.chan[q])
        if (grp.has(m) && !best.has(m) && this.v[g] === on && !this.forced.has(m) && !(well && on === level)) heap.push([w + r, m]);
    }
    return best;
  }

  targets(grp) {
    const up = this.pull(grp, 1), down = this.pull(grp, 0), out = [];
    if (!up.size && !down.size) {              // nobody drives: the charges mix
      let c = 0, q1 = 0;
      for (const q of grp) { c += this.cap[q]; q1 += this.cap[q] * this.v[q]; }
      const val = 2 * q1 > c ? 1 : 0;
      for (const q of grp) out.push([q, val, 0.5 * this.cap[q]]);
      return out;
    }
    let good = [new Map(), new Map()];         // who passes its level well, asked only for a fight as small as a latch
    if (grp.size <= SwitchSim.LATCH) for (const q of up.keys()) if (down.has(q)) { good = [this.pull(grp, 0, true), this.pull(grp, 1, true)]; break; }
    for (const q of grp) {
      const a = up.get(q), b = down.get(q);
      if (this.forced.has(q)) out.push([q, this.forced.get(q), 0]);
      else if (a === undefined || b === undefined) out.push([q, b === undefined ? 1 : 0, (b === undefined ? a : b) * this.cap[q] * this.slow[q]]);
      else {                                   // power and ground fight: the one that passes well wins, or the clearly stronger
        const share = b / (a + b), up1 = good[1].has(q);
        let val = share >= SwitchSim.STRONG ? 1 : share <= 1 - SwitchSim.STRONG ? 0 : this.v[q];
        let delay = this.slow[q];
        if (up1 !== good[0].has(q) && val !== +up1) { val = +up1; delay = 1; }     // slowly: no fast clocks here
        out.push([q, val, a * b / (a + b) * this.cap[q] * delay]);
      }
    }
    return out;
  }

  settle(dirty, maxFlips = 24) {
    const {dueAt, dueTo, flips, wake, now, causePart, causeSlot} = this;
    let {at, what, links, plans, waits} = this, time = 0, n = 0, first = this.changes;
    for (const q of dirty) if (this.self[q] >= 0) wake[this.woken++] = this.self[q];
    if (this.undefined.size) { for (const q of this.undefined) wake[this.woken++] = this.self[q]; this.undefined = new Set(); }
    while (this.woken) {
      links = this.links;
      for (let i = 0; i < this.woken; i++) {
        const cause = wake[i];
        let p = links[now[causePart[cause]] + causeSlot[cause]];
        if (!p) { p = this.plan(cause); plans = this.plans; waits = this.waits; }
        const go = p + 3 + plans[p], w = plans[p + 2] - p - 3;
        if (n) for (let j = go, end = go + plans[p + 1]; j < end; j++) dueTo[plans[j]] = -1;     // the cause of a change on its way is gone
        for (let j = p + 3; j < go; j++) {
          const e = plans[j], q = e >> 1, val = e & 1, when = time + waits[w + j];
          if (dueTo[q] === val && dueAt[q] <= when) continue;
          dueTo[q] = val; dueAt[q] = when;
          if (n === at.length) { at = this.at = SwitchSim.room(at, n + 1); what = this.what = SwitchSim.room(what, n + 1); }
          let h = n++;
          for (; h > 0 && at[h - 1] < when; h--) { at[h] = at[h - 1]; what[h] = what[h - 1]; }
          at[h] = when; what[h] = e;
        }
      }
      this.woken = 0;
      while (n && !this.woken) {
        time = at[n - 1];
        while (n && at[n - 1] === time) {                                      // equal times change together
          const e = what[--n], q = e >> 1, val = e & 1;
          if (dueTo[q] !== val || dueAt[q] !== time) continue;
          dueTo[q] = -1;
          if (++flips[q] > maxFlips) this.undefined.add(q); else this.change(q, val);
        }
      }
    }
    for (; first < this.changes; first++) flips[this.changed[first]] = 0;
    if (this.linked + this.planned > SwitchSim.MEMORY) this.forgetAll();
    return !this.undefined.size;
  }

  // values: Map or iterable of [net, 0 or 1]; the nets stay forced until release()
  drive(values) {
    const dirty = [];
    this.changes = 0;
    for (const [n, w] of values) {
      if (!this.forced.has(n)) this.forget(n);
      this.forced.set(n, w);
      dirty.push(n);
      if (this.v[n] !== w) this.change(n, w);
    }
    return this.settle(dirty);
  }

  // the next edge of a clock: like drive() with the other level of a net that is forced already
  edge(n) {
    this.changes = 0;
    this.forced.set(n, 1 - this.v[n]);
    this.change(n, 1 - this.v[n]);
    this.wake[this.woken++] = this.self[n];
    return this.settle([]);
  }

  release(n) {
    this.changes = 0;
    if (this.forced.delete(n)) this.forget(n);
    return this.settle([n]);
  }

  // go on from the state of another simulator of the same circuit
  load(v, forced, undefined_) {
    this.v.set(v); this.forced = new Map(forced); this.undefined = new Set(undefined_);
    this.changes = 0;
    this.forgetAll();
    return this.settle([...this.forced.keys()]);
  }

  forget(n) {                                    // whether a net is forced is not part of a state
    const c = this.part[n];
    if (c >= 0) { this.tables[c].clear(); this.now[c] = this.stateOf(c); }
  }

  // what holds every net right now: 1 driven, 2 nothing (it keeps its charge), 3 power and ground at once, 4 never settled
  holds() {
    const out = new Uint8Array(this.n), seen = new Uint8Array(this.n);
    for (let n = 0; n < this.n; n++) {
      if (seen[n] || n === this.vdd || n === this.gnd) continue;
      const {nets, up, down} = this.group(n);
      let driven = up || down;
      for (const q of nets) driven = driven || this.forced.has(q);
      for (const q of nets) { seen[q] = 1; out[q] = this.undefined.has(q) ? 4 : up && down ? 3 : driven ? 1 : 2; }
    }
    out[this.vdd] = out[this.gnd] = 1;
    return out;
  }
}

// the files of the format plus chip.js -> devices of the simulator
function devicesOf(transdefs, chip) {
  return transdefs.map((t, i) => ({name: t[0], gate: t[1], a: t[2], b: t[3], nmos: !t[6], w: chip.devices[i][0], l: chip.devices[i][1]}));
}

if (typeof module !== "undefined") module.exports = {Heap, SwitchSim, devicesOf};
