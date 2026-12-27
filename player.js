// Sound: the chip runs at its own speed in a worker, and the voltage between its output pads goes to the loudspeaker as it comes.
// Nothing here knows a melody. The names of the notes come from the measured frequency.
"use strict";

// Runs a simulator and turns what the pads do into samples, 1/30 s at a time. The rules are those of verify/sound.py.
class Voice {
  static PULSE = 16;                             // clock edges that the power-on pulse lasts
  static PER_SECOND = 30;

  // sound: {clock, hz, pulse, outputs}; from: {ticks, flips} of a run that goes on
  constructor(sim, sound, rate, from = {}) {
    Object.assign(this, {sim, ...sound});
    this.step = 2 * sound.hz / rate;             // clock edges per sample
    this.size = Math.round(rate / Voice.PER_SECOND);
    this.slow = 2 * Math.PI * 20 / rate;         // a loudspeaker passes no direct current
    this.ticks = from.ticks || 0; this.flips = Uint32Array.from(from.flips || new Uint32Array(sim.n));
    this.odd = new Uint8Array(sim.n);
    this.at = 0; this.next = 1; this.mean = null; this.last = null; this.tone = null; this.heard = new Set();
  }

  powerOn() {
    const s = this.sim;
    if (this.pulse !== null) s.drive([[this.pulse, 1]]);
    s.drive([[this.clock, 0]]);
    if (this.pulse !== null) { for (let i = 0; i < Voice.PULSE; i++) s.edge(this.clock); s.drive([[this.pulse, 0]]); }
  }

  level() { const v = this.sim.v, o = this.outputs; return v[o[0]] - (o.length > 1 ? v[o[1]] : 0); }

  tick() {
    const s = this.sim, pad = this.outputs[0], before = s.v[pad], odd = this.odd;
    s.edge(this.clock);
    this.ticks++;
    for (let i = 0; i < s.changes; i++) odd[s.changed[i]] ^= 1;                // there and back again does not count
    for (let i = 0; i < s.changes; i++) { const q = s.changed[i]; this.flips[q] += odd[q]; odd[q] = 0; }
    if (s.v[pad] > before) this.period();
  }

  // a tone is a stretch of at least four periods of equal length
  period() {
    const e = this.ticks, gap = this.last === null ? 0 : e - this.last, t = this.tone;
    this.last = e;
    if (!gap) return;
    if (t && Math.abs(gap - t.gap) <= 0.02 * t.gap) { t.end = e; if (++t.count >= 4) this.heard.add(t); }
    else this.tone = {start: e - gap, end: e, gap, count: 1};
  }

  // the next samples, the state after them, and the levels of some nets after every edge
  chunk(nets = []) {
    const samples = new Float32Array(this.size), width = Math.ceil(this.size * this.step) + 2, levels = new Uint8Array(width * nets.length), v = this.sim.v;
    let edges = 0, now = this.level();
    for (let i = 0; i < samples.length; i++) {
      const end = this.at + this.step;
      let area = 0;
      for (; this.next <= end; this.next++) {
        area += now * (this.next - this.at); this.at = this.next;
        this.tick(); now = this.level();
        for (let k = 0; k < nets.length; k++) levels[k * width + edges] = v[nets[k]];
        edges++;
      }
      const x = (area + now * (end - this.at)) / this.step;
      this.at = end;
      if (this.mean === null) this.mean = x;
      this.mean += this.slow * (x - this.mean);
      samples[i] = x - this.mean;
    }
    const whole = this.next - 1; this.next -= whole; this.at -= whole;
    const notes = [...this.heard].map(t => ({start: t.start, end: t.end, hz: 2 * this.hz * t.count / (t.end - t.start)}));
    this.heard.clear();
    return {samples, notes, nets, levels, width, edges, ticks: this.ticks, v: Uint8Array.from(v), flips: Uint32Array.from(this.flips), undefined: [...this.sim.undefined]};
  }
}

// Runs in the worker. It makes chunks up to the number that it was allowed.
function soundWorker() {
  let sim = null, voice = null, job = null, nets = [], allowed = 0, made = 0, waiting = false, make = null;
  const again = new MessageChannel();
  // a whole stretch at once, for a file
  const render = m => {
    const v = new Voice(new SwitchSim(m.devices, m.vdd, m.gnd), m.render.sound, m.render.rate), n = Math.ceil(m.render.seconds * Voice.PER_SECOND), all = new Float32Array(n * v.size);
    v.powerOn();
    for (let i = 0; i < n; i++) { all.set(v.chunk().samples, i * v.size); if (i % 15 === 0) postMessage({part: i / n}); }
    postMessage({all}, [all.buffer]);
  };
  const work = () => {
    waiting = false;
    if (!voice || made >= allowed) return;
    const t = performance.now(), c = voice.chunk(nets);
    postMessage({...c, run: job.run, number: made++, busy: performance.now() - t}, [c.samples.buffer, c.levels.buffer, c.v.buffer, c.flips.buffer]);
    more();
  };
  const more = () => { if (!waiting && voice && made < allowed) { waiting = true; again.port2.postMessage(0); } };
  again.port1.onmessage = work;
  onmessage = e => {
    const m = e.data;
    if (m.render) return render(m);
    if (m.devices) { sim = null; make = () => new SwitchSim(m.devices, m.vdd, m.gnd); }
    if (m.start) {
      job = m.start; made = 0; allowed = job.allowed;
      if (job.fresh || !sim) sim = make();
      if (!job.fresh) sim.load(job.v, job.forced, job.undefined);
      voice = new Voice(sim, job.sound, job.rate, job);
      if (job.fresh) voice.powerOn();
    }
    if (m.stop) voice = null;
    if (m.nets) nets = m.nets;
    if (m.allowed && m.run === job.run) allowed = m.allowed;
    if (voice && m.force) sim.drive([m.force]);
    if (voice && m.free !== undefined) sim.release(m.free);
    more();
  };
}

class Player {
  static AHEAD = 15;                             // chunks made before they are heard
  static READY = 8;                              // chunks that must be there before the sound begins

  constructor(devices, chip, sound) {
    Object.assign(this, {devices, chip, sound});
    this.run = 0; this.on = false; this.notes = []; this.volume = 0.5; this.waiting = [];
  }

  // the program of the worker as text: a page opened as a file may not load a worker from another file
  static code(...parts) { return `"use strict";\n${[...parts, Voice].join("\n")}\n(${soundWorker})();`; }

  static work() { return new Worker(URL.createObjectURL(new Blob([Player.code(Heap, SwitchSim)], {type: "text/javascript"}))); }

  // the circuit was edited. Not while it plays
  change(devices, sound) {
    Object.assign(this, {devices, sound});
    if (this.worker) this.worker.postMessage({devices, vdd: this.chip.vdd, gnd: this.chip.gnd});
  }

  // the sound from power-on as a WAV file; tells how far it is, from 0 to 1
  render(seconds, progress, rate = 44100) {
    return new Promise((done, fail) => {
      const w = Player.work();
      w.onerror = e => { w.terminate(); fail(new Error(e.message)); };
      w.onmessage = e => { if (e.data.all) { w.terminate(); done(Player.wav(e.data.all, rate)); } else progress(e.data.part); };
      w.postMessage({devices: this.devices, vdd: this.chip.vdd, gnd: this.chip.gnd, render: {sound: this.sound, seconds, rate}});
    });
  }
  static wav(samples, rate) {
    const n = samples.length, d = new DataView(new ArrayBuffer(44 + 2 * n)), text = (at, s) => [...s].forEach((c, i) => d.setUint8(at + i, c.charCodeAt(0)));
    text(0, "RIFF"); d.setUint32(4, 36 + 2 * n, true); text(8, "WAVEfmt "); d.setUint32(16, 16, true); d.setUint16(20, 1, true); d.setUint16(22, 1, true);
    d.setUint32(24, rate, true); d.setUint32(28, 2 * rate, true); d.setUint16(32, 2, true); d.setUint16(34, 16, true); text(36, "data"); d.setUint32(40, 2 * n, true);
    for (let i = 0; i < n; i++) d.setInt16(44 + 2 * i, Math.max(-1, Math.min(1, 0.5 * samples[i])) * 32767, true);
    return new Blob([d], {type: "audio/wav"});
  }

  // from: null for power-on, or the state from which to go on
  start(from, nets) {
    if (!this.worker) {
      this.worker = Player.work();
      this.worker.onmessage = e => this.take(e.data);
      this.worker.postMessage({devices: this.devices, vdd: this.chip.vdd, gnd: this.chip.gnd});
      this.audio = new AudioContext();
    }
    this.audio.resume();
    this.out = this.audio.createGain(); this.out.gain.value = this.volume; this.out.connect(this.audio.destination);
    this.on = true; this.run++; this.ended = 0; this.late = 0; this.busy = 0; this.base = null; this.count = 0; this.waiting = []; this.ready = []; this.sources = new Set();
    if (!from) this.notes = [];
    this.worker.postMessage({nets, start: {...from, fresh: !from, run: this.run, sound: this.sound, rate: this.audio.sampleRate, allowed: Player.AHEAD}});
  }

  stop() {
    if (!this.on) return;
    this.on = false; this.waiting = [];
    this.worker.postMessage({stop: true});
    const t = this.audio.currentTime;
    this.out.gain.setTargetAtTime(0, t, 0.005);                                // no click
    for (const s of this.sources) { s.onended = null; s.stop(t + 0.04); }
  }

  take(c) {
    if (!this.on || c.run !== this.run) return;
    const {audio} = this, rate = audio.sampleRate, length = c.samples.length / rate;
    this.busy += 0.1 * (c.busy / 1000 / length - this.busy);                   // share of the time that the simulation needs
    if (this.base !== null && this.base + this.count * length < audio.currentTime) { this.base = null; this.late = audio.currentTime; }     // a gap: collect again
    this.ready.push(c);
    if (this.base === null) {
      if (this.ready.length < Player.READY) return;
      this.base = Math.ceil((audio.currentTime + 0.03) * rate) / rate; this.count = 0;
    }
    for (const q of this.ready) this.schedule(q, rate, length);
    this.ready = [];
  }

  schedule(c, rate, length) {
    const {audio} = this, b = audio.createBuffer(1, c.samples.length, rate), s = audio.createBufferSource();
    b.copyToChannel(c.samples, 0);
    s.buffer = b; s.connect(this.out); s.start(c.at = this.base + this.count++ * length);
    this.sources.add(s);
    s.onended = () => { this.sources.delete(s); this.worker.postMessage({run: this.run, allowed: ++this.ended + Player.AHEAD}); };
    this.waiting.push(c);
    while (this.waiting.length > 2 * Player.AHEAD) this.hear(this.waiting.shift());              // nobody is looking
  }

  hear(c) {
    for (const n of c.notes) {
      const old = this.notes.length && this.notes[this.notes.length - 1];
      if (old && old.start === n.start) Object.assign(old, n); else this.notes.push(n);
    }
    return c;
  }

  // the newest state whose sound is out by now, or null
  due() {
    let c = null;
    while (this.waiting.length && this.waiting[0].at <= this.audio.currentTime) c = this.hear(this.waiting.shift());
    return c;
  }

  // the sound had a gap within the last seconds
  get slow() { return this.late > 0 && this.audio.currentTime - this.late < 5; }

  setVolume(x) { this.volume = x; if (this.on) this.out.gain.value = x; }
  setNets(nets) { if (this.on) this.worker.postMessage({nets}); }
  force(n, level) { this.worker.postMessage({force: [n, level]}); }
  free(n) { this.worker.postMessage({free: n}); }

  static note(hz) {
    const k = Math.round(12 * Math.log2(hz / 440)) + 57;                       // half tones above C0
    return ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"][(k % 12 + 12) % 12] + Math.floor(k / 12);
  }
}

if (typeof module !== "undefined") module.exports = {Voice, Player};
