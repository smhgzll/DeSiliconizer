// The mask ROM of a melody chip as notes, and notes as bits of the ROM.
//
// program says which places make up a slot and a tone (see program.js); it was measured on the extracted transistors. A slot holds
// a tone and a length. A tone is a number in a second table, so the chip can be tuned to other notes as well.
"use strict";

const NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"];

class Melody {
  // on_die: the bits of all places as they were read from the photograph
  constructor(program, hz, on_die) {
    Object.assign(this, {program, hz, on_die, own_hz: hz});
    this.codes = Object.keys(program.tones);
    this.count = Object.fromEntries(Object.entries(program.lengths).map(([k, v]) => [v, k]));
    this.longest = Math.max(...Object.values(program.lengths));
    this.rest = program.silent[program.silent.length - 1];
    this.value = new Map(program.counts.map((c, v) => [c, v]));                  // what to write into the table for a period
  }

  static midi(hz) { return 69 + 12 * Math.log2(hz / 440); }
  static hz(midi) { return 440 * 2 ** ((midi - 69) / 12); }
  static name(midi) { const k = Math.round(midi); return NAMES[(k % 12 + 12) % 12] + (Math.floor(k / 12) - 1); }

  get seconds() { return this.program.unit / (2 * this.hz); }                      // of a note of length 1
  get size() { return this.program.slots.length; }
  // lowest and highest note that can be tuned to within a third of a half tone
  get range() {
    const c = this.program.counts, low = Math.ceil(Melody.midi(this.hz / 2 / Math.max(...c)) - 0.01);
    let high = low;
    while (Math.abs(this.tuning(high + 1).cents) <= 35) high++;
    return [low, high];
  }
  // the period that comes closest, of those that the table can hold
  tuning(midi) { const ideal = this.hz / 2 / Melody.hz(midi), count = this.program.counts.reduce((m, c) => Math.abs(c - ideal) < Math.abs(m - ideal) ? c : m); return {count, cents: 100 * (Melody.midi(this.hz / 2 / count) - midi)}; }

  // ---- what the bits say
  tones(bits) { return Object.fromEntries(Object.entries(this.program.tones).map(([k, p]) => [k, this.program.counts[p.reduce((s, q, i) => s + (bits[q] << i), 0)]])); }
  decode(bits) {
    const tones = this.tones(bits), {tone_bits: n, lengths} = this.program;
    return this.program.slots.map(s => {
      const code = s.map(q => bits[q]).join(""), t = code.slice(0, n), hz = tones[t] ? this.hz / 2 / tones[t] : null;
      return {midi: hz === null ? null : Math.round(Melody.midi(hz)), hz, length: lengths[code.slice(n)]};
    });
  }

  // ---- text: notes such as E5, D#5 or Eb5, R for a rest, ":2" for the length. Commas, bars and line ends only separate
  static parse(text, longest = 4) {
    const out = [];
    for (const w of text.split(/[\s,;|]+/)) {
      if (!w) continue;
      const m = /^(?:([A-Ga-g])([#b]*)(-?\d)|([RrPp]))(?::(\d+))?$/.exec(w.replace("♯", "#").replace("♭", "b"));
      if (!m) throw new Error(`"${w}" is not a note. Write E5, D#5 or R for a rest, and :2 after it for the length.`);
      let length = m[5] === undefined ? 1 : +m[5];
      const midi = m[4] ? null : 12 * (+m[3] + 1) + {c: 0, d: 2, e: 4, f: 5, g: 7, a: 9, b: 11}[m[1].toLowerCase()] + [...m[2]].reduce((s, q) => s + (q === "#" ? 1 : -1), 0);
      if (length < 1 || (midi !== null && length > longest)) throw new Error(`"${w}": a note lasts 1 to ${longest}.`);
      for (; length > longest; length -= longest) out.push({midi, length: longest});
      out.push({midi, length});
    }
    return out;
  }
  static text(notes) { return notes.map(q => (q.midi === null ? "R" : Melody.name(q.midi)) + (q.length > 1 ? ":" + q.length : "")).join(" "); }

  // The chip does not stop the sound between two slots, so the same note twice is one long note. The first gives its last unit to a rest
  static separate(notes) {
    const out = [];
    notes.forEach((q, i) => {
      const next = notes[i + 1];
      if (q.midi !== null && next && next.midi === q.midi && q.length > 1) out.push({...q, length: q.length - 1}, {midi: null, length: 1, word: q.word}); else out.push(q);
    });
    return out;
  }

  // ---- notes as bits. Returns {set: {place: bit}, used: slots, tuned: tones, rounds, word: of every slot}; throws if the chip cannot play it
  encode(text, {repeat = false, apart = true} = {}) {
    const p = this.program, words = Melody.parse(text, this.longest).map((q, i) => ({...q, word: i})), notes = apart ? Melody.separate(words) : words, size = this.size;
    if (!notes.length) throw new Error("The melody is empty.");
    if (notes.length > size) throw new Error(`The ROM has room for ${size} notes and rests; this melody needs ${notes.length}${notes.length > words.length ? `, ${notes.length - words.length} of them to separate repeated notes` : ""}.`);
    const wanted = [...new Set(notes.map(q => q.midi).filter(q => q !== null))].sort((a, b) => a - b), [low, high] = this.range;
    for (const q of wanted) if (q < low || q > high) throw new Error(`${Melody.name(q)} is out of reach: with this clock the chip plays ${Melody.name(low)} to ${Melody.name(high)}.`);
    if (wanted.length > this.codes.length) throw new Error(`The chip can hold ${this.codes.length} different notes; this melody has ${wanted.length}.`);
    const old = this.tones(this.on_die), named = new Map(this.codes.map(c => [Math.round(Melody.midi(this.hz / 2 / old[c])), c])), code = new Map(), tones = {};
    if (wanted.every(q => named.has(q))) for (const q of wanted) code.set(q, named.get(q));              // the tuning on the die will do
    else {
      const free = new Set(this.codes), count = new Map(wanted.map(q => [q, this.tuning(q).count]));
      const give = (q, c) => { if (c === undefined || !free.has(c)) return; code.set(q, c); free.delete(c); };
      for (const q of wanted) give(q, this.codes.find(c => free.has(c) && old[c] === count.get(q)));
      for (const q of wanted) if (!code.has(q)) give(q, named.get(q));
      for (const q of wanted) if (!code.has(q)) give(q, [...free].reduce((m, c) => old[c] < old[m] ? c : m));          // the shortest periods are not in use on the die
      for (const [q, c] of code) if (old[c] !== count.get(q)) tones[c] = count.get(q);
    }
    const rounds = repeat ? Math.floor(size / notes.length) : 1, all = Array.from({length: rounds}, () => notes).flat();
    const used = all.length;
    while (all.length < size) all.push({midi: null, length: 1, word: -1});
    const set = {};
    all.forEach((q, i) => [...(q.midi === null ? this.rest : code.get(q.midi)) + this.count[q.length]].forEach((b, k) => { set[p.slots[i][k]] = +b; }));
    for (const c of Object.keys(p.tones)) p.tones[c].forEach((q, i) => { set[q] = tones[c] === undefined ? this.on_die[q] : this.value.get(tones[c]) >> i & 1; });
    return {set, used, rounds, tuned: Object.keys(tones).length, word: all.map(q => q.word), units: all.slice(0, used).reduce((n, q) => n + q.length, 0)};
  }

  // Only tunes that are free of rights: Beethoven, a French folk tune, an English one, Schubert. hz: the clock that suits the tune, if it
  // is not the one of the chip. The Trout is the tune at the end of a Samsung wash: the voice of Schubert's song (1817) after the CC0 score
  // of OpenScore, bars 1 to 9 and 13 to 17. The whole verse needs 78 places. In bar 3 the last two notes are a little shorter than in the score.
  static EXAMPLES = {
    "Ode to Joy": {text: "E4:2 E4:2 F4:2 G4:2 | G4:2 F4:2 E4:2 D4:2 | C4:2 C4:2 D4:2 E4:2 | E4:2 D4:2 D4:4 |\nE4:2 E4:2 F4:2 G4:2 | G4:2 F4:2 E4:2 D4:2 | C4:2 C4:2 D4:2 E4:2 | D4:2 C4:2 C4:4 | R:4"},
    "Twinkle, twinkle": {text: "C4:2 C4:2 G4:2 G4:2 | A4:2 A4:2 G4:4 | F4:2 F4:2 E4:2 E4:2 | D4:2 D4:2 C4:4 |\nG4:2 G4:2 F4:2 F4:2 | E4:2 E4:2 D4:4 | G4:2 G4:2 F4:2 F4:2 | E4:2 E4:2 D4:3 R |\nC4:2 C4:2 G4:2 G4:2"},
    "Greensleeves": {text: "A4 | C5:2 D5 E5 F#5 E5 | D5:2 B4 G4 A4 B4 | C5:2 A4:2 G#4 A4 | B4:2 G#4 E4:2 A4 |\nC5:2 D5 E5 F#5 E5 | D5:2 B4 G4 A4 B4 | C5 B4 A4 G#4 F#4 G#4 | A4:3 R:3"},
    "The Trout (washing machine)": {hz: 64000, text: "G#4:2 | C#5:2 C#5:2 F5:2 F5:2 | C#5:4 G#4 R G#4 R | G#4:3 G#4 D#5 C#5 C5 A#4 | G#4:4 R:2 G#4:2 |\nC#5:3 C#5 F5:2 F5:2 | C#5:4 G#4:2 C#5:2 | C5:2 A#4 C5 C#5:2 G4:2 | G#4:4 R:2 C#5:2 |\nA#4:2 A#4:2 A#4:2 C#5:2 | C#5:4 G#4:2 G#4:2 | G#4:3 G#4 D#5:2 C5:2 | C#5:4 R:2"},
  };
}

if (typeof module !== "undefined") module.exports = {Melody};
