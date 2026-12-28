// The chip as a circuit board of single parts, in three dimensions. `board` (board.js) says what lies where, this file draws it with WebGL
// and colours the copper with the levels of the running chip. World: millimetres, x to the right, y to the back, z up, the parts stand on z = 0.
"use strict";
// Levels of the copper from the levels of the chip. Wires that only the board has get theirs through the parts that join them to wires of the chip.
function boardLevels(B) {
  const N = B.nets.length, own = B.nets.map(q => !q[0]), first = new Map(), links = [], atNet = B.nets.map(() => []), byDevice = new Map(), pin = (p, name) => p[7][B.feet[p[3]][6].indexOf(name)];
  B.nets.forEach((q, i) => { if (q[0]) first.set(q[0], i); });
  B.parts.forEach((p, i) => {
    for (const d of p[8]) { if (!byDevice.has(d)) byDevice.set(d, []); byDevice.get(d).push(i); }
    for (const n of new Set(p[7])) if (n >= 0) atNet[n].push(i);
    const mos = p[1] === "nmos" || p[1] === "pmos", ends = mos ? [pin(p, "S"), pin(p, "D")] : p[1] === "R" ? p[7] : p[1] === "D" ? [pin(p, "K"), pin(p, "A")] : null;
    if (ends && ends.some(n => own[n])) links.push({a: ends[0], b: ends[1], gate: mos ? pin(p, "G") : -1, on: p[1] === "nmos" ? 1 : 0, last: mos ? 0 : 1});
  });
  links.sort((a, b) => a.last - b.last);                                         // a conducting transistor wins against a resistor
  const state = new Array(N).fill("none"), val = new Int8Array(N).fill(-1), on = new Uint8Array(B.parts.length);
  function read(level) {                                                          // level(net of the chip) -> {v, state}
    for (let i = 0; i < N; i++) {
      const n = B.nets[i][0];
      if (i === B.vdd || i === B.gnd) { state[i] = "rail"; val[i] = +(i === B.vdd); } else if (n) { const q = level(n); state[i] = q.state; val[i] = q.v; } else { state[i] = "none"; val[i] = -1; }
    }
    for (let round = 0, more = true; more && round < 6; round++) {
      more = false;
      for (const q of links) {
        if (q.gate >= 0 && val[q.gate] !== q.on) continue;
        for (const [to, from] of [[q.a, q.b], [q.b, q.a]]) if (val[to] < 0 && val[from] >= 0) { val[to] = val[from]; state[to] = state[from] === "rail" ? val[from] ? "h" : "" : state[from]; more = true; }
      }
    }
    B.parts.forEach((p, i) => { on[i] = p[1] === "nmos" ? +(val[pin(p, "G")] === 1) : p[1] === "pmos" ? +(val[pin(p, "G")] === 0) : 0; });
  }
  return {state, val, on, links, atNet, first, byDevice, pin, read};
}
if (typeof module !== "undefined") module.exports = {boardLevels};
const board3d = typeof views !== "undefined" && views && typeof board !== "undefined" && board ? (() => {
  const {$, esc} = page, B = board, S = sheets, box = $("#board");
  const COPPER = [176, 122, 72], TIN = [205, 209, 214], SILK = [236, 239, 243], PAPER = [20, 22, 26];
  const LEVEL = {h: [255, 181, 46], "": [63, 127, 208], busy: [243, 227, 179], loose: [123, 127, 138], fight: [255, 79, 154], rail: [118, 104, 84], none: [104, 110, 116]};
  const X = x => (x - B.w / 2) / 100, Y = y => (B.h / 2 - y) / 100, THICK = B.thick / 100;
  const turned = (p, x, y) => { for (let i = 0; i < p[6]; i++) [x, y] = [-y, x]; return [p[4] + x, p[5] + y]; };       // of a part to the board
  const area = (p, x0, y0, x1, y1) => { const [a, b] = turned(p, x0, y0), [c, d] = turned(p, x1, y1); return [Math.min(a, c), Math.min(b, d), Math.max(a, c), Math.max(b, d)]; };
  const footOf = p => B.feet[p[3]], KIND = {nmos: "NMOS transistor", pmos: "PMOS transistor", R: "Resistor", C: "Capacitor", D: "Diode", RV: "Trimmer", J: "Connector"};
  const title = `${B.name.toUpperCase().replace(/_/g, " ")} built from ${B.parts.length} single parts`;

  box.innerHTML = `<div class="head"><button class="listenbig" id="listen3" ${page.player ? "" : "hidden"}>Listen to the chip</button>`
    + `<label><span>Go to</span><select id="goto"><option value="">Whole board</option>${B.signs.map((s, i) => `<option value="${i}">${esc(s[0])}</option>`).join("")}</select></label>`
    + '<label><span>Colours</span><select id="finish"><option value="live">Signal levels</option><option value="built">As it would look</option></select></label>'
    + '<label><input type="checkbox" id="showparts" checked> Parts</label><label title="Look through the board at the tracks on its other side"><input type="checkbox" id="glass"> See through</label>'
    + '<button data-cam="above">From above</button><button data-cam="over" title="Look at the other side">Turn over</button></div>'
    + '<div class="stage"><canvas tabindex="0" aria-label="The circuit board in three dimensions. Arrow keys turn it, plus and minus zoom, F shows all."></canvas></div>'
    + '<div class="hint"><p>Drag to turn, right-drag or two fingers to move, wheel to zoom. Click a part or a track.</p><p class="key" id="boardkey"><span><i class="lamp h"></i> high</span> <span><i class="lamp"></i> low</span> <span><i class="lamp loose"></i> driven by nothing</span> '
    + '<span><i class="lamp busy"></i> switching fast</span> <span><i class="lamp fight"></i> power and ground at once</span> <span><i class="lamp rail"></i> supply</span> <span><i class="lamp body"></i> transistor that conducts</span></p><p id="boardnote"></p></div>';
  const cv = box.querySelector("canvas"), opt = {live: true, parts: true, glass: false};

  // ---- which level a piece of copper has, and which transistors conduct
  const N = B.nets.length, copper = boardLevels(B), {state, val, on, atNet, first, byDevice, pin} = copper;
  const levels = () => copper.read(n => page.level(views.cur(n)));

  // ---- shapes. flat: what lies on the board, as rounded bars [x, y, direction, half length, half width, corner, blur, net, least pixels, colour]
  const flats = {top: [], bottom: []}, solids = [], glyphs = [], hits = {top: [], bottom: []}, bodies = [];
  const flat = (side, x, y, ux, uy, hl, hw, r, net, c, soft = 0, least = 0, a = 255) => flats[side].push([x, y, ux, uy, hl, hw, r, soft, net, least, c, a]);
  const bar = (side, x0, y0, x1, y1, w, net, c, least) => {
    const ax = X(x0), ay = Y(y0), dx = X(x1) - ax, dy = Y(y1) - ay, l = Math.hypot(dx, dy), h = w / 200;
    flat(side, ax + dx / 2, ay + dy / 2, l ? dx / l : 1, l ? dy / l : 0, l / 2 + h, h, h, net, c, 0, least);
  };
  const plate = (side, b, r, net, c, soft, a) => flat(side, X((b[0] + b[2]) / 2), Y((b[1] + b[3]) / 2), 1, 0, (b[2] - b[0]) / 200, (b[3] - b[1]) / 200, r, net, c, soft, 0, a);
  const disc = (side, x, y, d, net, c) => flat(side, X(x), Y(y), 1, 0, d / 200, d / 200, d / 200, net, c);
  const frame = (side, b, w, net, c, least) => { for (const [x0, y0, x1, y1] of [[b[0], b[1], b[2], b[1]], [b[2], b[1], b[2], b[3]], [b[2], b[3], b[0], b[3]], [b[0], b[3], b[0], b[1]]]) bar(side, x0, y0, x1, y1, w, net, c, least); };
  // solid: [middle, half sizes, how much narrower the top is, part, shine, colour, does it light up]
  function solid(i, b, z0, z1, taper, c, shine = 0.25, lamp = 0) {
    solids.push([X((b[0] + b[2]) / 2), Y((b[1] + b[3]) / 2), (z0 + z1) / 2, (b[2] - b[0]) / 200, (b[3] - b[1]) / 200, (z1 - z0) / 2, taper, i, c, shine, lamp]);
    if (i >= 0) { const q = bodies[i] || (bodies[i] = [1e9, 1e9, 1e9, -1e9, -1e9, -1e9]), v = [X(b[0]), Y(b[3]), z0, X(b[2]), Y(b[1]), z1]; for (let k = 0; k < 3; k++) { q[k] = Math.min(q[k], v[k]); q[k + 3] = Math.max(q[k + 3], v[k + 3]); } }
  }
  const CELL = {w: 36, h: 72, cap: 41, columns: 16};
  function text(s, x, y, size, net, c, {up = false, left = false} = {}) {                 // size: height of a capital in 1/100 mm
    const step = size * CELL.w / CELL.cap, start = left ? step / 2 : -step * (s.length - 1) / 2;
    [...s].forEach((ch, i) => { const k = ch.charCodeAt(0) - 32, at = start + i * step; if (k > 0 && k < 96) glyphs.push([X(up ? x : x + at), Y(up ? y - at : y), up ? 0 : 1, up ? 1 : 0, step / 200, size * CELL.h / CELL.cap / 200, k, net, c]); });
  }
  const DARK = [38, 40, 45], SILVER = [196, 200, 206], GOLD = [214, 176, 84];
  function build() {
    for (const q of B.tracks) for (let i = 2; i + 3 < q.length; i += 2) { const side = q[1] ? "bottom" : "top"; bar(side, q[i], q[i + 1], q[i + 2], q[i + 3], B.track, q[0], COPPER, 1.1); hits[side].push([q[0], X(q[i]), Y(q[i + 1]), X(q[i + 2]), Y(q[i + 3])]); }
    for (const [n, x, y] of B.vias) for (const side of ["top", "bottom"]) { disc(side, x, y, B.via[0], n, COPPER); disc(side, x, y, B.via[1], -1, PAPER); hits[side].push([n, X(x), Y(y), X(x), Y(y)]); }
    B.parts.forEach((p, i) => {
      const f = footOf(p), [, x0, y0, x1, y1, pads] = f, at = (...b) => area(p, ...b), hole = pads.some(q => q[4]);
      plate("top", at(x0 - 25, y0 - 25, x1 + 25, y1 + 25), 0.3, -1, [0, 0, 0], 0.35, 120);                          // its shadow
      pads.forEach((q, k) => {
        const b = at(q[0] - q[2] / 2, q[1] - q[3] / 2, q[0] + q[2] / 2, q[1] + q[3] / 2);
        for (const side of q[4] ? ["top", "bottom"] : ["top"]) { plate(side, b, q[4] && k ? q[2] / 200 : 0.12, p[7][k], TIN); hits[side].push([p[7][k], X((b[0] + b[2]) / 2), Y((b[1] + b[3]) / 2), X((b[0] + b[2]) / 2), Y((b[1] + b[3]) / 2), Math.min(q[2], q[3]) / 200]); }
      });
      if (p[1] === "nmos" || p[1] === "pmos") {
        solid(i, at(x0, y0, x1, y1), 0.1, 1.05, 0.1, DARK, 0.3, 1);
        for (const q of pads) { const s = Math.sign(q[0]); solid(i, at(...(s < 0 ? [-125, q[1] - 21, -84, q[1] + 21] : [84, q[1] - 21, 125, q[1] + 21])), 0, 0.14, 0, SILVER, 0.9); solid(i, at(...(s < 0 ? [-90, q[1] - 21, -62, q[1] + 21] : [62, q[1] - 21, 90, q[1] + 21])), 0, 0.6, 0, SILVER, 0.9); }
      } else if (p[1] === "R" || p[1] === "C") {
        const cap = p[1] === "C", h = cap ? Math.min((y1 - y0) / 100, 1.6) * 0.95 : 0.45, e = x1 - (x1 - x0) * 0.2;
        solid(i, at(-e, y0 + 2, e, y1 - 2), 0.02, h, 0, cap ? [150, 108, 78] : DARK, 0.2);
        for (const s of [-1, 1]) solid(i, at(...(s < 0 ? [x0, y0, -e, y1] : [e, y0, x1, y1])), 0, h + 0.02, 0, SILVER, 0.9);
      } else if (p[1] === "D") {
        solid(i, at(x0 + 5, y0, x1 - 5, y1), 0.1, 1.1, 0.07, DARK, 0.3); solid(i, at(x0 + 30, y0 + 8, x0 + 62, y1 - 8), 1.08, 1.115, 0, [190, 194, 200], 0.2);
        for (const q of pads) solid(i, at(q[0] - 30, -27, q[0] + 30, 27), 0, 0.16, 0, SILVER, 0.9);
      } else if (p[1] === "RV") {
        solid(i, at(x0, y0, x1, y1), 0.3, 10, 0, [44, 92, 168], 0.35); solid(i, at(x0 + 60, -120, x0 + 300, 120), 10, 11.4, 0, GOLD, 1);
        for (const q of pads) solid(i, at(q[0] - 25, q[1] - 25, q[0] + 25, q[1] + 25), -THICK - 1.4, 0.4, 0, SILVER, 0.9);
      } else {
        solid(i, at(x0, y0, x1, y1), 0, 2.5, 0.06, DARK, 0.3);
        for (const q of pads) solid(i, at(q[0] - 32, q[1] - 32, q[0] + 32, q[1] + 32), -THICK - 1.6, 8.5, 0.2, GOLD, 1);
      }
      const low = hole ? y1 + 75 : pads.length === 3 ? 183 : Math.max(y1, ...pads.map(q => q[1] + q[3] / 2)) + 60, [tx, ty] = turned(p, 0, low);
      text(p[0], tx, ty, hole ? 120 : 60, -1, SILK, {up: p[6] % 2 === 1});
      if (p[10]) { const [lx, ly] = turned(p, 0, y0 - 105); text(p[10], lx, ly, 120, -1, SILK); }
      if (p[2] === "supply") for (const [k, s] of [[0, "+"], [1, "-"]]) { const [lx, ly] = turned(p, pads[k][0] * 2.9, 0); text(s, lx, ly, 160, -1, SILK); }
    });
    B.signs.forEach(([name, size, ...b], i) => { frame("top", b, 20, N + i, SILK, 1.2); text(name.toUpperCase(), b[0] + 90, b[1] + B.slot[1] / 2, size, N + i, SILK, {left: true}); });
    text(title, B.w / 2, B.h - 400, 300, -1, SILK);
    for (const [x, y] of B.screws) for (const side of ["top", "bottom"]) disc(side, x, y, B.screw, -1, PAPER);
  }

  // ---- WebGL
  const HEADER = "#version 300 es\nprecision highp float; precision highp int;\n";
  const COMMON = `uniform mat4 vp; uniform vec3 eye; uniform float px, live; uniform sampler2D tint;
    vec4 tinted(float n) { int i = int(n + 0.5); return texelFetch(tint, ivec2(i & 255, i >> 8), 0); }\n`;
  const SHADERS = {
    flat: [`layout(location=0) in vec2 corner; layout(location=1) in vec4 at; layout(location=2) in vec4 form; layout(location=3) in vec2 more; layout(location=4) in vec4 colour;
      uniform float z; out vec2 q; out vec3 g; flat out float soft; out vec4 c;
      void main() {
        vec2 u = at.zw, v = vec2(-u.y, u.x), end = at.xy + u * form.x * corner.x;
        float e = px * distance(eye, vec3(end, z)), least = more.y; c = colour;
        if (more.x >= 0.0 && live > 0.5) { vec4 t = tinted(more.x); c.rgb = t.rgb; if (t.a > 0.9) least = max(least, 3.0); else c.a *= t.a / 0.8; }
        float w = max(form.y, 0.5 * least * e), grow = w - form.y; c.a *= mix(1.0, form.y / w, 0.75);
        soft = form.w; g = vec3(form.x + grow, w, form.z + grow);
        q = corner * (g.xy + form.w + 1.5 * e); gl_Position = vp * vec4(at.xy + u * q.x + v * q.y, z, 1.0);
      }`, `in vec2 q; in vec3 g; flat in float soft; in vec4 c; out vec4 o;
      void main() {
        vec2 d = abs(q) - g.xy + g.z; float s = length(max(d, 0.0)) + min(max(d.x, d.y), 0.0) - g.z;
        float a = soft > 0.0 ? 1.0 - smoothstep(-soft, soft, s) : clamp(0.5 - s / max(fwidth(s), 1e-5), 0.0, 1.0);
        o = vec4(c.rgb, 1.0) * c.a * a;
      }`],
    solid: [`layout(location=0) in vec3 corner; layout(location=1) in vec3 normal; layout(location=2) in vec4 mid; layout(location=3) in vec4 half_; layout(location=4) in vec4 colour; layout(location=5) in vec2 more;
      out vec3 n, p; out vec4 c; out float glow; flat out float picked;
      void main() {
        vec3 s = corner; s.xy *= 1.0 - mid.w * step(0.0, corner.z); p = mid.xyz + s * half_.xyz; n = normal; c = colour; glow = 0.0; picked = 0.0;
        if (half_.w >= 0.0) { vec4 t = tinted(half_.w); picked = t.g; glow = t.r * more.y * live; }
        gl_Position = vp * vec4(p, 1.0);
      }`, `uniform vec3 eye; uniform vec4 face; in vec3 n, p; in vec4 c; in float glow; flat in float picked; out vec4 o;
      void main() {
        vec3 v = normalize(eye - p), l = normalize(vec3(-0.35, 0.5, 0.8)), h = normalize(l + v), m = normalize(n); float a = 1.0; vec3 k = c.rgb; float shine = c.a;
        if (face.a > 0.0) { k = abs(m.z) > 0.5 ? face.rgb : vec3(0.62, 0.56, 0.36); a = face.a; shine = 0.1; }
        float d = 0.62 + 0.18 * m.z + 0.34 * max(dot(m, l), 0.0);
        k = k * d + shine * 0.55 * pow(max(dot(m, h), 0.0), 40.0);
        k = mix(k, vec3(1.0, 0.95, 0.82) * (0.62 + 0.38 * max(m.z, 0.0)), glow * 0.9);
        k = mix(k, vec3(1.0), picked * 0.45);
        o = vec4(k, 1.0) * a;
      }`],
    text: [`layout(location=0) in vec2 corner; layout(location=1) in vec4 at; layout(location=2) in vec4 form; layout(location=4) in vec4 colour; uniform float z; uniform vec2 cells; out vec2 uv; out vec4 c;
      void main() {
        vec2 u = at.zw, v = vec2(-u.y, u.x); float k = form.z, e = px * distance(eye, vec3(at.xy, z)), tall = form.y * 1.14 / e; c = colour;
        if (form.w >= 0.0 && live > 0.5) c.rgb = tinted(form.w).rgb;
        c.a *= smoothstep(3.0, 6.0, tall);
        uv = (vec2(mod(k, 16.0), floor(k / 16.0)) + 0.5 + vec2(0.5, -0.5) * corner) / cells;
        gl_Position = c.a > 0.0 ? vp * vec4(at.xy + u * form.x * corner.x + v * form.y * corner.y, z, 1.0) : vec4(2.0, 2.0, 2.0, 1.0);
      }`, "uniform sampler2D letters; in vec2 uv; in vec4 c; out vec4 o; void main() { o = vec4(c.rgb, 1.0) * c.a * texture(letters, uv, -0.6).r; }"]};
  let gl = null, prog = {}, mesh = {}, tint = null, letters = null, tints = null, outline = null, lost = false;
  const rows = Math.ceil(Math.max(N + B.signs.length, B.parts.length) / 256);
  function shader(name) {
    const [vs, fs] = SHADERS[name], p = gl.createProgram();
    for (const [kind, src] of [[gl.VERTEX_SHADER, HEADER + COMMON + vs], [gl.FRAGMENT_SHADER, HEADER + fs]]) {
      const s = gl.createShader(kind); gl.shaderSource(s, src); gl.compileShader(s);
      if (!gl.getShaderParameter(s, gl.COMPILE_STATUS) && !gl.isContextLost()) throw new Error(`${name}: ${gl.getShaderInfoLog(s)}`);
      gl.attachShader(p, s);
    }
    gl.linkProgram(p);
    const at = {}, use = {p, at};
    for (let i = 0, k = gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS); i < k; i++) { const u = gl.getActiveUniform(p, i).name; at[u] = gl.getUniformLocation(p, u); }
    return use;
  }
  // instances: numbers, then a colour in four bytes. fields: [place in the shader, how many numbers]
  function instances(corners, cornerFields, list, pack, floats, fields, colourAt) {
    const vao = gl.createVertexArray(), stride = 4 * (floats + 1), data = new ArrayBuffer(stride * list.length), f = new Float32Array(data), b = new Uint8Array(data), buf = gl.createBuffer(), cb = gl.createBuffer();
    list.forEach((q, i) => { const [nums, c] = pack(q); f.set(nums, i * (floats + 1)); b.set(c, i * stride + 4 * floats); });
    gl.bindVertexArray(vao); gl.bindBuffer(gl.ARRAY_BUFFER, cb); gl.bufferData(gl.ARRAY_BUFFER, corners, gl.STATIC_DRAW);
    const total = cornerFields.reduce((a, q) => a + q[1], 0); let o = 0;
    for (const [loc, size] of cornerFields) { gl.enableVertexAttribArray(loc); gl.vertexAttribPointer(loc, size, gl.FLOAT, false, 4 * total, 4 * o); o += size; }
    gl.bindBuffer(gl.ARRAY_BUFFER, buf); gl.bufferData(gl.ARRAY_BUFFER, data, gl.STATIC_DRAW); o = 0;
    for (const [loc, size] of fields) { gl.enableVertexAttribArray(loc); gl.vertexAttribPointer(loc, size, gl.FLOAT, false, stride, 4 * o); gl.vertexAttribDivisor(loc, 1); o += size; }
    gl.enableVertexAttribArray(colourAt); gl.vertexAttribPointer(colourAt, 4, gl.UNSIGNED_BYTE, true, stride, 4 * floats); gl.vertexAttribDivisor(colourAt, 1);
    gl.bindVertexArray(null);
    return {vao, buf, n: list.length, corners: corners.length / total};
  }
  const QUAD = new Float32Array([-1, -1, 1, -1, 1, 1, -1, -1, 1, 1, -1, 1]);
  const CUBE = (() => {
    const out = [];
    for (let a = 0; a < 3; a++) for (const s of [-1, 1]) for (const [u, v] of [[-1, -1], [1, -1], [1, 1], [-1, -1], [1, 1], [-1, 1]]) { const p = [0, 0, 0], n = [0, 0, 0]; p[a] = s; p[(a + 1) % 3] = u; p[(a + 2) % 3] = v; n[a] = s; out.push(...p, ...n); }
    return new Float32Array(out);
  })();
  const flatMesh = list => instances(QUAD, [[0, 2]], list, q => [[q[0], q[1], q[2], q[3], q[4], q[5], q[6], q[7], q[8], q[9]], [...q[10], q[11]]], 10, [[1, 4], [2, 4], [3, 2]], 4);
  function texture(unit, filter) { const t = gl.createTexture(); gl.activeTexture(gl.TEXTURE0 + unit); gl.bindTexture(gl.TEXTURE_2D, t); for (const [k, v] of [[gl.TEXTURE_MIN_FILTER, filter], [gl.TEXTURE_MAG_FILTER, filter === gl.NEAREST ? filter : gl.LINEAR], [gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE]]) gl.texParameteri(gl.TEXTURE_2D, k, v); return t; }
  function start() {
    gl = cv.getContext("webgl2", {antialias: true, alpha: false, powerPreference: "high-performance"});
    if (!gl) return false;
    if (!flats.top.length) build();
    prog = {flat: shader("flat"), solid: shader("solid"), text: shader("text")};
    mesh = {top: flatMesh(flats.top), bottom: flatMesh(flats.bottom), outline: flatMesh([]),
      solids: instances(CUBE, [[0, 3], [1, 3]], solids, q => [[q[0], q[1], q[2], q[6], q[3], q[4], q[5], q[7], 0, q[10]], [...q[8], 255 * q[9]]], 10, [[2, 4], [3, 4], [5, 2]], 4),
      slab: instances(CUBE, [[0, 3], [1, 3]], [0], () => [[0, 0, -THICK / 2, 0, B.w / 200, B.h / 200, THICK / 2 - 0.004, -1, 0, 0], [0, 0, 0, 0]], 10, [[2, 4], [3, 4], [5, 2]], 4),
      text: instances(QUAD, [[0, 2]], glyphs, q => [[q[0], q[1], q[2], q[3], q[4], q[5], q[6], q[7]], [...q[8], 255]], 8, [[1, 4], [2, 4]], 4)};
    const a = document.createElement("canvas"), x = a.getContext("2d"); a.width = CELL.w * 16; a.height = CELL.h * 6;
    x.fillStyle = "#000"; x.fillRect(0, 0, a.width, a.height); x.fillStyle = "#fff"; x.font = '600 56px "DejaVu Sans Mono", ui-monospace, Menlo, Consolas, monospace'; x.textAlign = "center"; x.textBaseline = "alphabetic";
    for (let k = 1; k < 95; k++) x.fillText(String.fromCharCode(32 + k), (k % 16 + 0.5) * CELL.w, (Math.floor(k / 16) + 0.5) * CELL.h + CELL.cap / 2, CELL.w - 2);
    letters = texture(1, gl.LINEAR_MIPMAP_LINEAR); gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, a); gl.generateMipmap(gl.TEXTURE_2D);
    tints = {net: new Uint8Array(rows * 1024), part: new Uint8Array(rows * 1024)};
    tint = {net: texture(0, gl.NEAREST), part: texture(0, gl.NEAREST)};
    for (const k of ["net", "part"]) { gl.bindTexture(gl.TEXTURE_2D, tint[k]); gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, 256, rows, 0, gl.RGBA, gl.UNSIGNED_BYTE, tints[k]); }
    return true;
  }

  // ---- the camera: a point on the board, two angles, a distance. `goal` is where it should be, `cam` follows
  const FOV = Math.tan(16 * Math.PI / 180), RIGHT = Math.PI / 2, HOME = {x: 0, y: 0, yaw: 0, pitch: 0.95, dist: 600};
  let goal = {...HOME}, cam = {...HOME}, fresh = true, whole = true, looping = false, before = 0;
  const calm = matchMedia("(prefers-reduced-motion: reduce)");
  const size = () => [Math.max(cv.clientWidth, 50), Math.max(cv.clientHeight, 50)];
  function eyes(c) {
    const cy = Math.cos(c.yaw), sy = Math.sin(c.yaw), cp = Math.cos(c.pitch), sp = Math.sin(c.pitch), f = [-sy * cp, cy * cp, -sp];
    return {r: [cy, sy, 0], u: [-sy * sp, cy * sp, cp], f, eye: [c.x - f[0] * c.dist, c.y - f[1] * c.dist, -f[2] * c.dist]};
  }
  const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  function screen(c, p) { const {r, u, f, eye} = eyes(c), [w, h] = size(), d = [p[0] - eye[0], p[1] - eye[1], p[2] - eye[2]], z = dot(d, f); return [w / 2 + dot(d, r) / z / FOV * h / 2, h / 2 - dot(d, u) / z / FOV * h / 2, z]; }
  function ray(c, x, y) { const {r, u, f, eye} = eyes(c), [w, h] = size(), a = (x - w / 2) / (h / 2) * FOV, b = (h / 2 - y) / (h / 2) * FOV; return {eye, d: [0, 1, 2].map(i => f[i] + a * r[i] + b * u[i])}; }
  function ground(c, x, y) { const {eye, d} = ray(c, x, y), z = eye[2] > 0 ? 0 : -THICK, t = (z - eye[2]) / d[2]; return t > 0 && t < 20 * c.dist ? [eye[0] + t * d[0], eye[1] + t * d[1]] : null; }
  function fits(b, c, tall = 0) {                                                    // the place from which a box [x0, y0, x1, y1] in mm fills the picture
    const [w, h] = size(), low = h - 6, at = {...c, x: (b[0] + b[2]) / 2, y: (b[1] + b[3]) / 2, dist: 3000};
    for (let round = 0; round < 5; round++) {
      const p = [[0, 1, 0], [2, 1, 0], [2, 3, 0], [0, 3, 0], [0, 3, 1], [2, 3, 1]].map(([i, j, k]) => screen(at, [b[i], b[j], k * tall])), x = p.map(q => q[0]), y = p.map(q => q[1]), x0 = Math.min(...x), x1 = Math.max(...x), y0 = Math.min(...y), y1 = Math.max(...y);
      const u = ground(at, (x0 + x1) / 2, (y0 + y1) / 2), v = ground(at, w / 2, low / 2);
      if (u && v) { at.x += u[0] - v[0]; at.y += u[1] - v[1]; }
      at.dist = Math.max(at.dist * Math.max((x1 - x0) / (w - 24), (y1 - y0) / (low - 16)), 6);
    }
    return at;
  }
  const FULL = [X(0), Y(B.h), X(B.w), Y(0)];
  function fit() { goal = fits(FULL, goal, 13); whole = true; }
  function fly(b, margin = 0) { if (goal.pitch < 0.5) goal.pitch = goal.pitch < 0 ? -goal.pitch : 0.95; if (goal.pitch < 0.5) goal.pitch = 0.95; goal = fits([b[0] - margin, b[1] - margin, b[2] + margin, b[3] + margin], goal); whole = false; }
  function zoom(f, x, y) {
    const a = ground(goal, x, y); goal.dist = Math.min(Math.max(goal.dist / f, 5), 1600);
    const b = ground(goal, x, y); if (a && b) { goal.x += a[0] - b[0]; goal.y += a[1] - b[1]; } keep(); whole = false;
  }
  function keep() { goal.x = Math.min(Math.max(goal.x, FULL[0]), FULL[2]); goal.y = Math.min(Math.max(goal.y, FULL[1]), FULL[3]); }
  function turn(dx, dy) { goal.yaw -= dx * 0.006 * (goal.pitch < 0 ? -1 : 1); goal.pitch = Math.min(Math.max(goal.pitch + dy * 0.006, -RIGHT), RIGHT); whole = false; }
  function move(dx, dy) { const [, h] = size(), k = 2 * goal.dist * FOV / h, {r, u} = eyes(goal), l = Math.hypot(u[0], u[1]), s = Math.max(l, 0.35) * l || 1; goal.x -= r[0] * dx * k - u[0] / s * dy * k; goal.y -= r[1] * dx * k - u[1] / s * dy * k; keep(); whole = false; }
  function matrix(c) {
    const {r, u, f, eye} = eyes(c), [w, h] = size(), near = Math.max(c.dist * 0.03, 0.4), far = c.dist + 900, a = 1 / FOV, ax = a * h / w, k = (far + near) / (far - near), l = 2 * far * near / (far - near);
    const row = (v, s) => [v[0] * s, v[1] * s, v[2] * s, -dot(v, eye) * s], X_ = row(r, ax), Y_ = row(u, a), F = row(f, 1);
    return {eye, m: new Float32Array([0, 1, 2, 3].flatMap(i => [X_[i], Y_[i], F[i] * k - (i === 3 ? l : 0), F[i]]))};
  }

  // ---- colours of this moment
  let chosen = {nets: new Set(), parts: new Set()}, seen = null, glowing = B.signs.map(() => 0), sharp = 1, slow = 0;
  const blockOf = B.signs.map(s => S.blocks.find(b => b.name.toUpperCase() === s[0].toUpperCase()));
  function paint() {
    levels();
    if (!gl) return;
    const some = chosen.nets.size > 0, t = page.ticks;
    for (let i = 0; i < N; i++) { const c = LEVEL[state[i]] || LEVEL.none, me = chosen.nets.has(i); tints.net.set([...c, me ? 255 : some ? 82 : 204], 4 * i); }
    const now = blockOf.map(b => b ? b.nets.reduce((k, n) => k + page.level(views.cur(n)).flips, 0) : 0);             // the name of a block lights up while its nets switch
    if (seen && t !== seen.t) glowing = now.map((k, i) => k > seen.now[i] ? 0.45 + 0.55 * Math.min(1, 6 * (k - seen.now[i]) / Math.max(Math.abs(t - seen.t), 1) / blockOf[i].nets.length) : 0);
    if (!seen || t !== seen.t) seen = {now, t};
    B.signs.forEach((s, i) => tints.net.set([...SILK.map((v, k) => v * 0.86 + (LEVEL.h[k] - v * 0.86) * glowing[i]), 204], 4 * (N + i)));
    B.parts.forEach((p, i) => { tints.part[4 * i] = 255 * on[i]; tints.part[4 * i + 1] = chosen.parts.has(i) ? 255 : 0; });
    if (lost) return;
    gl.activeTexture(gl.TEXTURE0);
    for (const k of ["net", "part"]) { gl.bindTexture(gl.TEXTURE_2D, tint[k]); gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, 256, rows, gl.RGBA, gl.UNSIGNED_BYTE, tints[k]); }
    fresh = true;
  }
  function mark(parts, nets) {
    chosen = {nets: new Set(nets), parts: new Set(parts)};
    if (gl && !lost) {
      const keepTop = flats.top; flats.top = [];
      for (const i of parts) { const [, x0, y0, x1, y1, pads] = footOf(B.parts[i]); frame("top", area(B.parts[i], Math.min(x0, ...pads.map(q => q[0] - q[2] / 2)) - 28, Math.min(y0, ...pads.map(q => q[1] - q[3] / 2)) - 28, Math.max(x1, ...pads.map(q => q[0] + q[2] / 2)) + 28, Math.max(y1, ...pads.map(q => q[1] + q[3] / 2)) + 28), 14, -1, [255, 255, 255], 2.5); }
      const list = flats.top; flats.top = keepTop;
      gl.deleteBuffer(mesh.outline.buf); gl.deleteVertexArray(mesh.outline.vao); mesh.outline = flatMesh(list);
    }
    page.redraw();
  }

  function render() {
    const k = Math.min(devicePixelRatio || 1, 2) * sharp, [w, h] = size(), W = Math.round(w * k), H = Math.round(h * k);
    if (cv.width !== W || cv.height !== H) { cv.width = W; cv.height = H; }
    const {eye, m} = matrix(cam), above = eye[2] > -THICK / 2;
    gl.viewport(0, 0, W, H); gl.clearColor(...PAPER.map(v => v / 255), 1); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.enable(gl.DEPTH_TEST); gl.depthFunc(gl.LEQUAL); gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    const use = (p, what) => { gl.useProgram(p.p); gl.uniformMatrix4fv(p.at.vp, false, m); gl.uniform3fv(p.at.eye, eye); gl.uniform1f(p.at.px, 2 * FOV / H); gl.uniform1f(p.at.live, +opt.live); gl.uniform1i(p.at.tint, 0); gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, tint[what]); };
    const put = q => { if (q.n) { gl.bindVertexArray(q.vao); gl.drawArraysInstanced(gl.TRIANGLES, 0, q.corners, q.n); } };
    const lie = side => {                                                         // what lies flat on one side
      gl.enable(gl.BLEND); gl.depthMask(false);
      use(prog.flat, "net"); gl.uniform1f(prog.flat.at.z, side === "top" ? 0 : -THICK); put(mesh[side]);
      if (side === "top") { use(prog.text, "net"); gl.uniform1f(prog.text.at.z, 0); gl.uniform2f(prog.text.at.cells, 16, 6); gl.uniform1i(prog.text.at.letters, 1); gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, letters); if (above) put(mesh.text); use(prog.flat, "net"); gl.uniform1f(prog.flat.at.z, 0); put(mesh.outline); }
      gl.disable(gl.BLEND); gl.depthMask(true);
    };
    const slab = () => {
      use(prog.solid, "part"); gl.uniform4f(prog.solid.at.face, ...(opt.live ? [0.075, 0.15, 0.125] : [0.1, 0.33, 0.21]), opt.glass ? 0.45 : 1);
      if (opt.glass) { gl.enable(gl.BLEND); gl.depthMask(false); gl.enable(gl.CULL_FACE); }
      put(mesh.slab); gl.disable(gl.BLEND); gl.depthMask(true); gl.disable(gl.CULL_FACE);
    };
    const parts = () => { if (!opt.parts) return; use(prog.solid, "part"); gl.uniform4f(prog.solid.at.face, 0, 0, 0, 0); put(mesh.solids); };
    if (above) { if (opt.glass) lie("bottom"); slab(); lie("top"); parts(); } else { parts(); if (opt.glass) lie("top"); slab(); lie("bottom"); }
    gl.bindVertexArray(null);
  }
  function loop(now) {
    if (views.now !== "board" || lost) { looping = false; return; }
    const dt = Math.min((now - before) / 1000, 0.1), s = calm.matches ? 1 : 1 - Math.exp(-13 * dt); before = now;
    let far = 0;
    for (const k of ["x", "y", "yaw", "pitch"]) { const d = goal[k] - cam[k]; cam[k] += d * s; far = Math.max(far, Math.abs(d) * (k === "x" || k === "y" ? 1 / goal.dist : 1)); }
    const z = Math.log(goal.dist / cam.dist); cam.dist *= Math.exp(z * s); far = Math.max(far, Math.abs(z));
    if (far > 1e-5) fresh = true; else cam = {...goal};
    if (fresh) {
      fresh = false; render(); slow = dt > 0.07 ? slow + 1 : Math.max(slow - 1, 0);
      if (slow > 6 && sharp > 0.4) { sharp *= 0.7; slow = 0; }                         // a slow computer gets fewer pixels instead of a jerky picture
    }
    requestAnimationFrame(loop);
  }
  const wake = () => { if (!looping && gl && !lost && views.now === "board") { looping = true; before = performance.now(); requestAnimationFrame(loop); } };

  // ---- what is below the pointer
  function under(x, y) {
    const {eye, d} = ray(cam, x, y), above = eye[2] > -THICK / 2, side = above ? "top" : "bottom", z = above ? 0 : -THICK, t = (z - eye[2]) / d[2];
    let best = null, near = t > 0 ? t : Infinity;
    if (opt.parts) bodies.forEach((b, i) => {
      let a = 0, e = Infinity;
      for (let k = 0; k < 3; k++) { const p = (b[k] - eye[k]) / d[k], q = (b[k + 3] - eye[k]) / d[k]; a = Math.max(a, Math.min(p, q)); e = Math.min(e, Math.max(p, q)); }
      if (a <= e && a < near) { near = a; best = {part: i}; }
    });
    if (best || !(t > 0)) return best;
    const px = eye[0] + t * d[0], py = eye[1] + t * d[1], reach = 5 * 2 * t * FOV / size()[1]; let least = Math.max(reach, B.track / 200);
    for (const [n, x0, y0, x1, y1, r = 0] of hits[side]) {
      const u = x1 - x0, v = y1 - y0, l = u * u + v * v, k = l ? Math.min(Math.max(((px - x0) * u + (py - y0) * v) / l, 0), 1) : 0, e = Math.hypot(px - x0 - k * u, py - y0 - k * v) - r;
      if (e < least) { least = e; best = {net: n}; }
    }
    return best;
  }
  const wire = n => B.nets[n][0] ? {net: views.cur(B.nets[n][0])} : {wire: n};
  function take(q) { if (!q) page.pick(null); else if (q.part !== undefined) page.pick({part: q.part}); else page.pick(page.isRail(B.nets[q.net][0]) ? null : wire(q.net)); }

  // ---- words for the side panel
  const chipName = i => page.first[i].name, unit = (p, v) => p[1] === "R" || p[1] === "RV" ? v.replace(/([kM])?$/, " $1Ω") : p[1] === "C" ? v.replace(/([unp])$/, (_, q) => ` ${q === "u" ? "µ" : q}F`) : v;
  const lamp = n => `<i class="lamp" data-copper="${n}"></i> `, link = n => n < 0 ? "not connected" : n === B.vdd ? "VDD (supply)" : n === B.gnd ? "GND (supply)" : lamp(n) + (B.nets[n][0] ? `<a href="#" data-copper-net="${n}">${esc(page.name(views.cur(B.nets[n][0])))}</a>` : `<a href="#" data-copper-net="${n}">${esc(B.nets[n][1])}</a> <span class="dim">(only on the board)</span>`);
  const some = (a, f, k = 8) => a.slice(0, k).map(f).join(", ") + (a.length > k ? ` and ${a.length - k} more` : ""), partLink = i => `<a href="#" data-part="${i}">${B.parts[i][0]}</a>`;
  function partHtml(i) {
    const p = B.parts[i], mos = p[1] === "nmos" || p[1] === "pmos", note = B.notes[p[9]], added = note.startsWith("added:"), names = {G: "Gate", S: "Source", D: "Drain", A: "Anode", K: "Cathode"}, f = footOf(p);
    return `<p><b>${p[0]}</b>, ${KIND[p[1]]} ${esc(mos || p[1] === "D" ? p[2] : p[1] === "J" ? `(${p[10].toLowerCase()})` : unit(p, p[2]))}${mos ? `, <span data-on="${i}"></span>` : ""}</p>`
      + `<table>${p[7].map((n, k) => `<tr><td>${names[f[6][k]] || (p[7].length > 1 ? `Pad ${f[6][k]}` : "Pad")}</td><td>${link(n)}</td></tr>`).join("")}</table>`
      + (added ? `<p>Not on the chip. Added: ${esc(note.slice(6).trim())}.</p>` : note ? `<p>${esc(note[0].toUpperCase() + note.slice(1))}.</p>` : "")
      + (p[8].length ? `<p>Stands for ${p[8].length > 1 ? "the transistors" : "transistor"} ${some(p[8], d => `<a href="#" data-dev="${d}">${chipName(d)}</a>`)} of the chip.</p><div class="row"><button data-onchip="${p[8][0]}">Show on the chip</button></div>` : added ? "" : '<p class="dim">Single parts need it; the chip does without.</p>');
  }
  const wireHtml = n => `<p><b>${esc(B.nets[n][1])}</b> ${lamp(n)}: a wire that only the board has.</p><p>Joins ${some(atNet[n], partLink, 12)}.</p>`;
  page.describe.push(p => p.part !== undefined ? partHtml(p.part) : p.wire !== undefined ? wireHtml(p.wire) : null);
  page.append.push(p => {
    const show = what => views.now === "board" ? "" : `<div class="row"><button data-onboard="${what}">Show on the board</button></div>`;
    if (p.block !== undefined) { const b = S.blocks.find(q => q.id === p.block), i = B.signs.findIndex(s => s[0].toUpperCase() === b.name.toUpperCase()); return i < 0 ? "" : show(`s${i}`); }
    if (p.device !== undefined && p.name && p.name[0] === "t") { const i = page.first.findIndex(d => d.name === p.name), a = byDevice.get(i); return a ? `<p>On the board: ${some(a, partLink)}.</p>${show(`d${i}`)}` : i >= 0 ? '<p class="dim">Not on the board: it never conducts or leads nowhere.</p>' : ""; }
    if (p.net !== undefined && first.has(p.net) && !page.isRail(p.net)) { const n = first.get(p.net), l = B.tracks.reduce((a, q) => { if (q[0] === n) for (let i = 2; i + 3 < q.length; i += 2) a += Math.hypot(q[i + 2] - q[i], q[i + 3] - q[i + 1]); return a; }, 0); return `<p>On the board: ${Math.round(l / 100)} mm of track to ${some(atNet[n], partLink)}.</p>${show(`n${n}`)}`; }
    return "";
  });
  function words() {                                                              // only what changes, so that links stay the same while the chip runs
    for (const q of document.querySelectorAll("[data-copper]")) { const c = `lamp ${state[+q.dataset.copper]}`; if (q.className !== c) q.className = c; }
    for (const q of document.querySelectorAll("[data-on]")) { const i = +q.dataset.on, g = pin(B.parts[i], "G"), t = val[g] < 0 ? "state unknown" : state[g] === "busy" ? "switching fast" : on[i] ? "conducting" : "off"; if (q.textContent !== t) q.textContent = t; }
  }
  page.frames.push(() => {
    if (views.now !== "board") { if (page.picked && (page.picked.part !== undefined || page.picked.wire !== undefined)) { levels(); words(); } seen = null; return; }
    paint(); words();
    const t = page.listening ? "Pause" : "Listen to the chip", n = page.circuit ? page.circuit.ops.length : 0, q = $("#listen3");
    if (q.textContent !== t) { q.textContent = t; q.classList.toggle("on", page.listening); }
    const said = `This board is a drawing, nobody has built it. ${opt.live ? "Its colours are the levels of the simulated chip." : ""}${n ? " Your edits and melodies change the chip, not the board drawn here." : ""}`;
    if ($("#boardnote").textContent !== said) $("#boardnote").textContent = said;
    wake();
  });

  // ---- choosing
  const around = list => list.reduce((a, i) => { const b = bodies[i]; return [Math.min(a[0], b[0]), Math.min(a[1], b[1]), Math.max(a[2], b[3]), Math.max(a[3], b[4])]; }, [1e9, 1e9, -1e9, -1e9]);
  function reveal(b) { const [w, h] = size(), at = screen(goal, [(b[0] + b[2]) / 2, (b[1] + b[3]) / 2, 0]); if (at[2] > 0 && at[0] > 30 && at[0] < w - 30 && at[1] > 30 && at[1] < h - 40 && goal.dist < 160) return; fly(b, 9); }
  function select(p, look) {
    if (!p) return mark([], []);
    if (p.part !== undefined) { mark([p.part], []); if (look) reveal(around([p.part])); }
    else if (p.wire !== undefined) { mark([], [p.wire]); if (look) reveal(around(atNet[p.wire])); }
    else if (p.device !== undefined) { const a = byDevice.get(page.first.findIndex(d => d.name === p.name)) || []; mark(a, []); if (look && a.length) reveal(around(a)); }
    else if (p.net !== undefined) { const a = [...first.keys()].filter(n => views.cur(n) === p.net).map(n => first.get(n)); mark([], a); if (look && a.length) fly(around(a.flatMap(n => atNet[n])), 4); }
    else mark([], []);
    wake();
  }
  let mine = false;                                                               // chosen in this view: it does not move then
  page.chosen.push(p => { if (views.now === "board") select(p, !mine); });
  document.addEventListener("click", e => {
    const q = e.target.closest("[data-part],[data-copper-net],[data-onchip],[data-onboard],[data-cam]"), z = e.target.closest("[data-do]");
    if (!q && !(z && views.now === "board")) return;
    e.preventDefault(); e.stopPropagation();
    const [w, h] = size(), s = q ? q.dataset : null;
    if (z) z.dataset.do === "fit" ? fit() : zoom(z.dataset.do === "in" ? 1.5 : 1 / 1.5, w / 2, h / 2);
    else if (s.cam === "above") { goal.pitch = RIGHT; goal.yaw = 2 * Math.PI * Math.round(goal.yaw / 2 / Math.PI); fit(); }
    else if (s.cam === "over") { goal.pitch = -(Math.abs(goal.pitch) < 0.3 ? 0.95 * Math.sign(goal.pitch || 1) : goal.pitch); if (whole) fit(); }
    else if (s.onchip !== undefined) { views.show("layout"); page.pick({device: +s.onchip}, true); }
    else if (s.part !== undefined) { views.show("board"); page.pick({part: +s.part}); }
    else if (s.copperNet !== undefined) page.pick(wire(+s.copperNet));
    else if (s.onboard !== undefined) { const p = page.picked, i = +s.onboard.slice(1); views.show("board"); if (s.onboard[0] === "s") go(i); else select(p, true); }
    wake();
  }, true);
  const go = i => { const [, , ...b] = B.signs[i]; $("#goto").value = i; fly([X(b[0]), Y(b[3]), X(b[2]), Y(b[1])]); wake(); };
  $("#goto").onchange = e => { if (e.target.value === "") fit(); else go(+e.target.value); wake(); };
  $("#finish").onchange = e => { opt.live = e.target.value === "live"; $("#boardkey").hidden = !opt.live; page.redraw(); };
  $("#showparts").onchange = e => { opt.parts = e.target.checked; page.redraw(); };
  $("#glass").onchange = e => { opt.glass = e.target.checked; page.redraw(); };
  $("#listen3").onclick = () => page.listen(!page.listening);

  // ---- pointer, touch, keys
  const down = new Map(); let far = 0, span = 0;
  const spot = e => { const r = cv.getBoundingClientRect(); return [e.clientX - r.x, e.clientY - r.y]; };
  cv.addEventListener("contextmenu", e => e.preventDefault());
  cv.addEventListener("wheel", e => { e.preventDefault(); zoom(Math.exp(-e.deltaY * (e.deltaMode ? 0.05 : 0.0015)), ...spot(e)); wake(); }, {passive: false});
  cv.addEventListener("pointerdown", e => { cv.setPointerCapture(e.pointerId); down.set(e.pointerId, {at: spot(e), slide: e.button === 2 || e.button === 1 || e.shiftKey}); if (down.size === 1) far = 0; else far = 99; span = 0; if (e.button === 1) e.preventDefault(); });
  cv.addEventListener("pointermove", e => {
    const q = down.get(e.pointerId);
    if (!q) return;
    const [x, y] = spot(e), dx = x - q.at[0], dy = y - q.at[1]; far += Math.abs(dx) + Math.abs(dy);
    if (down.size === 2) {
      q.at = [x, y]; const [a, b] = [...down.values()].map(v => v.at), l = Math.hypot(a[0] - b[0], a[1] - b[1]);
      if (span) zoom(l / span, (a[0] + b[0]) / 2, (a[1] + b[1]) / 2); span = l; move(dx / 2, dy / 2);
    } else if (far > 5) { q.slide ? move(dx, dy) : turn(dx, dy); q.at = [x, y]; } else return;
    wake();
  });
  const up = e => { const q = down.get(e.pointerId); down.delete(e.pointerId); span = 0; return q; };
  cv.addEventListener("pointercancel", up);
  cv.addEventListener("pointerup", e => { const q = up(e); if (q && far <= 5 && !q.slide && e.button === 0) { mine = true; take(under(...spot(e))); mine = false; } });
  cv.addEventListener("dblclick", e => { const at = ground(goal, ...spot(e)); if (at) { zoom(goal.dist > 60 ? goal.dist / 45 : 1.6, ...spot(e)); wake(); } });
  document.addEventListener("keydown", e => {
    if (views.now !== "board" || /INPUT|SELECT|TEXTAREA/.test(e.target.tagName) || e.ctrlKey || e.metaKey || e.altKey) return;
    const [w, h] = size(), f = {f: fit, F: fit, "+": () => zoom(1.4, w / 2, h / 2), "-": () => zoom(1 / 1.4, w / 2, h / 2), ArrowLeft: () => turn(-25, 0), ArrowRight: () => turn(25, 0), ArrowUp: () => turn(0, -20), ArrowDown: () => turn(0, 20)}[e.key];
    if (f) { e.preventDefault(); e.stopPropagation(); f(); wake(); }
  }, true);
  cv.addEventListener("webglcontextlost", e => { e.preventDefault(); lost = true; });
  cv.addEventListener("webglcontextrestored", () => { lost = false; start(); page.redraw(); });
  new ResizeObserver(() => { if (views.now !== "board" || !gl) return; if (whole) { fit(); cam = {...goal}; } fresh = true; wake(); }).observe(cv);

  views.watch.push(name => {
    if (name !== "board") return;
    if (!gl) {
      let why = "";
      try { if (!start()) why = "This browser shows no 3D graphics (WebGL 2)."; } catch (e) { gl = null; why = "The 3D view could not start: " + e.message; }
      if (why) { box.querySelector(".stage").innerHTML = `<p class="sorry">${esc(why)} The other views work without it.</p>`; for (const q of box.querySelectorAll(".head label, .head [data-cam]")) q.hidden = true; return; }
      fit(); cam = {...goal, dist: goal.dist * 1.25, yaw: 0.35};
    }
    select(page.picked, !!page.picked && page.picked.block === undefined);
    wake();
  });
  document.querySelector('[data-view="board"]').hidden = false;
  return {under, screen: p => screen(cam, p), place(i) { const b = bodies[i]; return screen(cam, [(b[0] + b[3]) / 2, (b[1] + b[4]) / 2, b[5]]); }, fly, go, get cam() { return cam; }, get still() { return Math.abs(Math.log(goal.dist / cam.dist)) < 1e-4; }, state, val, on, links: copper.links, hits, X, Y};
})() : null;
