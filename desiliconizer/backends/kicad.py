"""The sheets as a KiCad project (version 8 and later): one page per block, with its own symbols.

The symbols are drawn here and do not come from KiCad's libraries. Gates have no supply pins. Nets that leave a sheet
are global labels. The identifiers are derived from the names, so that the same circuit always gives the same files.
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import textwrap
import uuid
from collections import defaultdict
from pathlib import Path

from . import backend, write_text

MM = 1.27
LIB = "DeSiliconizer"
PAPER = (("A4", 297, 210), ("A3", 420, 297), ("A2", 594, 420), ("A1", 841, 594), ("A0", 1189, 841))
SPACE = uuid.UUID("5b0b3c0e-6a53-4f3c-9f0b-0d1e51c0de51")
VERSION = 20231120
PASSIVE = ("TG", "PULL", "MOS", "STORE")


def q(text):
    return '"' + str(text).replace("\\", "\\\\").replace('"', '\\"').replace("\n", " ") + '"'


def _n(v):
    return f"{round(v * MM, 4):g}"


def _font(size=1.27, just="", hide=False):
    return f"(effects (font (size {size:g} {size:g})){f' (justify {just})' if just else ''}{' (hide yes)' if hide else ''})"


def _uid(*key):
    return str(uuid.uuid5(SPACE, "/".join(map(str, key))))


def symbol_text(s, name, kind, prefix):
    """A symbol of the library. Its y axis points up."""
    ref = "U" if not kind == "MOS" else "Q"
    out = [f'(symbol {q(prefix + name)} (pin_numbers hide) (pin_names (offset 0) hide) (exclude_from_sim no) (in_bom yes) (on_board yes)',
           f'(property "Reference" {q(ref)} (at {_n(s.w / 2)} {_n(1)} 0) {_font()})', f'(property "Value" {q(name)} (at {_n(s.w / 2)} {_n(-s.h - 1)} 0) {_font(hide=True)})',
           f'(property "Footprint" "" (at 0 0 0) {_font(hide=True)})', f'(property "Datasheet" "" (at 0 0 0) {_font(hide=True)})', f'(symbol {q(name + "_0_1")}']
    for pts, closed in s.lines:
        pts = pts + pts[:1] if closed else pts
        out.append("(polyline (pts " + " ".join(f"(xy {_n(x)} {_n(-y)})" for x, y in pts) + f') (stroke (width 0.2) (type default)) (fill (type {"background" if closed else "none"})))')
    for x, y, r in s.circles:
        out.append(f"(circle (center {_n(x)} {_n(-y)}) (radius {_n(r)}) (stroke (width 0.2) (type default)) (fill (type background)))")
    for x, y, t, z, a in s.texts:
        out.append(f'(text {q(t)} (at {_n(x)} {_n(-y)} 0) {_font(round(z * MM * 0.8, 2), {"start": "left", "end": "right"}.get(a, ""))})')
    out.append(f') (symbol {q(name + "_1_1")}')
    for i, (pin, x, y, side, n) in enumerate(s.pins):
        way = {"l": 0, "r": 180, "u": 270, "d": 90}[side]
        use = "passive" if kind in PASSIVE else "output" if side == "r" else "input"
        out.append(f'(pin {use} line (at {_n(x)} {_n(-y)} {way}) (length {_n(n)}) (name {q(pin)} {_font()}) (number {q(i + 1)} {_font()}))')
    return "\n".join(out) + "))"


def rail_text(up, prefix=""):
    name = "VDD" if up else "GND"
    line = [[(0, 0), (0, 0.6)], [(-0.8, 0.6), (0.8, 0.6)]] if up else [[(0, 0), (0, -0.5)], [(-0.9, -0.5), (0.9, -0.5)], [(-0.5, -0.9), (0.5, -0.9)], [(-0.15, -1.3), (0.15, -1.3)]]
    body = " ".join("(polyline (pts " + " ".join(f"(xy {_n(x)} {_n(y)})" for x, y in p) + ") (stroke (width 0.25) (type default)) (fill (type none)))" for p in line)
    return (f'(symbol {q(prefix + name)} (power) (pin_numbers hide) (pin_names (offset 0) hide) (exclude_from_sim no) (in_bom yes) (on_board yes)'
            f'(property "Reference" "#PWR" (at 0 0 0) {_font(hide=True)}) (property "Value" {q(name)} (at 0 {_n(1.8 if up else -2.4)} 0) {_font(1.0)})'
            f'(property "Footprint" "" (at 0 0 0) {_font(hide=True)}) (property "Datasheet" "" (at 0 0 0) {_font(hide=True)})'
            f'(symbol {q(name + "_0_1")} {body}) (symbol {q(name + "_1_1")} (pin power_in line (at 0 0 {90 if up else 270}) (length 0) (name {q(name)} {_font()}) (number "1" {_font()}))))')


def _paper(w, h):
    for name, a, b in PAPER:
        if w <= a and h <= b:
            return f'(paper "{name}")', a, b
    return f'(paper "User" {w:g} {h:g})', w, h


def _head(uid, paper, title, notes):
    notes = [line for t in notes for line in textwrap.wrap(t, 80)[::-1]]         # KiCad stacks the comments upwards and does not break them
    return (f'(kicad_sch (version {VERSION}) (generator "desiliconizer") (generator_version "1") (uuid {q(uid)}) {paper}\n(title_block (title {q(title)}) '
            + " ".join(f"(comment {i + 1} {q(t)})" for i, t in enumerate(notes)) + ")")


def page(s, dr, project, root, number):
    """One sheet as text, and which net each pin must end up on: (reference, pin number) -> net."""
    uid, path = _uid(project, "page", s.id), f"/{root}/{_uid(project, 'sheet', s.id)}"
    paper, pw, ph = _paper(s.w * MM + 26, s.h * MM + 45)
    dx, dy = 10 + max(0, int((pw - 26 - s.w * MM) / 2 / MM)), 10
    at = lambda x, y: f"{round((x + dx) * MM, 4):g} {round((y + dy) * MM, 4):g}"                        # noqa: E731
    kinds, out, pins = {}, [], {}
    for p in s.parts:
        e = dr.elements.items[p.element]
        kinds[p.symbol.name] = (p.symbol, e.kind)
        ref = f"Q{p.transistor + 1}" if p.transistor is not None else f"U{e.id + 1}"
        fields = [("Reference", ref, p.symbol.w / 2, -1, False), ("Value", p.symbol.name, p.symbol.w / 2, p.symbol.h + 1, True), ("Footprint", "", 0, 0, True), ("Datasheet", "", 0, 0, True),
                  ("Description", e.words, 0, 0, True), ("Confidence", f"{e.conf:.2f}", 0, 0, True), ("Transistors", 1 if p.transistor is not None else len(e.transistors), 0, 0, True)]
        if e.box:
            fields.append(("Place on the die", " ".join(f"{v:.0f}" for v in e.box), 0, 0, True))
        if e.note:
            fields.append(("Note", e.note, 0, 0, True))
        out.append(f'(symbol (lib_id {q(f"{LIB}:{p.symbol.name}")}) (at {at(p.x, p.y)} 0) (unit 1) (exclude_from_sim no) (in_bom yes) (on_board yes) (dnp no) (uuid {q(_uid(path, ref))})\n'
                   + "\n".join(f"(property {q(k)} {q(v)} (at {at(p.x + x, p.y + y)} 0) {_font(0.9 if k == 'Reference' else 1.27, hide=h)})" for k, v, x, y, h in fields)
                   + "".join(f' (pin "{i + 1}" (uuid {q(_uid(path, ref, i))}))' for i in range(len(p.nets)))
                   + f' (instances (project {q(project)} (path {q(path)} (reference {q(ref)}) (unit 1)))))')
        for i, n in enumerate(p.nets):
            pins[ref, str(i + 1)] = n
    for i, (n, x, y, up) in enumerate(s.rails):
        ref, name = f"#PWR{number:02d}{i + 1:02d}", "VDD" if up else "GND"
        kinds[name] = None
        out.append(f'(symbol (lib_id {q(f"{LIB}:{name}")}) (at {at(x, y)} 0) (unit 1) (exclude_from_sim no) (in_bom yes) (on_board yes) (dnp no) (uuid {q(_uid(path, ref))})'
                   f'(property "Reference" {q(ref)} (at {at(x, y)} 0) {_font(hide=True)}) (property "Value" {q(name)} (at {at(x, y - 1.8 if up else y + 2.4)} 0) {_font(1.0)})'
                   f'(property "Footprint" "" (at {at(x, y)} 0) {_font(hide=True)}) (property "Datasheet" "" (at {at(x, y)} 0) {_font(hide=True)})'
                   f'(pin "1" (uuid {q(_uid(path, ref, 1))})) (instances (project {q(project)} (path {q(path)} (reference {q(ref)}) (unit 1)))))')
    for i, (n, a, b, c, d) in enumerate(s.wires):
        out.append(f'(wire (pts (xy {at(a, b)}) (xy {at(c, d)})) (stroke (width 0) (type default)) (uuid {q(_uid(path, "wire", i))}))')
    for i, (n, x, y) in enumerate(s.dots):
        out.append(f'(junction (at {at(x, y)}) (diameter 0) (color 0 0 0 0) (uuid {q(_uid(path, "dot", i))}))')
    for i, l in enumerate(s.labels):
        turn, just = (180, "right") if l.side == "l" else (0, "left")
        if l.everywhere:
            out.append(f'(global_label {q(dr.names[l.net])} (shape {"input" if l.side == "l" else "output"}) (at {at(l.x, l.y)} {turn}) {_font(just=just)} (uuid {q(_uid(path, "label", i))})'
                       f'(property "Intersheetrefs" "${{INTERSHEET_REFS}}" (at {at(l.x, l.y)} 0) {_font(hide=True)}))')
        else:
            out.append(f'(label {q(dr.names[l.net])} (at {at(l.x, l.y)} {turn}) {_font(1.0, just + " bottom")} (uuid {q(_uid(path, "label", i))}))')
    lib = "\n".join(rail_text(k == "VDD", LIB + ":") if v is None else symbol_text(v[0], k, v[1], LIB + ":") for k, v in sorted(kinds.items()))
    text = _head(uid, paper, s.name, [s.note, "Read from die photographs. How sure each symbol is stands in its fields."]) + f"\n(lib_symbols\n{lib})\n" + "\n".join(out) + ")\n"
    return text, pins, kinds


def _overview(dr, about, project, root, title):
    """The first page: every block as a sheet, with the arrows of the block diagram if there is one."""
    k, out, pos = 0.2, [], {}                                     # five pixels of the diagram are one step of the grid
    bw, bh = (about.get("box") or (165, 60)) if dr.given else (165, 60)
    if dr.given:
        for b in dr.blocks:
            pos[b["id"]] = (b["at"][0] * k, b["at"][1] * k, bw * k, bh * k)
    else:
        for i, s in enumerate(dr.sheets):
            pos[s.id] = (i % 5 * 210 * k, i // 5 * 100 * k, bw * k, bh * k)
    wide = max(x + w for x, _, w, _ in pos.values())
    at = lambda x, y: f"{round(x * MM + 25.4, 3):g} {round(y * MM + 38.1, 3):g}"                           # noqa: E731
    for i, s in enumerate(dr.sheets):
        x, y, w, h = pos[s.id]
        out.append(f'(sheet (at {at(x, y)}) (size {round(w * MM, 3):g} {round(h * MM, 3):g}) (stroke (width 0.25) (type solid)) (fill (color 232 246 236 1)) (uuid {q(_uid(project, "sheet", s.id))})'
                   f'(property "Sheetname" {q(s.name)} (at {at(x, y - 0.6)} 0) {_font(1.6, "left bottom")}) (property "Sheetfile" {q(s.id + ".kicad_sch")} (at {at(x, y + h + 0.6)} 0) {_font(0.9, "left top")})'
                   f'(instances (project {q(project)} (path "/{root}" (page "{i + 2}")))))')
    for i, a in enumerate(about.get("arrows", ()) if dr.given else ()):
        p = [(x * k, y * k) for x, y in a["path"]]
        w = 0.6 if a.get("wide") else 0.3
        out.append(f'(polyline (pts {" ".join(f"(xy {at(*c)})" for c in p)}) (stroke (width {w}) (type default) (color 60 70 85 1)) (uuid {q(_uid(project, "arrow", i))}))')
        (x0, y0), (x1, y1) = p[-2:]
        n = max(abs(x1 - x0) + abs(y1 - y0), 1e-6)
        ux, uy = (x1 - x0) / n * 1.4, (y1 - y0) / n * 1.4
        tip = [(x1 - ux - uy * 0.6, y1 - uy + ux * 0.6), (x1, y1), (x1 - ux + uy * 0.6, y1 - uy - ux * 0.6)]
        out.append(f'(polyline (pts {" ".join(f"(xy {at(*c)})" for c in tip)}) (stroke (width {w}) (type default) (color 60 70 85 1)) (uuid {q(_uid(project, "tip", i))}))')
        if a.get("text"):
            out.append(f'(text {q(a["text"])} (at {at(a["at"][0] * k, a["at"][1] * k)} 0) {_font(1.2, "left bottom")} (uuid {q(_uid(project, "text", i))}))')
    high = max(y + h for _, y, _, h in pos.values())
    paper = _paper(wide * MM + 60, high * MM + 80)[0]
    notes = ["Read from die photographs by DeSiliconizer.", "The names of the blocks and the arrows between them were given by hand." if dr.given else "The parts were divided by how closely they are connected."]
    return _head(root, paper, title, notes) + "\n(lib_symbols)\n" + "\n".join(out) + f'\n(sheet_instances (path "/" (page "1"))))\n'


def project_files(dr, about, name, title):
    """All files of the project as text, and the net of every pin."""
    root = _uid(name, "root")
    files, pins, kinds = {}, {}, {}
    for i, s in enumerate(dr.sheets):
        files[s.id + ".kicad_sch"], a, b = page(s, dr, name, root, i + 2)
        pins.update(a)
        kinds.update(b)
    files[name + ".kicad_sch"] = _overview(dr, about or {}, name, root, title)
    files[LIB + ".kicad_sym"] = (f'(kicad_symbol_lib (version {VERSION}) (generator "desiliconizer") (generator_version "1")\n'
                                 + "\n".join(rail_text(k == "VDD") if v is None else symbol_text(v[0], k, v[1], "") for k, v in sorted(kinds.items())) + ")\n")
    files["sym-lib-table"] = f'(sym_lib_table (version 7)\n (lib (name {q(LIB)}) (type "KiCad") (uri "${{KIPRJMOD}}/{LIB}.kicad_sym") (options "") (descr "Symbols of the extracted circuit")))\n'
    files[name + ".kicad_pro"] = json.dumps({"meta": {"filename": name + ".kicad_pro", "version": 1}, "schematic": {"legacy_lib_dir": "", "legacy_lib_list": []},
                                             "sheets": [[root, "Root"]] + [[_uid(name, "sheet", s.id), s.name] for s in dr.sheets]}, indent=2) + "\n"
    return files, pins


def file_name(text):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", text).strip("_").lower() or "chip"


def check(folder, name, pins, timeout=120):
    """Lets KiCad read the files and compares its netlist with ours. None without KiCad, else a list of differences."""
    tool = shutil.which("kicad-cli")
    if not tool:
        return None
    out = Path(folder) / "netlist.tmp"
    try:
        r = subprocess.run([tool, "sch", "export", "netlist", "--format", "kicadsexpr", "-o", str(out), str(Path(folder) / f"{name}.kicad_sch")], capture_output=True, text=True, timeout=timeout)
        if r.returncode or not out.exists():
            return ["KiCad could not read the files: " + (r.stderr or r.stdout).strip()[-300:]]
        text = out.read_text()
    except subprocess.TimeoutExpired:
        return ["KiCad did not answer in time"]
    finally:
        out.unlink(missing_ok=True)
        (Path(folder) / f"{name}.kicad_prl").unlink(missing_ok=True)     # KiCad's own notes about the window
    theirs = {}
    for i, block in enumerate(re.split(r"\(net\s+\(code", text[text.index("(nets"):])[1:]):
        for ref, pin in re.findall(r'\(node\s+\(ref "([^"]+)"\)\s+\(pin "([^"]+)"\)', block):
            theirs[ref, pin] = i
    bad = [f"{a}.{b} is missing" for a, b in sorted(pins.keys() - theirs.keys())]
    ours, other = defaultdict(set), defaultdict(set)
    for p, n in pins.items():
        if p in theirs:
            ours[n].add(theirs[p])
            other[theirs[p]].add(n)
    bad += [f"net {n} is in {len(v)} pieces" for n, v in sorted(ours.items()) if len(v) > 1]
    bad += [f"nets {sorted(v)} are joined" for v in other.values() if len(v) > 1]
    return bad


@backend("kicad", "readable schematic as a KiCad project, one page per block")
def write(ctx, folder):
    dr, name, out = ctx.drawing, file_name(ctx.design.name), folder / "kicad"
    out.mkdir(parents=True, exist_ok=True)
    files, _ = project_files(dr, ctx.about, name, ctx.design.name)
    for old in out.glob("*.kicad_sch"):
        if old.name not in files:
            old.unlink()
    return [write_text(out / k, v) for k, v in files.items()] + pdf(out, name)


def pdf(folder, name):
    """All pages as one PDF for those who have no KiCad. Only written where KiCad is installed."""
    tool, to = shutil.which("kicad-cli"), Path(folder) / f"{name}.pdf"
    to.unlink(missing_ok=True)
    if tool:
        try:
            subprocess.run([tool, "sch", "export", "pdf", "-o", str(to), str(Path(folder) / f"{name}.kicad_sch")], capture_output=True, timeout=120)
        except subprocess.TimeoutExpired:
            pass
        (Path(folder) / f"{name}.kicad_prl").unlink(missing_ok=True)
    return [to] if to.exists() else []
