"""The board as a KiCad file (version 8 and later), with a parts list and the positions for a pick and place machine."""
from __future__ import annotations

import csv
import io
import json
import math
import re
import shutil
import subprocess
import uuid
from collections import Counter, defaultdict
from pathlib import Path

from .footprints import model_place
from .layout import CLEAR, GRID, HOLE, SCREW, SLOT, TRACK, VIA

VERSION = 20240108
EDGE = 20.0                        # mm between the corner of the sheet and the board
SPACE = uuid.UUID("0f2b7e1c-55a4-4c53-8a0b-1f5d1c9b7a11")
LAYERS = """(0 "F.Cu" signal) (1 "In1.Cu" power "GND.Cu") (2 "In2.Cu" power "VDD.Cu") (31 "B.Cu" signal)
(34 "B.Paste" user) (35 "F.Paste" user) (36 "B.SilkS" user "B.Silkscreen") (37 "F.SilkS" user "F.Silkscreen") (38 "B.Mask" user) (39 "F.Mask" user)
(44 "Edge.Cuts" user) (45 "Margin" user) (46 "B.CrtYd" user "B.Courtyard") (47 "F.CrtYd" user "F.Courtyard") (48 "B.Fab" user) (49 "F.Fab" user)"""


LABELS = {"supply": "5 V", "pads": "other pads of the chip"}


def _q(text):
    return '"' + str(text).replace("\\", "\\\\").replace('"', '\\"').replace("\n", " ") + '"'


def _n(v):
    return f"{round(v, 4):g}"


def _uid(*key):
    return f'(uuid "{uuid.uuid5(SPACE, "/".join(map(str, key)))}")'


def _font(size, thick=None, just=""):
    return f"(effects (font (size {size:g} {size:g}) (thickness {thick or size * 0.15:.3g})){f' (justify {just})' if just else ''})"


def _line(kind, layer, a, b, width, *key):
    return f"({kind} (start {_n(a[0])} {_n(a[1])}) (end {_n(b[0])} {_n(b[1])}) (stroke (width {width:g}) (type solid)) (layer {_q(layer)}) {_uid(*key)})"


def _silk(f):
    """Lines of the outline that do not run over a pad."""
    x0, y0, x1, y1 = f.body
    if f.through:
        return [((x0, y0), (x1, y0)), ((x1, y0), (x1, y1)), ((x1, y1), (x0, y1)), ((x0, y1), (x0, y0))]
    if len(f.pads) == 3:
        return [((x0, y0 - 0.1), (x1 + 0.1, y0 - 0.1)), ((x1 + 0.1, y0 - 0.1), (x1 + 0.1, -0.55)), ((x1 + 0.1, y1 - 0.3), (x1 + 0.1, 0.55))]
    y = max(y1, f.pads[0].h / 2) + 0.12
    m = f.pads[0].x + f.pads[0].w / 2 + 0.2
    out = [((m, -y), (-m, -y)), ((m, y), (-m, y))]
    return out + ([((f.pads[0].x - f.pads[0].w / 2 - 0.2, -y), (f.pads[0].x - f.pads[0].w / 2 - 0.2, y))] if f.pins else [])      # cathode


def _footprint(p, numbers, names):
    f, part = p.foot, p.part
    turn = -90 * p.turn % 360                      # KiCad counts against the clock
    x0, y0, x1, y1 = f.yard
    below = 1.83 if len(f.pads) == 3 and not f.through else y1 + 0.45
    if f.through:
        below = y1 + 0.75
    what = ", ".join(f"T{i}" for i in part.origin[:12]) + (" ..." if len(part.origin) > 12 else "")
    size = 1.2 if f.through else 0.6
    up = turn if turn != 180 else 0                # text never stands on its head
    out = [f'(footprint {_q("DeSiliconizer:" + f.name)} (layer "F.Cu") {_uid(part.ref)} (at {_n(p.x + EDGE)} {_n(p.y + EDGE)} {turn})',
           f'(descr {_q(part.note or "")})',
           f'(property "Reference" {_q(part.ref)} (at 0 {_n(below)} {up}) (layer "F.SilkS") {_uid(part.ref, "ref")} {_font(size, 0.1 if size < 1 else None)})',
           f'(property "Value" {_q(part.value)} (at 0 0 {up}) (layer "F.Fab") {_uid(part.ref, "value")} {_font(0.5, 0.08)})',
           f'(property "On the chip" {_q(what or "added")} (at 0 0 {up}) (layer "F.Fab") (hide yes) {_uid(part.ref, "chip")} {_font(0.5, 0.08)})',
           f'(attr {"through_hole" if f.through else "smd"})']
    if f.through:                                  # say what is to be connected
        out.append(f'(fp_text user {_q(LABELS.get(part.value, part.value if part.kind == "J" else "TUNE").upper())} (at 0 {_n(y0 - 0.9)} {up}) (layer "F.SilkS") {_uid(part.ref, "label")} {_font(1.2)})')
        if part.kind == "J" and part.value == "supply":
            out += [f'(fp_text user "{sign}" (at {_n(f.pad(pin).x * 2.9)} 0 {up}) (layer "F.SilkS") {_uid(part.ref, sign)} {_font(1.6)})' for pin, sign in (("1", "+"), ("2", "-"))]
    for i, (a, b) in enumerate(_silk(f)):
        out.append(_line("fp_line", "F.SilkS", a, b, 0.12, part.ref, "silk", i))
    bx0, by0, bx1, by1 = f.body
    out.append(f'(fp_rect (start {_n(bx0)} {_n(by0)}) (end {_n(bx1)} {_n(by1)}) (stroke (width 0.1) (type solid)) (fill none) (layer "F.Fab") {_uid(part.ref, "fab")})')
    out.append(f'(fp_rect (start {_n(x0)} {_n(y0)}) (end {_n(x1)} {_n(y1)}) (stroke (width 0.05) (type solid)) (fill none) (layer "F.CrtYd") {_uid(part.ref, "yard")})')
    net_of = {f.pad(pin).number: (pin, n) for pin, n in part.pins.items()}
    for q in f.pads:
        pin, n = net_of.get(q.number, (q.number, None))
        net = f' (net {numbers[n]} {_q(names[n])}) (pinfunction {_q(pin)})' if n is not None else ""
        if q.drill:
            shape = "rect" if q.number == "1" else "circle"
            out.append(f'(pad {_q(q.number)} thru_hole {shape} (at {_n(q.x)} {_n(q.y)} {turn}) (size {_n(q.w)} {_n(q.h)}) (drill {q.drill:g}) (layers "*.Cu" "*.Mask"){net} {_uid(part.ref, "pad", q.number)})')
        else:
            out.append(f'(pad {_q(q.number)} smd roundrect (at {_n(q.x)} {_n(q.y)} {turn}) (size {_n(q.w)} {_n(q.h)}) (layers "F.Cu" "F.Paste" "F.Mask") (roundrect_rratio 0.2){net} {_uid(part.ref, "pad", q.number)})')
    if f.model:
        (mx, my), spin = model_place(f)
        out.append(f'(model {_q("${KICAD10_3DMODEL_DIR}/" + f.model + ".step")} (offset (xyz {_n(mx)} {_n(-my)} 0)) (scale (xyz 1 1 1)) (rotate (xyz 0 0 {spin})))')
    return "\n".join(out) + ")"


def _names(b):
    """One name per net, without doubles."""
    seen, out = Counter(), {}
    for n in sorted(b.names):
        s = {b.vdd: "VDD", b.gnd: "GND"}.get(n, str(b.names[n]))
        seen[s] += 1
        out[n] = s if seen[s] == 1 else f"{s}~{seen[s]}"
    return out


def text(q, title="", labels=()):
    """The .kicad_pcb file. ``labels``: (text, x, y, size) for the lower side, where no parts are."""
    b = q.board
    names = _names(b)
    numbers = {n: i + 1 for i, n in enumerate(sorted(b.names))}
    w, h, o = q.width, q.height, EDGE
    out = [f'(kicad_pcb (version {VERSION}) (generator "desiliconizer") (generator_version "1.0") (general (thickness 1.6) (legacy_teardrops no))',
           f'(paper "User" {_n(w + 2 * o)} {_n(h + 2 * o + 40)}) (title_block (title {_q(title)}) (comment 1 "Drawn by DeSiliconizer from a die photograph. Not built yet."))',
           f"(layers {LAYERS})", "(setup (pad_to_mask_clearance 0) (allow_soldermask_bridges_in_footprints yes))", '(net 0 "")']
    out += [f"(net {numbers[n]} {_q(names[n])})" for n in sorted(b.names)]
    out += [_footprint(p, numbers, names) for p in q.placed]
    for i, (x, y) in enumerate(q.screws):
        out.append(f'(footprint "DeSiliconizer:Hole_M3" (layer "F.Cu") {_uid("hole", i)} (at {_n(x + o)} {_n(y + o)}) (property "Reference" "H{i + 1}" (at 0 0) (layer "F.Fab") {_uid("hole", i, "ref")} {_font(0.8)}) '
                   f'(property "Value" "M3" (at 0 1) (layer "F.Fab") {_uid("hole", i, "value")} {_font(0.8)}) (attr exclude_from_pos_files exclude_from_bom) '
                   f'(pad "" np_thru_hole circle (at 0 0) (size {SCREW} {SCREW}) (drill {SCREW}) (layers "*.Cu" "*.Mask") {_uid("hole", i, "pad")}))')
    for i, (n, layer, x0, y0, x1, y1) in enumerate(q.tracks):
        out.append(f'(segment (start {_n(x0 + o)} {_n(y0 + o)}) (end {_n(x1 + o)} {_n(y1 + o)}) (width {TRACK}) (layer "{("F.Cu", "B.Cu")[layer]}") (net {numbers[n]}) {_uid("track", i)})')
    for i, (n, x, y) in enumerate(q.vias):
        out.append(f'(via (at {_n(x + o)} {_n(y + o)}) (size {VIA}) (drill {HOLE}) (layers "F.Cu" "B.Cu") (net {numbers[n]}) {_uid("via", i)})')
    for n, layer in ((b.gnd, "In1.Cu"), (b.vdd, "In2.Cu")):
        e = 0.5
        out.append(f'(zone (net {numbers[n]}) (net_name {_q(names[n])}) (layer "{layer}") {_uid("zone", layer)} (hatch edge 0.5) (connect_pads (clearance {CLEAR})) (min_thickness 0.2) (filled_areas_thickness no) '
                   f'(fill (thermal_gap 0.3) (thermal_bridge_width 0.4)) (polygon (pts (xy {_n(o + e)} {_n(o + e)}) (xy {_n(o + w - e)} {_n(o + e)}) (xy {_n(o + w - e)} {_n(o + h - e)}) (xy {_n(o + e)} {_n(o + h - e)}))))')
    corners = [(o, o), (o + w, o), (o + w, o + h), (o, o + h)]
    for i in range(4):
        out.append(_line("gr_line", "Edge.Cuts", corners[i], corners[(i + 1) % 4], 0.1, "edge", i))
    out.append(f'(gr_text {_q(title)} (at {_n(o + w / 2)} {_n(o + h - 4)}) (layer "F.SilkS") {_uid("title")} {_font(3, 0.4)})')
    for i, (s, size, x0, y0, x1, y1) in enumerate(q.signs):
        out.append(f'(gr_rect (start {_n(x0 + o)} {_n(y0 + o)}) (end {_n(x1 + o)} {_n(y1 + o)}) (stroke (width 0.2) (type solid)) (fill none) (layer "F.SilkS") {_uid("frame", i)})')
        out.append(f'(gr_text {_q(s.upper())} (at {_n(x0 + 0.9 + o)} {_n(y0 + SLOT[1] * GRID / 2 + o)}) (layer "F.SilkS") {_uid("sign", i)} {_font(size, size * 0.16, "left")})')
    for i, (s, x, y, size) in enumerate(labels):
        out.append(f'(gr_text {_q(s)} (at {_n(x + o)} {_n(y + o)}) (layer "B.SilkS") {_uid("label", i)} {_font(size, size * 0.14, "mirror")})')
    return "\n".join(out) + ")\n"


def picture(q, scale=10.0):
    """The drawing as an image: tracks of the upper side in red, of the lower side in blue, holes, pads and names."""
    import cv2
    import numpy as np
    at = lambda x, y: (int(round(x * scale)), int(round(y * scale)))                               # noqa: E731
    im = np.full((*at(q.height, q.width), 3), (28, 24, 20), np.uint8)
    for layer, colour in ((1, (200, 120, 50)), (0, (60, 70, 225))):
        for _, k, x0, y0, x1, y1 in q.tracks:
            if k == layer:
                cv2.line(im, at(x0, y0), at(x1, y1), colour, max(round(TRACK * scale), 1), cv2.LINE_AA)
    for _, x, y in q.vias:
        cv2.circle(im, at(x, y), round(VIA * scale / 2), (120, 190, 200), -1, cv2.LINE_AA)
    kinds = {"nmos": (110, 200, 120), "pmos": (200, 130, 225), "R": (200, 200, 200), "C": (110, 180, 235)}
    for p in q.placed:
        for _, _, x0, y0, x1, y1 in p.pads():
            cv2.rectangle(im, at(x0, y0), at(x1, y1), kinds.get(p.part.kind, (90, 215, 235)), -1)
        x0, y0, x1, y1 = p.box(*p.foot.body)
        cv2.rectangle(im, at(x0, y0), at(x1, y1), kinds.get(p.part.kind, (90, 215, 235)), 1)
    for name, size, x0, y0, x1, y1 in q.signs:
        cv2.rectangle(im, at(x0, y0), at(x1, y1), (235, 235, 235), max(round(0.2 * scale), 1))
        cv2.putText(im, name.upper(), at(x0 + 0.9, y0 + SLOT[1] * GRID / 2 + size / 2), cv2.FONT_HERSHEY_SIMPLEX, size * scale / 22, (255, 255, 255), max(round(size * scale / 9), 1), cv2.LINE_AA)
    return im


def lengths(b, file):
    """{net: mm of track} as drawn in a file of this board."""
    t = Path(file).read_text(encoding="utf-8")
    by_name = {s: n for n, s in _names(b).items()}
    name = {int(k): s for k, s in re.findall(r'^\s*\(net (\d+) "([^"]*)"\)', t, re.M)}
    out = defaultdict(float)
    for m in re.finditer(r'\(segment\s+\(start (\S+) (\S+)\)\s+\(end (\S+) (\S+)\)(.*?)\(net (?:(\d+)|"([^"]*)")\)', t, re.S):
        x0, y0, x1, y1 = map(float, m.groups()[:4])
        out[by_name.get(m[7] if m[7] is not None else name[int(m[6])])] += math.hypot(x1 - x0, y1 - y0)
    return dict(out)


def rules(name):
    """The KiCad project: the distances this board was drawn with."""
    return json.dumps({
        "board": {"design_settings": {"rules": {"min_clearance": CLEAR, "min_track_width": TRACK, "min_via_diameter": VIA, "min_through_hole_diameter": HOLE,
                                                "min_via_annular_width": 0.1, "min_hole_to_hole": 0.25, "min_hole_clearance": 0.2, "min_copper_edge_clearance": 0.3,
                                                "min_text_height": 0.5, "min_text_thickness": 0.08, "min_silk_clearance": 0.0},
                                      "rule_severities": {"lib_footprint_issues": "ignore", "lib_footprint_mismatch": "ignore"}}},
        "meta": {"filename": f"{name}.kicad_pro", "version": 1},
        "net_settings": {"classes": [{"name": "Default", "clearance": CLEAR, "track_width": TRACK, "via_diameter": VIA, "via_drill": HOLE,
                                      "microvia_diameter": 0.3, "microvia_drill": 0.1, "diff_pair_width": 0.2, "diff_pair_gap": 0.25, "wire_width": 6, "bus_width": 12, "line_style": 0,
                                      "pcb_color": "rgba(0, 0, 0, 0.000)", "schematic_color": "rgba(0, 0, 0, 0.000)"}], "meta": {"version": 3}},
        "pcbnew": {"page_layout_descr_file": ""}, "sheets": [], "text_variables": {}}, indent=2)


def parts_list(b, feet):
    """Everything to buy, as CSV."""
    groups = defaultdict(list)
    for p in b.parts:
        groups[p.kind, p.value, feet[p.ref].name].append(p.ref)
    f = io.StringIO()
    w = csv.writer(f, lineterminator="\n")
    w.writerow(["Quantity", "Value", "Package", "Kind", "References"])
    kinds = {"nmos": "NMOS transistor", "pmos": "PMOS transistor", "R": "resistor", "C": "capacitor", "D": "diode", "RV": "trimmer", "J": "connector"}
    for (kind, value, package), refs in sorted(groups.items(), key=lambda z: -len(z[1])):
        w.writerow([len(refs), value, package, kinds.get(kind, kind), " ".join(refs)])
    return f.getvalue()


def positions(q):
    f = io.StringIO()
    w = csv.writer(f, lineterminator="\n")
    w.writerow(["Ref", "Val", "Package", "PosX", "PosY", "Rot", "Side"])
    for p in q.placed:
        w.writerow([p.part.ref, p.part.value, p.foot.name, _n(p.x + EDGE), _n(-p.y - EDGE), -90 * p.turn % 360, "top"])
    return f.getvalue()


def check(file, *, timeout=900):
    """What KiCad says about the board: Counter of its findings, None without KiCad. Fills the supply layers in passing."""
    exe = shutil.which("kicad-cli")
    if exe is None:
        return None
    file = Path(file)
    report = file.with_name("drc.json")
    got = subprocess.run([exe, "pcb", "drc", "--refill-zones", "--save-board", "--severity-all", "--format", "json", "-o", str(report), str(file)],
                         capture_output=True, text=True, timeout=timeout)
    if not report.exists():
        raise RuntimeError(f"KiCad could not check the board: {(got.stderr or got.stdout)[-400:]}")
    d = json.loads(report.read_text())
    return Counter(v["type"] for v in d["violations"]) + Counter(v["type"] for v in d["unconnected_items"])
