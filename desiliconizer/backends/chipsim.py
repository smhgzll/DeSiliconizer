"""Files for ChipSim, the browser simulator of the visual6502 project, and a viewer that runs them.

``segdefs.js``, ``transdefs.js`` and ``nodenames.js`` follow the CMOS variant of the format that
chipsim-tools writes: no pull-up column in the segments, a last column "is PMOS" in the transistors,
y pointing up. ``chip.js`` holds what the format has no place for: evidence, open nets, recognised
blocks, the exact channel sizes. The viewer next to them is our own and needs no network.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage

from ..segmentation.metalgate import ND, PD
from ..verify import sound
from ..board import page as board_page
from . import backend, drawing, net_names, program, sheets, write_text
from .gds import layer_masks, polygons
from .layout import standard_layout

VIEWER = Path(__file__).with_name("chipsim_viewer")
METAL, DIFF, DIFF_GND, DIFF_VDD = 0, 1, 3, 4          # layer numbers of ChipSim
PHOTO_SCALE = 0.5


def numbering(d):
    """Net id to ChipSim id. Zero is no valid id there, so that net moves to the end; the rest keep theirs."""
    top = max((n.id for n in d.nets), default=0) + 1
    return {n.id: n.id or top for n in d.nets}


def _shapes(net_of_pixel):
    """(net, polygon) for every connected shape in an image of net ids; -1 is empty."""
    for k, box in enumerate(ndimage.find_objects(net_of_pixel + 1)):
        if box is None:
            continue
        y, x = max(box[0].start - 1, 0), max(box[1].start - 1, 0)
        part = net_of_pixel[y:box[0].stop + 1, x:box[1].stop + 1] == k
        for p in polygons(part):
            yield k, p + (x, y)


def segments(r):
    """(net, layer, polygon in pixels) for all metal and diffusion that belongs to a net."""
    d = r.design
    of_metal, of_tile = np.full(int(r.raw.metal_lbl.max()) + 1, -1, np.int32), np.full(len(r.seg.label), -1, np.int32)
    for n in d.nets:
        of_metal[n.metal] = n.id
        of_tile[n.tiles] = n.id
    of_metal[0] = -1
    out = [(k, METAL, p) for k, p in _shapes(of_metal[r.raw.metal_lbl])]
    diff = np.isin(r.seg.label, (ND, PD))
    of_tile[~diff] = -1
    of_tile[0] = -1
    im = of_tile[r.seg.tiles]
    for s in r.raw.sites:                              # diffusion goes on below a wire that only crosses it
        if s.kind in ("cross", "end", "cover") and of_tile[s.a] >= 0:
            x0, y0, x1, y1 = s.box
            im[max(y0 - 2, 0):y1 + 2, max(x0 - 2, 0):x1 + 2] = of_tile[s.a]
    layer = {d.gnd: DIFF_GND, d.vdd: DIFF_VDD}
    return out + [(k, layer.get(k, DIFF), p) for k, p in _shapes(im)]


def _flat(p, h):
    return ",".join(f"{int(round(x))},{int(round(h - y))}" for x, y in p)


def _notes(d):
    """Nets whose state in the simulation means little, by the reason."""
    kinds = dict(undriven_net="undriven", half_driven_net="half", drive_conflict="conflict", external_input="input")
    out = {v: [] for v in kinds.values()}
    for i in d.issues:
        if i.kind in kinds:
            out[kinds[i.kind]] += i.refs
    return out


def write_layout(r, nid, out):
    """The same die drawn with standard parts; the page draws and edits these. Returns the file and what was said about a ROM."""
    lay, said, note = standard_layout(r), program.load(r.project), None
    if said:
        try:
            program.place(r, lay, said)
        except ValueError as e:                            # another photo or another analysis: the page goes without the editor for the ROM
            said, note = None, f"program.json does not fit this analysis: {e}"
            lay = standard_layout(r)
    where = {t.id: i for i, t in enumerate(r.design.transistors)}
    g, num = lay.grid, lambda n: 0 if n is None else nid[n]                                       # noqa: E731
    rows = lambda v: "[\n" + ",\n".join(json.dumps(q, separators=(",", ":")) for q in v) + "\n]"      # noqa: E731
    body = dict(
        unit=round(g.unit, 5), origin=[round(v, 2) for v in g.origin], grid=bool(g.found), um=r.project.um_per_px,
        metal=[[num(q[0]), *q[1:]] for q in lay.metal], diff=[[num(q[0]), int(q[1]), *q[2:]] for q in lay.diff],
        contacts=[[num(q[0]), q[1], q[2], round(q[5], 2)] for q in lay.contacts],
        devices=[[[[*b[:4], int(b[4])] for b in f] for f in lay.channels[t.id]] for t in r.design.transistors],
        cells=[[where[c[0]], *c[1:7], nid[c[7]], c[8]] for c in lay.cells])
    mark = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()[:12]                # edits belong to one layout
    head = ("// The layout drawn anew with standard parts on the grid of the chip. Boxes are [x0, y0, x1, y1] in grid units, y down; pixel = origin + unit * x.\n"
            "// metal: [net, box]; diff: [net, is n-type, box]; contacts: [net, x, y, confidence]; devices: for every transistor its parts, each a list of\n"
            "// [box, does the current run upright]; cells: places of a mask ROM [transistor, part, x, y, side of its line, x of the line, x of the other wire, net of the line, bit].\n")
    text = head + f'var layout = {{"id":"{mark}"' + "".join(f',\n"{k}":{rows(v) if isinstance(v, list) and k != "origin" else json.dumps(v)}' for k, v in body.items()) + "}"
    files = [write_text(out / "layout.js", text)]
    if said:
        said = {k: v for k, v in said.items() if k != "roms"} | {"address": [nid[q] for q in program.address(r, said)]}
    files.append(write_text(out / "program.js", "// What the places of the mask ROM mean: measured on the extracted transistors, with positions given by hand.\nvar program = " + json.dumps(said, separators=(",", ":"))))
    return files, note


def write_sheets(ctx, nid, out):
    """The block diagram and the schematic for the page, drawn once here and coloured there."""
    d, dr, about = ctx.design, ctx.drawing, ctx.about or {}
    inner = {n: -1 - i for i, n in enumerate(sorted(dr.elements.inner))}            # wires inside a register have no net on the die
    num = lambda n: inner[n] if n in inner else nid[n]                                            # noqa: E731
    where = {t.id: i for i, t in enumerate(d.transistors)}
    items, page = dr.elements.items, dr.sheet_of()
    drives, reads = {}, {}
    for e in items:
        for p in e.pins:
            (drives if p.side == "r" else reads).setdefault(p.net, set()).add(e.block)
        if e.kind == "MOS":
            for t in e.transistors:
                reads.setdefault(d.transistors[where[t]].gate, set()).add(e.block)
    between = lambda a, b: sorted(num(n) for n in drives if n not in (d.gnd, d.vdd) and a in drives[n] and b in reads.get(n, ()))      # noqa: E731
    places, shapes, elements = {}, {}, []
    for s in dr.sheets:
        for p in s.parts:
            q = places.get(p.element)
            b = [p.x, p.y, p.x + p.symbol.w, p.y + p.symbol.h]
            places[p.element] = b if q is None else [min(q[0], b[0]), min(q[1], b[1]), max(q[2], b[2]), max(q[3], b[3])]
            if p.transistor is None and p.symbol.name not in shapes:
                shapes[p.symbol.name] = dict(w=p.symbol.w, h=p.symbol.h, pins=[[q[1], q[2]] for q in p.symbol.pins], svg=drawing.symbol(p.symbol, 0, 0))
    of = {p.element: p.symbol.name for s in dr.sheets for p in s.parts if p.transistor is None}
    for e in items:
        elements.append(dict(kind=e.kind, words=e.words, pins=[[p.name, num(p.net), p.side, int(p.inv)] for p in e.pins], shape=[list(q) if isinstance(q, tuple) else q for q in e.shape] if e.kind in ("MUX", "SOP") else [],
                             conf=round(e.conf, 2), note=e.note, page=page[e.id], symbol=of.get(e.id), at=places[e.id], box=[int(v) for v in e.box] if e.box else None,
                             devices=[where[t] for t in e.transistors], part=e.part_of))
    blocks = []
    for b in dr.blocks:
        mine = [e for e in items if e.block == b["id"]]
        out_nets = sorted({p.net for e in mine for p in e.pins if p.side == "r"} - {d.gnd, d.vdd})
        regs = [p.net for e in sheets.chain([e for e in mine if e.kind in ("DFF", "TFF")], mine) for p in e.pins[-1:]]
        lamps = {"bits": [num(n) for n in regs[:9]], "note": [num(n) for n in regs[:9]], "code": sorted({n for a in about.get("arrows", ()) if a["from"] == b["id"] for n in between(b["id"], a["to"])}),
                 "wave": [num(n) for n in out_nets if not dr.names[n].startswith("n")]}.get(b.get("show"), [])
        blocks.append({k: b.get(k, "") for k in ("id", "name", "sub", "at", "state", "role", "more", "show")} | dict(
            lamps=lamps, nets=[num(n) for n in out_nets], symbols=len(mine), transistors=sum(len(e.transistors) for e in mine if e.part_of is None),
            boxes=b.get("boxes") or [[int(f(e.box[i] for e in mine if e.box)) for i, f in enumerate((min, min, max, max))]] if any(e.box for e in mine) else []))
    body = dict(given=dr.given, about=about.get("about", ""), size=about.get("size"), box=about.get("box"), blocks=blocks,
                arrows=[a | dict(nets=between(a["from"], a["to"]) if a["to"] else []) for a in about.get("arrows", ())],
                signals={dr.names[n]: q["text"] for q in about.get("signals", ()) for n in dr.names if dr.names[n] == q["name"]},
                names={num(n): t for n, t in dr.names.items() if t != f"n{n}" or n in inner}, shapes=shapes,
                pages=[dict(id=s.id, name=s.name, note=s.note, w=s.w * drawing.U, h=s.h * drawing.U, svg=drawing.sheet_body(s, dr, num)) for s in dr.sheets],
                hidden={where[t]: why for t, why in dr.elements.hidden.items()})
    text = "".join(f',\n"{k}":{json.dumps(v, separators=(",", ":"))}' for k, v in body.items())
    rows = ",\n".join(json.dumps(e, separators=(",", ":")) for e in elements)
    return [write_text(out / "sheets.js", "// The circuit as symbols on sheets. What stands in blocks, arrows and signals was written by hand if \"given\" is true; the rest follows from the transistors.\n"
                       f'var sheets = {{"elements":[\n{rows}\n]{text}}}')]


def write_program(d, project, out):
    """The page itself and what it needs to make sound. Needs no analysis, so ``view`` can renew it."""
    try:
        s = sound.named(d, project.clock or {}) if project else None
    except ValueError:
        s = None                                           # nothing to listen to
    if s:
        nid = numbering(d)
        s |= dict(clock=nid[s["clock"]], pulse=None if s["pulse"] is None else nid[s["pulse"]], outputs=[nid[q] for q in s["outputs"][:2]])
    files = [write_text(out / "sound.js", "// Clock, power-on pulse and output pads as named in the project. The frequency is given by hand.\nvar sound = " + json.dumps(s)), board_page.keep(d, out)]
    return files + [Path(shutil.copy(f, out / f.name)) for f in sorted(VIEWER.iterdir()) if f.suffix in (".html", ".js")]


@backend("chipsim", "ChipSim files and a page that runs the transistors in the browser")
def write(ctx, folder):
    d, r = ctx.design, ctx.result
    if r is None:
        return []
    out, nid, names = Path(folder) / "chipsim", numbering(d), net_names(d)
    out.mkdir(parents=True, exist_ok=True)
    h, w = r.features.shape[:2]
    segs = segments(r)
    rails = {d.vdd, d.gnd}
    line = lambda n, k, p: f"[{nid[n]},{k},{_flat(p, h)}]"                                      # noqa: E731
    head = f"// {d.name}: written by DeSiliconizer. Read from a photograph; open and doubtful nets are listed in chip.js.\n"
    files = [write_text(out / "segdefs.js", head + "// [net, layer, x, y, ...]  0 metal, 1 diffusion, 3 at ground, 4 at power. Metal of the rails is in chip.js.\nvar segdefs = [\n"
                        + ",\n".join(line(*s) for s in segs if s[1] != METAL or s[0] not in rails) + "\n]")]
    rows = []
    for t in d.transistors:
        x0, y0, x1, y1 = map(int, t.bbox)
        area = sum((b[2] - b[0]) * (b[3] - b[1]) for b in t.parts)
        rows.append(f"['t{t.id}',{nid[t.gate]},{nid[t.source]},{nid[t.drain]},[{x0},{x1},{h - y1},{h - y0}],"
                    f"[{round(t.w)},{round(t.w)},{round(t.l)},{len(t.parts)},{int(area)}],{'true' if t.type == 'pmos' else 'false'}]")
    files.append(write_text(out / "transdefs.js", head + "// [name, gate, c1, c2, [xmin, xmax, ymin, ymax], [width1, width2, length, segments, area], is PMOS]\nvar transdefs = [\n"
                            + ",\n".join(rows) + "\n]"))
    label = {"gnd": nid[d.gnd], "vcc": nid[d.vdd], "vdd": nid[d.vdd]}
    blocks = []
    for b in d.blocks:
        if b.type in ("dff", "latch") and "q" in b.members:
            blocks.append(dict(type=b.type, name=b.name, box=list(map(int, b.bbox)), conf=b.ev.conf, clock=nid.get(b.members.get("clock")), bits=[nid[b.members["q"]]]))
        elif "bits" in b.members:
            blocks.append(dict(type=b.type, name=b.name, box=list(map(int, b.bbox)), conf=b.ev.conf, clock=nid.get(b.members.get("clock")), bits=[nid[q] for q in b.members["bits"]]))
            label.update({f"{b.name}_{k}": nid[q] for k, q in enumerate(b.members["bits"])})
            if b.members.get("clock") in nid:
                label[f"{b.name}_clk"] = nid[b.members["clock"]]
        else:
            blocks.append(dict(type=b.type, name=b.name, box=list(map(int, b.bbox)), conf=b.ev.conf, clock=None, bits=[]))
    for n in d.nets:
        if n.id not in rails and names[n.id] != f"n{n.id}":
            label.setdefault(names[n.id], nid[n.id])
    files.append(write_text(out / "nodenames.js", head + "// Names of blocks are an interpretation of the circuit, not something seen on the die.\nvar nodenames = "
                            + json.dumps(label, indent=1)))
    photo = None
    if getattr(r.features, "bgr", None) is not None:
        photo = dict(file="die.jpg", scale=PHOTO_SCALE)
        cv2.imwrite(str(out / "die.jpg"), cv2.resize(r.features.bgr, None, fx=PHOTO_SCALE, fy=PHOTO_SCALE, interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 82])
        files.append(out / "die.jpg")
    small = cv2.resize(layer_masks(r)["pwell"].astype(np.uint8), (w // 4, h // 4), interpolation=cv2.INTER_NEAREST)
    well = [_flat(p * 4.0, h) for p in polygons(small)]
    chip = dict(name=d.name, width=w, height=h, vdd=nid[d.vdd], gnd=nid[d.gnd], nets=len(d.nets), photo=photo, blocks=blocks,
                notes={k: sorted({nid[q] for q in v}) for k, v in _notes(d).items()},
                devices=[[float(t.w), float(t.l), t.ev.source, t.ev.conf, t.ev.note, [[int(b[0]), int(b[1]), int(b[2]), int(b[3])] for b in t.parts]] for t in d.transistors])
    body = json.dumps(chip, separators=(",", ":"))[:-1]
    files.append(write_text(out / "chip.js", head + f"// Boxes of devices and blocks are in image pixels, y down. devices: [w, l, evidence, confidence, note, boxes]\nvar chip = {body},"
                            + '"rails":[\n' + ",\n".join(line(*s) for s in segs if s[1] == METAL and s[0] in rails) + '\n],"well":[' + ",".join(f"[{q}]" for q in well) + "]}"))
    more, note = write_layout(r, nid, out)
    if note:
        print(note, file=sys.stderr)
    return files + more + write_sheets(ctx, nid, out) + write_program(d, r.project, out)
