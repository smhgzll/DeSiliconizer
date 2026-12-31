"""The full run: image to nets to logic. Every stage reports progress and can be cancelled."""
from __future__ import annotations

import copy
import re
import time
from dataclasses import dataclass, field

import cv2
import numpy as np

from . import __version__, technology
from .extract.between import complete_slits
from .extract.bridged import mend
from .extract.buried import buried, driverless
from .extract.connect import build
from .extract.consensus import as_in_copies
from .extract.drivers import add_gates, lone_passages, other_channels, pass_below, swapped_drains, tied_options, turned_halves
from .extract.eaten import complete_eaten
from .extract.metalgate import Raw, extract
from .extract.faint import common_strips, follow, other_half
from .extract.polarity import settle
from .extract.supply import led_to, reread
from .extract.reconsider import reconsider
from .extract.recurring import odd_ones
from .extract.underpass import underpasses
from .imaging.enhance import brighten, denoise, flatten_illumination
from .imaging.features import Features, compute_features, take_metal, wire_width
from .ir.model import Design
from .project import Project
from .recon.blocks import find_blocks
from .recon.logic import Logic, recognise
from .ir.model import Issue
from .segmentation.classes import ND, PD
from .segmentation.colours import learned_metal
from .segmentation.unaided import bare_silicon, colour_gain, stretched
from .segmentation.boxes import below_contacts
from .segmentation.halves import part_halves
from .segmentation.metalgate import doubtful_blocks, doubtful_devices, note_devices, Segmentation, active_area, segment, tile_at, unparted
from .segmentation.wells import two_coloured
from .segmentation.repair import bridge_seen, cracks, dark_gaps, drawn_gap, end_to_end, one_wire, outlined_gaps, Repair, repair_metal, slivers, stepped, too_near


class Cancelled(Exception):
    pass


@dataclass
class Result:
    project: Project
    tech: dict
    features: Features
    seg: Segmentation
    raw: Raw
    design: Design
    logic: Logic
    repair_mask: np.ndarray
    timings: dict = field(default_factory=dict)


def _section(tech, project, name):
    two = tech.get("second_photo", {}).get(name, {}) if "metal" in project.images else {}
    if tech.get("few_colours"):                              # set by _features
        two = {**two, **tech.get("two_colours", {}).get(name, {})}
    d = {**tech.get(name, {}), **two, **project.options.get(name, {})}
    return d


def _load(project, tech, role, note):
    p = project.image_path(role)
    im = cv2.imread(str(p), cv2.IMREAD_COLOR)
    if im is None:
        raise FileNotFoundError(f"cannot read image {p}")
    note(f"{role}: {im.shape[1]} x {im.shape[0]} px")
    pre = _section(tech, project, "preprocess")
    # Without samples lightness is measured against the silicon later on; a stretched picture has lost what was brighter than white.
    if pre.get("brighten", True) and (not tech.get("unaided") or "brighten" in project.options.get("preprocess", {})):
        light = brighten(im)
        if light is not im:
            note(f"{role}: dark photograph, brightened until its metal is white")
            im = light
    if pre.get("flatten"):
        im = flatten_illumination(im)
    if pre.get("denoise"):
        im = denoise(im, pre["denoise"])
    return im


SILICON_LIGHT = 126.0       # lightness of the bare silicon that the limits for outlines hold for


def silicon_light(lab, boxes):
    return max(float(np.median([np.median(lab[y0:y1, x0:x1, 0]) for x0, y0, x1, y1 in boxes])), 1.0)


def calibration(project):
    s = [(*map(int, q["box"]), q["cls"]) for q in project.annotations.seeds]
    missing = {"NF", "PF", "PD", "ND"} - {q[4] for q in s}
    if s and missing:
        raise ValueError("colour calibration is incomplete: mark at least one example of "
                         + ", ".join(sorted(missing)) + " (GUI: Annotate > Colour sample)")
    return s


def _features(project, tech, note, seeds):
    learned = tech["learned"] = _section(tech, project, "segment").get("colours") == "learned" or not seeds
    tech["unaided"] = not seeds
    top = _load(project, tech, "top", note)
    lab = cv2.cvtColor(top, cv2.COLOR_BGR2LAB)
    tech["few_colours"] = "metal" not in project.images and (learned or two_coloured(lab, seeds))
    boxes = [q[:4] for q in seeds] or bare_silicon(lab)
    if not seeds:
        note("no colour samples given: metal is told by its lightness, p and n silicon by how the surfaces lie to each other")
    elif learned:
        note(f"{len(seeds)} samples tell p from n silicon; the wells are searched for by what lies in them")
    elif tech["few_colours"]:
        note("only p and n silicon differ in colour here: the wells are searched for by what lies in them")
    opts = _section(tech, project, "features")
    metal, like = learned_metal(lab, boxes) if learned else (None, None)
    if learned:                                              # how dark a line is only means something against the silicon beside it
        gain = SILICON_LIGHT / silicon_light(lab, boxes)
        if abs(gain - 1) > (0.1 if seeds else 0.01):         # samples carry their own limits
            note(f"silicon is {'brighter' if gain < 1 else 'darker'} here than on the photographs known so far: lightness times {gain:.2f}")
            top = cv2.convertScaleAbs(top, alpha=gain)
    f = compute_features(top, given=metal, **opts)
    f.like, f.silicon = like, boxes
    if not seeds:
        vivid = colour_gain(f.lab, metal)
        if vivid != 1:
            note(f"colours of the silicon times {vivid:.1f}, to the spread that the distances between colours are meant for")
            f.lab = stretched(top, f.lab, metal, vivid)
    for role in ("active", "metal"):
        if role not in project.images:
            continue
        from .imaging.register import register, warp
        im = _load(project, tech, role, note)
        al = register(top, im)
        note(f"{role}: aligned with {al.inliers} matches, {al.rms_px:.1f} px rms{'' if al.ok else ' - ' + al.note}")
        if not al.ok:
            raise ValueError(f"cannot align image '{role}' to the reference: {al.note}")
        g = compute_features(warp(im, al, top.shape), **opts)
        if role == "active":                       # metal stripped: true colours and outlines
            f.lab, f.ridge = g.lab, g.ridge
        else:
            f = take_metal(f, g)
    if f.balls:
        note(f"{len(f.balls)} bond balls count as metal: " + ", ".join(f"({x}, {y})" for x, y, _ in f.balls))
    return f


def scale_problem(tech, metal):
    """A sentence if the image is too coarse or too fine for the technology's pixel values, or None."""
    q, w = tech.get("scale"), wire_width(metal)
    if not q or not w or q["tested"][0] <= w <= q["tested"][1]:
        return None
    return (f"wires are about {w} px wide here, the technology expects {q['wire_px']}: results will be poor; "
            f"create the project again with --resize {q['wire_px'] / w:.2f}")


def signs_of_misreading(transistors, opened, metal, *, by_drawing=False, uneven=3, least=20, few=0.02):
    """[(kind, text)]: what cannot be right about a CMOS die as a whole, however sure the single findings look."""
    out = []
    if by_drawing:
        out.append(("types_by_drawing", "p and n silicon look alike on this photograph. Which transistors are NMOS was inferred from how they are drawn: "
                    "in rows, in pairs that face each other, the wider ones PMOS. No colour confirms it"))
    n, p = (sum(t.type == q for t in transistors) for q in ("nmos", "pmos"))
    if n + p >= least and max(n, p) > uneven * min(n, p):
        out.append(("uneven_types", f"{n} NMOS and {p} PMOS transistors: a CMOS circuit has about as many of both. The wells were "
                    "probably not found, so do not trust this result; name a few regions, or give colour samples"))
    if opened is not None and metal.any() and (opened[metal > 0] < -0.2).mean() < few:
        out.append(("oxide_not_seen", "hardly any metal here lies over an opening of the oxide, where all gates and contacts are: this "
                    "photograph does not show the oxide in the way that is needed; give colour samples"))
    return out


def _manual_metal(project, metal):
    for q in project.annotations.metal:
        x0, y0, x1, y1 = map(int, q["box"])
        metal[y0:y1, x0:x1] = 1 if q["op"] == "add" else 0


def _manual_outlines(project, f, strength=60):
    """Edges of the silicon that a person has seen, drawn as strongly as the plainest ones of the photograph."""
    for q in project.annotations.outlines:
        x0, y0, x1, y1 = map(int, q["line"])
        for m in (f.ridge, f.marks):
            if m is not None:
                line = cv2.line(np.zeros(m.shape[:2], np.uint8), (x0, y0), (x1, y1), 1, 2) > 0
                m[line] = np.maximum(m[line], strength)


def _manual_sites(project, raw):
    for q in project.annotations.sites:
        for s in raw.sites:
            if s.kind in ("gate", "cross") and s.box[0] <= q["x"] <= s.box[2] and s.box[1] <= q["y"] <= s.box[3]:
                s.kind, s.conf, s.why = q["kind"], 0.999, "set by user"


def _name_nets(project, raw, d):
    taken = {n.name for n in d.nets}
    of = {m: n for n in d.nets for m in n.metal}
    for q in project.annotations.nets:
        n = of.get(int(raw.metal_lbl[int(q["y"]), int(q["x"])]))
        name = re.sub(r"\W+", "_", q["name"]).strip("_") or None
        if n is None or name is None or n.kind != "signal":
            continue
        name = f"n_{name}" if name[0].isdigit() else name
        while name in taken and n.name != name:
            name += "_"
        taken.add(name)
        n.name = name


def one_way(d):
    """Regions of the nets that are driven one way only, or not at all; and what the missing halves have to look like.

    The second list has (class of the missing strip, regions of the net, metal of the gate) per net with one half,
    the third has the ids of these nets. ``d`` need not have been through the recognition of logic, and is not changed.
    """
    trial = copy.deepcopy(d)
    kinds, net, half = recognise(trial).kinds, {n.id: n for n in d.nets}, []
    for n, k in kinds.items():
        if k in ("pullup", "pulldown") and n in net:
            have, miss = ("pmos", ND) if k == "pullup" else ("nmos", PD)
            gates = {t.gate for t in d.transistors if t.type == have and n in (t.source, t.drain)} - {d.vdd, d.gnd}
            half.append((miss, set(net[n].tiles), {m for g in gates for m in net[g].metal}))
    nets = {n for i in trial.issues if i.kind in ("half_driven_net", "undriven_net") for n in i.refs[:1]}
    return {t for n in d.nets if n.id in nets for t in n.tiles}, half, {n for n, k in kinds.items() if k in ("pullup", "pulldown")}


def run(project: Project, progress=None, cancelled=None) -> Result:
    """Analyse the project's images. ``progress(fraction, stage, text)`` is called often."""
    say = progress or (lambda *_: None)
    tech = technology.load(project.technology)
    if tech["extractor"] != "metalgate":
        raise ValueError(f"no extractor called {tech['extractor']!r}")
    times, state = {}, dict(t=time.perf_counter(), at=0.0, name="start")

    def stage(name, at):
        if cancelled and cancelled():
            raise Cancelled
        now = time.perf_counter()
        times[state["name"]] = round(now - state["t"], 2)
        state.update(t=now, at=at, name=name)
        say(at, name, "")

    def note(text):
        say(state["at"], state["name"], text)

    stage("load and preprocess", 0.02)
    seeds = calibration(project)
    f = _features(project, tech, note, seeds)
    _manual_outlines(project, f)
    roi = tuple(project.roi) if project.roi else active_area(f)
    scale = scale_problem(tech, f.metal)
    if scale:
        note(f"warning: {scale}")

    stage("repair damaged metal", 0.3)
    rp = _section(tech, project, "repair")
    mask, repairs = np.zeros_like(f.metal), []
    if rp.pop("enabled", True):
        seen = bridge_seen(f.metal, (f.cdist == 0).astype(np.uint8), f.lab2[..., 0]) if f.cdist is not None else []
        f.metal, mask, repairs = repair_metal(f.metal, f.ridge, f.lab[..., 0], roi=roi, seen=seen, **rp)
        if f.cdist is not None:                              # only a clean photo shows how close pieces are drawn
            more = cracks(f.metal)
            for q in more:
                a, b, c, d = q.box
                mask[b:d, a:c] |= 1 - f.metal[b:d, a:c]
                f.metal[b:d, a:c] = 1
            repairs = [*repairs, *more]
        note(f"{len(repairs)} breaks bridged")
    if tech["few_colours"]:                                   # sharp enough to show how close wires are drawn
        least = drawn_gap(f.metal)
        more = []
        if least:
            f.metal[slivers(f.metal)] = 0
            steps = stepped(f.metal, f.like, least - 2) if f.like is not None else []
            for q in steps:
                a, b, c, d = q.box
                mask[b:d, a:c] |= 1 - f.metal[b:d, a:c]
                f.metal[b:d, a:c] = 1
            repairs = [*repairs, *steps]
            if steps:
                note(f"{len(steps)} dark lines across wires bridged: a wire looks like that where it climbs a step")
            climbs = one_wire(f.metal, f.like, least - 2) if f.like is not None else []
            for q, at in climbs:
                mask[at], f.metal[at] = 1, 1
            repairs = [*repairs, *(q for q, _ in climbs)]
            if climbs:
                note(f"{len(climbs)} more where less than a drawn gap is dark between two pieces of metal")
            for q, at in too_near(f.metal, least // 2):
                mask[at], f.metal[at] = 1, 1
                more.append(q)
            for q in end_to_end(f.metal, least - 2):
                a, b, c, d = q.box
                mask[b:d, a:c] |= 1 - f.metal[b:d, a:c]
                f.metal[b:d, a:c] = 1
                more.append(q)
        repairs = [*repairs, *more]
        if more:
            note(f"{len(more)} cracks closed that are narrower than any gap between two wires here ({least} px)")
        hidden = []
        while found := outlined_gaps(f.metal, f.lab[..., 0] * np.float32(100 / 255)) if len(hidden) < 1000 else []:
            for q in found:
                a, b, c, d = q.box
                mask[b:d, a:c] |= 1 - f.metal[b:d, a:c]
                f.metal[b:d, a:c] = 1
            hidden += found
        repairs = [*repairs, *hidden]
        if hidden:
            note(f"{len(hidden)} breaks below dirt bridged, where both edge lines of the wire go on")
        darkest = min(float(np.median(f.lab[b:d, a:c, 0])) for a, b, c, d in f.silicon) if tech["learned"] else None
        dark = dark_gaps(f.metal, f.lab[..., 0], silicon=darkest, near=min(22, least - 1) if least else 22)
        for q, at in dark:
            mask[at], f.metal[at] = 1, 1
        repairs = [*repairs, *(q for q, _ in dark)]
        if dark:
            note(f"{len(dark)} gaps closed where a wire ends at dirt and no silicon is seen before the next one")
    _manual_metal(project, f.metal)
    f.dist = cv2.distanceTransform(1 - f.metal, cv2.DIST_L2, 5)

    stage("segment diffusion and well", 0.45)
    an = project.annotations
    how = _section(tech, project, "segment")
    if tech["learned"]:
        how["colours"] = "learned"
    seg = segment(f, seeds, roi=roi, overrides=[(q["x"], q["y"], q["cls"]) for q in an.tiles], **how)
    note(f"{len(seg.stats) - 1} regions")

    stage("find transistors and contacts", 0.75)
    named = {tile_at(seg.tiles, q["x"], q["y"]) for q in an.tiles}
    below = [q for q in underpasses(seg, f.marks if seg.contacts is not None else None) if q[0] not in named]
    if below:
        seg = seg.with_classes([t for t, _, _ in below], [PD] * len(below), for_good=True)
        note(f"{len(below)} strips of p silicon carry a net below wires")
    whole = unparted(seg, f.metal, f.ridge, f.marks) if seg.contacts is not None else []
    if whole:
        note(f"{len(whole)} regions read like the strip or field beside them: no line lies between")
        seg = seg.with_classes([t for t, _, _ in whole], [c for _, c, _ in whole], for_good=True)
    read = lambda s: extract(f, s, names=project.annotations.nets, **_section(tech, project, "extract"))     # noqa: E731
    seg, raw, settled = settle(seg, read, f.metal)
    doubtful = doubtful_blocks(seg)
    if settled or doubtful:
        note(f"{len(settled) + len(doubtful)} blocks of doubtful polarity, {len(settled)} settled by what their metal does")
    seg, raw, changed = reconsider(seg, raw, read, f.metal,
                                   joined=[(t, o) for t, _, o in whole])
    if changed:
        note(f"{len(changed)} places read the other way: transistors come to life there")
    seg, rows = common_strips(seg, f.metal, raw.metal_lbl, raw.supplies, f.ridge, f.marks)
    seg, copied = as_in_copies(seg, f.metal, f=f) if f.marks is not None else (seg, [])
    seg, slits = complete_slits(seg, f.metal, f.ridge, f.marks) if f.marks is not None else (seg, [])
    seg, boxed = below_contacts(seg, f.metal, f.ridge, f.marks, raw.supplies, lab=f.lab) if f.marks is not None else (seg, [])
    seg, parted = part_halves(seg, f.metal, f.ridge, f.marks) if f.marks is not None else (seg, [])
    seg, relaxed = seg.relaxed() if f.marks is not None else (seg, [])
    seg, mended = mend(seg, f.metal, f.marks, f.ridge) if f.marks is not None else (seg, [])
    seg, eaten = complete_eaten(seg, f.metal, f.marks) if f.marks is not None else (seg, [])
    corrected = []
    if raw.strips:
        seg = seg.with_classes([t for t, _, _ in raw.strips], [c for _, c, _ in raw.strips], for_good=True)
        corrected = list(raw.strips)
    if eaten:
        note(f"{len(eaten)} strips completed of which dirt had left only a part")
    if relaxed:
        note(f"{len(relaxed)} regions read anew after the regions around them were corrected")
    if mended:
        note(f"{len(mended)} breaks in strips closed: neither photo shows a line there")
    if parted:
        note(f"{len(parted)} regions parted along a faint line that goes on as the edge of a strip")
    if boxed:
        note(f"{len(boxed)} regions read as field have a contact of a signal wire: taken as diffusion")
    if slits:
        note(f"{len(slits)} strips completed in slits between two wires")
    if copied:
        note(f"{len(copied)} hidden places completed as in the copies of their cell")
    if rows:
        note(f"{len(rows)} rows of transistors show the strip behind them")
    if rows or copied or slits or boxed or parted or relaxed or mended or eaten or corrected:
        raw = read(seg)
    if corrected and raw.strips:                             # what is right now can tell about its neighbours
        corrected += raw.strips
        seg = seg.with_classes([t for t, _, _ in raw.strips], [c for _, c, _ in raw.strips], for_good=True)
        raw = read(seg)
    if corrected:
        n = sum(c in (PD, ND) for _, c, _ in corrected)
        note(f"{n} regions read as field are strips and {len(corrected) - n} read as strips are field: "
             "the lines across the wires and the tails of the gates beside them tell")
    _manual_sites(project, raw)

    stage("connect nets", 0.87)
    connect = lambda s, r: build(f, s, r, project.name, repairs=repairs,                       # noqa: E731
                                 overrides={"contacts": {(q["x"], q["y"]): q["present"] for q in an.contacts}}, **_section(tech, project, "connect"))
    d = connect(seg, raw)
    for _ in range(3 if seg.skin is not None and seg.opened is None and raw.supplies else 0):
        more = led_to(d, raw)
        before = sum(q.kind == "gate" for q in raw.sites)
        raw.sites = reread(raw.sites, more, [], seg.label, raw.metal_lbl, f.metal, f.ridge)
        plain = before - sum(q.kind == "gate" for q in raw.sites)
        if not plain:
            break
        note(f"{plain} places below lines that contacts connect to a supply read as crossings")
        d = connect(seg, raw)
    needy, half, halves = one_way(d) if f.marks is not None else ((), (), ())
    seg, faint = follow(seg, f.metal, f.ridge, f.marks, needy)
    seg, sources = other_half(seg, f.metal, raw.metal_lbl, f.ridge, f.marks, half)
    faint += sources
    turned = turned_halves(d, seg, raw.metal_lbl, halves) if f.marks is not None else []
    drains = swapped_drains(d, seg, raw.metal_lbl, halves) if f.marks is not None else []
    below_wires, tied, paired = (lone_passages(d), tied_options(d), other_channels(d, raw.sites)) if f.marks is not None else ([], [], [])
    if turned:
        note(f"{len(turned)} missing halves of drivers found in regions read with p and n exchanged")
        for _, tiles, classes, _, _ in turned:
            seg = seg.with_classes(tiles, classes, for_good=True)
    if drains:
        note(f"{len(drains)} missing drains of drivers found in regions read as field")
        for _, tiles, classes, _ in drains:
            seg = seg.with_classes(tiles, classes, for_good=True)
    if faint:
        note(f"{len(faint)} strips followed into places with faint outlines")
    odd = odd_ones(seg, f.metal) if f.marks is not None else []
    if odd:
        note(f"{len(odd)} regions read as in the copies of their cell")
        seg = seg.with_classes([t for t, _, _ in odd], [c for _, c, _ in odd], for_good=True)
    deep = buried(seg, *driverless(d)) if f.marks is not None else []
    if deep:
        note(f"{len(deep)} buried strips followed to the contact of another wire")
        for _, tiles, classes, _, _ in deep:
            seg = seg.with_classes(tiles, classes, for_good=True)
    again = []
    if turned or drains or odd or deep:                      # their neighbours may follow, and complete a row of strips
        seg, again = seg.relaxed()
        relaxed += again
    if again:
        note(f"{len(again)} more regions read anew after the regions around them were corrected")
        seg, late = common_strips(seg, f.metal, raw.metal_lbl, raw.supplies, f.ridge, f.marks)
        rows += late
    if faint or turned or drains or below_wires or tied or paired or odd or deep:
        raw = read(seg)
        add_gates(raw, [q[3] for q in turned])
        if pass_below(raw, below_wires):
            note(f"{len(below_wires)} gates read as crossings: nothing else would drive their nets")
        raw.tied, raw.paired = tied, paired
        _manual_sites(project, raw)
        d = connect(seg, raw)
    _name_nets(project, raw, d)
    doubtful_devices(seg, d.transistors)
    for box, tiles, _, text in settled:
        note_devices(seg, d.transistors, tiles, "polarity of this block is inferred")
        d.issues.append(Issue("inferred_polarity", text, box))
    for box, tiles, text in changed:
        note_devices(seg, d.transistors, tiles, "the class of a region here is inferred")
        d.issues.append(Issue("inferred_polarity", text, box))
    for box, tiles, _, _, text in turned:
        note_devices(seg, d.transistors, tiles, "the polarity of a region here is inferred")
        d.issues.append(Issue("inferred_polarity", text, box))
    for box, tiles, _, _, text in deep:
        note_devices(seg, d.transistors, tiles, "the class of a region here is inferred")
        d.issues.append(Issue("inferred_polarity", text, box))
    for box, tiles, _, text in drains:
        note_devices(seg, d.transistors, tiles, "the class of a region here is inferred")
        d.issues.append(Issue("inferred_polarity", text, box))
    for t, _, like in odd:
        x, y, w, h = (int(v) for v in seg.stats[t, :4])
        note_devices(seg, d.transistors, [t], "the class of a region here is taken from the copies of its cell")
        d.issues.append(Issue("inferred_copy", f"read differently from the same region in {len(like)} copies of the cell; taken as there", (x, y, x + w, y + h)))
    for box, tiles, text in copied:
        note_devices(seg, d.transistors, tiles, "a region here is completed from the copies of its cell")
        d.issues.append(Issue("inferred_copy", text, box))
    for box, tiles, text in slits:
        note_devices(seg, d.transistors, tiles, "a region here is completed between two wires")
        d.issues.append(Issue("inferred_strip", text, box))
    for box, tiles, text in boxed:
        note_devices(seg, d.transistors, tiles, "a region here is inferred from the contact in it")
        d.issues.append(Issue("inferred_region", text, box))
    for box, tiles, text in parted:
        note_devices(seg, d.transistors, tiles, "the edge of a region here is a faint line")
        d.issues.append(Issue("inferred_region", text, box))
    for box, tiles, text in eaten:
        note_devices(seg, d.transistors, tiles, "a region here is completed: dirt had left only a part")
        d.issues.append(Issue("inferred_strip", text, box))
    for m, _, (x, y), text in tied:
        d.issues.append(Issue("inferred_tie", text, (x - 20, y - 20, x + 20, y + 20)))
    for _, _, _, (x, y), text in raw.hooks:
        d.issues.append(Issue("inferred_tie", text, (x - 20, y - 20, x + 20, y + 20)))
    for _, _, (x, y), text in paired:
        d.issues.append(Issue("inferred_contact", text, (x - 20, y - 20, x + 20, y + 20)))
    for box in below_wires:
        d.issues.append(Issue("inferred_underpass", "read as a strip that passes below a wire: a transistor here would be the only one on both its nets", box))
    for box, tiles, text in [*rows, *faint]:
        note_devices(seg, d.transistors, tiles, "a region here is inferred")
        d.issues.append(Issue("inferred_strip", text, box))
    for t, ends, box in below:
        d.issues.append(Issue("inferred_underpass", "a strip that looks like p field goes on as p+ at both ends: read as one conductor "
                              "below the wires; it may be a resistor", box))
    if scale:
        d.issues.append(Issue("image_scale", scale))
    for box, n in doubtful:
        d.issues.append(Issue("doubtful_polarity", f"{n} regions here could as well have the opposite polarity (p/n, diffusion/field); "
                              "naming one region settles the block (GUI: Annotate > Region)", box))
    for kind, text in signs_of_misreading(d.transistors, seg.opened, f.metal, by_drawing=seg.by_drawing):
        d.issues.append(Issue(kind, text, tuple(int(v) for v in roi)))
        note("WARNING: " + text)
    note(f"{len(d.transistors)} transistors, {len(d.nets)} nets")

    stage("recognise logic", 0.92)
    lg = recognise(d)
    find_blocks(d, lg)
    d.meta.update(tool=f"DeSiliconizer {__version__}", technology=tech["name"],
                  um_per_px=project.um_per_px or tech.get("um_per_px"), roi=[int(v) for v in roi],
                  image={k: str(v) for k, v in project.images.items()})
    stage("done", 1.0)
    times.pop("start", None)
    d.meta["timings_s"] = times
    return Result(project, tech, f, seg, raw, d, lg, mask, times)
