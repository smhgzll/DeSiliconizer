"""Let the UM66T read its melody ROM on its own extracted transistors, and compare the bits with the metal mask.

Counter, address decoder, half selects, bypass gates, ROM and pull-downs all run as bare transistors.

``read_out`` drives the clock of the counter, the precharge pulse and the two resets from outside. The general reset
has to be held off: at the end mark, which is in the first row, the chip resets its own counter, and the other rows
could not be read. ``run_free`` gives nothing but the power-on pulse and the clock of the oscillator, an analog circuit
that a switch simulator cannot run. The tempo registers, the clock of the counter and the precharge are then the chip's
own work. The end mark plays as a rest; after the last row the counter starts over.

The positions below say where these nets lie in the photo; the extraction never sees them. For scoring only: this is
no part of the reconstruction, and it plays no melody.
"""
import copy
from collections import Counter
from types import SimpleNamespace

import cv2
import numpy as np
import um66t_rom as R

from desiliconizer.verify.emulate import SwitchSim
from desiliconizer.verify.fast import trace

CLOCK, PRECHARGE, RESET, GENERAL = (6880, 2940), (3650, 3037), (4700, 700), (5750, 1880)          # the clock enters one stage before the counter of five
POWER_ON = (7248, 4473)                    # its channel is on the net that is high for a moment at power-on
OUTPUTS = [(2633, y) for y in (3589, 3848, 4103, 4360, 4618, 4878)]
UPPER, LOWER, BYPASS_1, BYPASS_2 = (2907, 3598), (2872, 3684), (3060, 3545), (3005, 3592)


def _setup(d):
    def at(p, kind=None):
        return next((t for t in d.transistors if t.bbox[0] - 3 <= p[0] <= t.bbox[2] + 3 and t.bbox[1] - 3 <= p[1] <= t.bbox[3] + 3
                     and kind in (None, t.type)), None)
    counter = next((b.members for b in d.blocks if b.type == "ripple_counter" and len(b.members["bits"]) == 5), None)
    single = [at(CLOCK), at(PRECHARGE), at(RESET), at(GENERAL)]
    p = [at(q, "pmos") for q in (*OUTPUTS, UPPER, LOWER, BYPASS_1, BYPASS_2)]
    if counter is None or None in single + p:
        return None
    x0, y0, x1, y1 = R.BOX
    rows = {t.gate for t in d.transistors if t.type == "pmos" and x0 + 180 < t.bbox[0] < x1 and y0 <= t.bbox[1] < y1} - {d.vdd, d.gnd}
    reset = next(n for n in (single[2].source, single[2].drain) if n != d.vdd)
    return [counter["clock"], *counter["bits"]], single[0].gate, single[1].gate, (reset, single[3].gate), [t.gate for t in p], sorted(rows)


def _connected(r):
    """{(row line, column of gates)} where the metal mask wires the ROM gate to a row line."""
    d, metal = r.design, (r.features.metal > 0).astype(np.uint8)
    lbl = cv2.connectedComponents(metal, connectivity=4)[1]
    net = {m: n.id for n in d.nets for m in n.metal}
    wires, gates = R.columns(metal)
    name = [Counter(net.get(int(v)) for y in R.Y for v in lbl[y - 3:y + 4, w - 3:w + 4].ravel() if v).most_common(1)[0][0] for w in wires]
    near = {(i, "L"): [n for w, n in zip(wires, name) if w < x - 30][-1] for i, x in enumerate(gates)}
    near |= {(i, "R"): [n for w, n in zip(wires, name) if w > x + 30][0] for i, x in enumerate(gates)}
    row = {j: k for k, j in enumerate(R.ROWS)}
    return {(near[i, side], row[j]) for (i, j), side in R.read_metal(r).items() if (i, side) in near}


def _wanted(sim, on, row, k, selects):
    """Bit ``k`` of the metal mask for the row line and the half that are selected now."""
    up, low, by1, by2 = (sim.v[q] == 0 for q in selects)
    a, b, c, e = ((row, 4 * k + i) in on for i in range(4))
    return int(up and (a or by1) and (b or by2) or low and (c or by2) and (e or by1))


def read_out(r, steps=130):
    """Counts of addresses and right bits; None if one of the circuits needed is missing."""
    d = copy.copy(r.design)
    found = _setup(d)
    if found is None:
        return None
    bits, clk, pre, (reset, general), watch, rows = found
    outs = watch[:6]
    sim, on = SwitchSim(d), _connected(r)
    for q in ({reset: 0, general: 1, clk: 0, pre: 1}, {clk: 1}, {clk: 0}, {general: 0}, {reset: 1}):
        sim.drive(q)
    right, seen, single = [0] * 6, set(), 0
    for _ in range(steps):
        for q in ({pre: 0}, {clk: 1}, {clk: 0}, {pre: 1}):
            sim.drive(q)
        address, active = tuple(sim.v[b] for b in bits), [q for q in rows if sim.v[q] == 0]
        single += len(active) == 1
        if len(active) != 1 or address in seen:
            continue
        seen.add(address)
        for k, o in enumerate(outs):
            right[k] += sim.v[o] == _wanted(sim, on, active[0], k, watch[6:])
    return dict(addresses=len(seen), steps_with_one_row_line=[single, steps], right_bits_per_output=right, right=sum(right), bits=6 * len(seen),
                undefined_nets=len(sim.undefined))


_A = "E5 D#5 E5 D#5 E5 B4 D5 C5 A4 E4 A4 B4 E4"
TUNE = f"{_A} G#4 B4 C5 {_A} C5 B4 A4 B4 C5 D5 E5 G4 F5 E5 D5 F4 E5 D5 C5 D5 C5 B4 {_A} C5 B4 A4".split()


def fits_tune(codes):
    """Do four-bit note codes, in the order the chip reads them, fit the opening of Beethoven's "Für Elise"?

    Found by looking at the codes, so it is a check of the mask and of the order of the addresses, and nothing the
    extraction knows. Every pitch needs one code of its own.
    """
    seen = {}
    for n, c in zip(TUNE, codes):
        seen.setdefault(n, []).append(c)
    one = {n: max(set(v), key=v.count) for n, v in seen.items()}
    natural = [one[n] for n in "E4 F4 G4 A4 B4 C5 D5 E5 F5".split() if n in one]
    return dict(notes=min(len(TUNE), len(codes)), fit=sum(one[n] == c for n, c in zip(TUNE, codes)), one_code_per_pitch=len(set(one.values())) == len(one),
                codes_rise_with_pitch=natural == sorted(natural))


def run_free(r, limit=14_000_000):
    """The chip on its own: power-on pulse and oscillator clock, up to ``limit`` half periods of the oscillator."""
    d = copy.copy(r.design)
    found = _setup(d)
    divider = next((b.members for b in d.blocks if b.type == "ripple_counter" and len(b.members["bits"]) >= 8), None)
    start = next((t for t in d.transistors if t.bbox[0] <= POWER_ON[0] <= t.bbox[2] and t.bbox[1] <= POWER_ON[1] <= t.bbox[3]), None)
    if None in (found, divider, start):
        return None
    bits, _, pre, _, watch, rows = found
    outs, clock, on = watch[:6], divider["clock"], _connected(r)
    pulse = next(n for n in (start.source, start.drain) if n not in (d.vdd, d.gnd))
    script = [("set", pulse, 1), ("set", clock, 0), ("clock", clock, 8), ("set", pulse, 0), ("clock", clock, limit)]
    steps = {}
    for n, ev in trace(d, script, sorted({*bits, pre, *watch, *rows})).items():
        for i, v in ev:
            steps.setdefault(i, {})[n] = v
    v, right, order, seen, last, moved, mask, chip = {}, [0] * 6, [], set(), 0, 0, [], []
    state = SimpleNamespace(v=v)
    for i in sorted(steps):
        v.update(steps[i])
        address, active = sum(v[b] << k for k, b in enumerate(bits)), [q for q in rows if v[q] == 0]
        if i <= 8:
            continue
        if order and address != last:
            moved = i
        last = address
        if len(active) == 1 and v[pre] == 1 and address not in seen:
            seen.add(address)
            order.append(address)
            want, got = [_wanted(state, on, active[0], k, watch[6:]) for k in range(6)], [v[o] for o in outs]
            right = [n + (a == b) for n, a, b in zip(right, want, got)]
            mask.append(int("".join(map(str, want[:4])), 2)), chip.append(int("".join(map(str, got[:4])), 2))
    return dict(addresses=len(seen), in_order=all((a - b) % 64 == 1 for a, b in zip(order, order[1:])), right_bits_per_output=right,
                right=sum(right), bits=6 * len(seen), half_periods=limit, last_new_address_at=moved, stopped_by_itself=limit - moved > 4 * moved / max(len(order), 1),
                fuer_elise=dict(metal_mask=fits_tune(mask), read_by_the_chip=fits_tune(chip)))
