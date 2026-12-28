"""What a board needs around the circuit of the chip: supply, clock, power-on pulse, loudspeaker.

None of this comes from the photograph. Every part is marked as added. The oscillator of a chip is analog, and its
frequency depends on parts outside the chip, so the board has one of its own.
"""
from __future__ import annotations

import math

from .discrete import farads, ohms, standard

BLOCK = 25                 # transistors that share one capacitor across the supply


def _r(b, value, a, z, note):
    return b.add("R", ohms(value), {"1": a, "2": z}, (), (), f"added: {note}", value)


def _c(b, value, a, z, note):
    return b.add("C", farads(value), {"1": a, "2": z}, (), (), f"added: {note}", value)


def _inverter(b, a, y, note):
    b.add("pmos", "BSS84", {"G": a, "S": b.vdd, "D": y}, (), (), f"added: {note}")
    b.add("nmos", "2N7002", {"G": a, "S": b.gnd, "D": y}, (), (), f"added: {note}")


def oscillator(b, out, hz):
    """A square wave of ``hz`` on ``out``. The trimmer covers the spread of the transistors.

    An inverter with a resistor from its output to its input rests in the middle, where it amplifies. The capacitor from
    the second inverter turns that into an oscillation, so it always starts. Its input moves slowly; two resistors keep
    the current small while both transistors of the first inverter conduct.
    """
    note, cap = "oscillator", 1e-9
    total = 1 / (hz * 2.2 * cap)                   # a half wave takes ln 3 times R times C if it turns at half the supply
    x, y, z, up, down, t = (b.new_net(f"osc_{k}") for k in ("in", "y", "z", "up", "down", "t"))
    b.add("pmos", "BSS84", {"G": x, "S": up, "D": y}, (), (), f"added: {note}")
    b.add("nmos", "2N7002", {"G": x, "S": down, "D": y}, (), (), f"added: {note}")
    _r(b, 1_000, b.vdd, up, note), _r(b, 1_000, down, b.gnd, note)
    _inverter(b, y, z, note)
    _c(b, cap, z, x, note)
    fixed = standard(total * 0.4)
    trim = standard((total - fixed) * 1.6)
    _r(b, fixed, y, t, note)
    b.add("RV", ohms(trim), {"1": t, "2": x, "3": x}, (), (), f"added: {note}, sets pitch and tempo", max(total - fixed - 2_200, 1.0))
    q = b.new_net("osc_q")
    _inverter(b, z, q, note), _inverter(b, q, out, note)


def support(b, *, clock=None, hz=None, pulse=None, outputs=(), pads=()):
    """Add everything around the chip. ``pads``: further nets that get a pin on a connector."""
    raw = b.new_net("supply_in")
    b.add("J", "supply", {"1": raw, "2": b.gnd}, (), (), "added: 5 V")
    b.add("D", "B5819W", {"A": raw, "K": b.vdd}, (), (), "added: protects against a reversed supply")
    _c(b, 10e-6, b.vdd, b.gnd, "supply"), _c(b, 10e-6, b.vdd, b.gnd, "supply")
    if clock is not None and hz:
        oscillator(b, clock, hz)
    if pulse is not None:                          # high when the supply comes on, then the resistor pulls it down
        _c(b, 1e-6, b.vdd, pulse, "power-on pulse")
        _r(b, 10_000, pulse, b.gnd, "power-on pulse")
        b.add("D", "1N4148W", {"A": b.gnd, "K": pulse}, (), (), "added: empties the capacitor when the supply goes off")
    if outputs:
        a = b.new_net("speaker_1")
        _r(b, 100, outputs[0], a, "loudspeaker")
        b.add("J", "loudspeaker", {"1": a, "2": outputs[1] if len(outputs) > 1 else b.gnd}, (), (), "added: piezo or small loudspeaker")
    rest = [n for n in pads if n not in (clock, pulse, b.vdd, b.gnd, *outputs)]
    if rest:
        b.add("J", "pads", {str(i + 1): n for i, n in enumerate(rest)}, (), (), "added: other pads of the chip")
    many = sum(p.kind in ("nmos", "pmos") for p in b.parts)
    for _ in range(math.ceil(many / BLOCK)):
        _c(b, 100e-9, b.vdd, b.gnd, "supply, spread over the board")
    return b
