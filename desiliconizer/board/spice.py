"""The board as a SPICE deck: real voltages and currents, for short stretches of time.

The switch simulator knows no volts. This deck tells whether the levels are good and the clocks fast enough with real
parts. The models are simple ones (level 1) fitted to the data sheets of 2N7002 and BSS84 at 5 V, not the makers' own.
The diode across the channel is part of the transistor model, whose body is tied to its source.
"""
from __future__ import annotations

MODELS = """
.model n2n7002 nmos (level=1 vto={vtn} kp=0.12 lambda=0.01 rd=1.5 rs=0.5)
.model pbss84 pmos (level=1 vto=-{vtp} kp=0.06 lambda=0.01 rd=3 rs=1)
.model dsig d (is=3e-9 n=1.8 rs=0.6 cjo=2p)
.model dsky d (is=3e-6 n=1.05 rs=0.05 cjo=100p)
.subckt qn g d s
m1 d g s s n2n7002 w=1 l=1
c1 g s 38p
c2 g d 7p
c3 d s 20p
.ends
.subckt qp g d s
m1 d g s s pbss84 w=1 l=1
c1 g s 35p
c2 g d 7p
c3 d s 20p
.ends
"""


def deck(b, *, volts=5.0, vtn=2.0, vtp=1.7, copper=8e-12, start=None, sources=(), leave=()):
    """Text of the netlist without analysis commands. ``start``: {net: 0 or 1}. ``leave``: parts that are not written.
    ``copper``: farads of the wiring, for every net or as {net: farads}."""
    node = lambda n: "0" if n == b.gnd else "vdd" if n == b.vdd else f"n{n}"
    out = [f"* {b.name}: board from single parts", MODELS.format(vtn=vtn, vtp=vtp), f"vsupply vdd 0 {volts}"]
    nets = set()
    for p in b.parts:
        if p.ref in leave or p.kind == "J":
            continue
        nets |= set(p.pins.values())
        q = {k: node(v) for k, v in p.pins.items()}
        if p.kind in ("nmos", "pmos"):
            out.append(f"x{p.ref} {q['G']} {q['D']} {q['S']} {'qn' if p.kind == 'nmos' else 'qp'}")
        elif p.kind in ("R", "RV"):
            out.append(f"r{p.ref} {q['1']} {q['2']} {p.size:g}")
        elif p.kind == "C" and p.size and {p.pins["1"], p.pins["2"]} != {b.vdd, b.gnd}:
            out.append(f"c{p.ref} {q['1']} {q['2']} {p.size:g}")
        elif p.kind == "D":
            out.append(f"d{p.ref} {q['A']} {q['K']} {'dsky' if p.value == 'B5819W' else 'dsig'}")
    nets -= {b.vdd, b.gnd}
    wiring = copper if isinstance(copper, dict) else dict.fromkeys(nets, copper)
    out += [f"cw{n} n{n} 0 {max(wiring.get(n, 0), 1e-12):g}" for n in sorted(nets)]
    out += list(sources)
    if start:
        out += [f".ic v(n{n})={volts * start[n]:g}" for n in sorted(nets) if n in start]
    return "\n".join(out) + "\n"
