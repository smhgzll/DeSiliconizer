"""Transistor netlist for ngspice. Geometry is measured, device models are generic."""
from __future__ import annotations

from . import backend, net_names, write_text

MODELS = """* Generic level-1 models for a metal-gate CMOS process of the early 1980s.
* These are typical textbook values, NOT extracted from this chip.
.model MNX nmos level=1 vto=0.8 kp=20u gamma=0.6 phi=0.6 lambda=0.02 tox=80n cgso=0.4n cgdo=0.4n cj=0.2m
.model MPX pmos level=1 vto=-0.8 kp=8u gamma=0.5 phi=0.6 lambda=0.02 tox=80n cgso=0.4n cgdo=0.4n cj=0.2m
"""


def netlist(d, um=1.0, subckt=True, ports=()):
    nm = net_names(d)
    out = [f"* {d.name}: extracted from a die photograph by DeSiliconizer",
           "* W and L are measured on the image; evidence source and confidence follow each device."]
    if subckt:
        out.append(f".subckt {d.name.replace('-', '_')} vdd gnd {' '.join(nm[p] for p in ports)}".rstrip())
    for t in d.transistors:
        bulk, model = ("vdd", "MPX") if t.type == "pmos" else ("gnd", "MNX")
        out.append(f"M{t.id} {nm[t.drain]} {nm[t.gate]} {nm[t.source]} {bulk} {model} W={t.w * um:.2f}u L={t.l * um:.2f}u"
                   f"  $ {t.ev.source} {t.ev.conf:.2f}")
    if subckt:
        out.append(".ends")
    return "\n".join(out) + "\n"


@backend("spice", "transistor netlist for ngspice")
def write(ctx, folder):
    um = (ctx.result.project.um_per_px or 1.0) if ctx.result else 1.0
    ports = sorted(ctx.model.cuts) if ctx.model else ()
    return [write_text(folder / "transistor_netlist.spice", netlist(ctx.design, um, ports=ports) + "\n" + MODELS)]
