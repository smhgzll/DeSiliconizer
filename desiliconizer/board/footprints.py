"""Packages: pads, outline, and which pin goes to which pad. Drawn here after the usual land patterns (IPC-7351).

Millimetres, y downwards, seen from above. The 3D models are those that come with KiCad, by path.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Pad:
    number: str
    x: float
    y: float
    w: float
    h: float
    drill: float = 0.0                 # 0: soldered to the surface


@dataclass(frozen=True)
class Foot:
    name: str
    pads: tuple
    body: tuple                        # x0 y0 x1 y1
    model: str = ""
    pins: tuple = ()                   # (name of the pin, number of the pad); empty: the same
    half: bool = False                 # may only be turned by half: too long to stand upright in its slot
    lift: float = 0.0                  # how far it lies above the middle of its slot, to leave room for its name

    def pad(self, pin):
        n = dict(self.pins).get(pin, pin)
        return next(p for p in self.pads if p.number == n)

    @property
    def through(self):
        return any(p.drill for p in self.pads)

    @property
    def yard(self):
        """The area that belongs to the part alone."""
        x0 = min(self.body[0], *(p.x - p.w / 2 for p in self.pads))
        y0 = min(self.body[1], *(p.y - p.h / 2 for p in self.pads))
        x1 = max(self.body[2], *(p.x + p.w / 2 for p in self.pads))
        y1 = max(self.body[3], *(p.y + p.h / 2 for p in self.pads))
        return x0 - 0.15, y0 - 0.15, x1 + 0.15, y1 + 0.15


def _two(name, x, w, h, body, model, pins=(), half=False):
    return Foot(name, (Pad("1", -x, 0, w, h), Pad("2", x, 0, w, h)), (-body[0] / 2, -body[1] / 2, body[0] / 2, body[1] / 2), model, pins, half)


SOT23 = Foot("SOT-23", (Pad("1", -0.9375, -0.95, 1.475, 0.6), Pad("2", -0.9375, 0.95, 1.475, 0.6), Pad("3", 0.9375, 0, 1.475, 0.6)),
             (-0.65, -1.45, 0.65, 1.45), "Package_TO_SOT_SMD.3dshapes/SOT-23", (("G", "1"), ("S", "2"), ("D", "3")), lift=0.25)
R0603 = _two("R_0603", 0.825, 0.8, 0.95, (1.6, 0.8), "Resistor_SMD.3dshapes/R_0603_1608Metric")
C0603 = _two("C_0603", 0.825, 0.8, 0.95, (1.6, 0.8), "Capacitor_SMD.3dshapes/C_0603_1608Metric")
C1206 = _two("C_1206", 1.475, 1.15, 1.8, (3.2, 1.6), "Capacitor_SMD.3dshapes/C_1206_3216Metric", half=True)
SOD123 = _two("D_SOD-123", 1.65, 0.9, 1.2, (2.7, 1.6), "Diode_SMD.3dshapes/D_SOD-123", (("K", "1"), ("A", "2")), half=True)
TRIMMER = Foot("Trimmer_3296W", tuple(Pad(str(i + 1), 2.54 - 2.54 * i, 0, 1.44, 1.44, 0.8) for i in range(3)), (-4.76, -2.41, 4.76, 2.42),
               "Potentiometer_THT.3dshapes/Potentiometer_Bourns_3296W_Vertical")


def header(n):
    """Pins in a row, 2.54 mm apart."""
    x = -1.27 * (n - 1)
    return Foot(f"PinHeader_1x{n:02d}", tuple(Pad(str(i + 1), x + 2.54 * i, 0, 1.7, 1.7, 1.0) for i in range(n)), (x - 1.27, -1.27, -x + 1.27, 1.27),
                f"Connector_PinHeader_2.54mm.3dshapes/PinHeader_1x{n:02d}_P2.54mm_Vertical")


def foot(p):
    """The package of a part."""
    if p.kind in ("nmos", "pmos"):
        return SOT23
    if p.kind == "R":
        return R0603
    if p.kind == "C":
        return C1206 if p.size >= 0.9e-6 else C0603
    if p.kind == "D":
        return SOD123
    return TRIMMER if p.kind == "RV" else header(len(p.pins))


# where the origin of KiCad's model lies in our footprint, and how far it is turned
MODEL = {"Trimmer_3296W": ((2.54, 0), 0)}


def model_place(f):
    if f.name.startswith("PinHeader"):
        return (f.pads[0].x, 0), 90                # KiCad's header runs downwards
    return MODEL.get(f.name, ((0, 0), 0))
