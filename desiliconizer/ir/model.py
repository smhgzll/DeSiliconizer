"""Intermediate representation. Knows nothing about Verilog, SPICE or any vendor.

Every object carries Evidence.  ``source`` states where a claim comes from:

    image     seen directly in the picture
    repair    metal bridged across visible damage
    rule      deduced from process or electrical rules, consistent with the image
    manual    entered or confirmed by a person
    inferred  behavioural interpretation, not a physical observation
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field

SOURCES = ("image", "repair", "rule", "manual", "inferred")


@dataclass
class Evidence:
    source: str
    conf: float
    note: str = ""

    def __post_init__(self):
        if self.source not in SOURCES:
            raise ValueError(f"unknown evidence source {self.source!r}")
        self.conf = round(float(self.conf), 3)


@dataclass
class Net:
    id: int
    name: str
    kind: str = "signal"                     # signal | power | ground
    metal: list = field(default_factory=list)
    tiles: list = field(default_factory=list)


@dataclass
class Transistor:
    id: int
    type: str                                # nmos | pmos
    gate: int
    source: int
    drain: int
    w: float
    l: float
    bbox: tuple
    ev: Evidence
    fingers: list = field(default_factory=list)      # boxes of the channel pieces, if there are several

    @property
    def parts(self):
        return self.fingers or [self.bbox]


@dataclass
class Gate:
    id: int
    type: str                                # INV, NAND2, NOR3, AOI21, TG, COMPLEX ...
    output: int
    inputs: list
    function: str                            # boolean expression over net ids: n12
    transistors: list
    bbox: tuple
    ev: Evidence


@dataclass
class Block:
    id: int
    type: str                                # rom, counter, lfsr, shift_register, latch, dff ...
    name: str
    members: dict
    params: dict
    bbox: tuple
    ev: Evidence


@dataclass
class Issue:
    kind: str
    text: str
    bbox: tuple = ()
    refs: list = field(default_factory=list)


@dataclass
class Contact:
    metal: int
    tile: int
    x: int
    y: int
    ev: Evidence


@dataclass
class Design:
    name: str
    nets: list = field(default_factory=list)
    transistors: list = field(default_factory=list)
    contacts: list = field(default_factory=list)
    gates: list = field(default_factory=list)
    blocks: list = field(default_factory=list)
    issues: list = field(default_factory=list)
    meta: dict = field(default_factory=dict)

    def net(self, i):
        return self._idx()[i]

    def _idx(self):
        if getattr(self, "_c", None) is None or len(self._c) != len(self.nets):
            self._c = {n.id: n for n in self.nets}
        return self._c

    @property
    def vdd(self):
        return next((n.id for n in self.nets if n.kind == "power"), None)

    @property
    def gnd(self):
        return next((n.id for n in self.nets if n.kind == "ground"), None)

    def to_json(self, *sections):
        d = {k: [asdict(x) for x in getattr(self, k)] if isinstance(getattr(self, k), list) else getattr(self, k)
             for k in (sections or ("name", "meta", "nets", "transistors", "contacts", "gates", "blocks", "issues"))}
        return json.dumps(d, indent=1, default=int)

    @classmethod
    def from_json(cls, text):
        d = json.loads(text)
        ev = lambda x: {**x, "ev": Evidence(**x["ev"])}
        tup = lambda x: {**x, "bbox": tuple(x["bbox"])}
        return cls(d["name"], [Net(**n) for n in d["nets"]], [Transistor(**ev(tup(t))) for t in d["transistors"]],
                   [Contact(**ev(c)) for c in d["contacts"]], [Gate(**ev(tup(g))) for g in d["gates"]],
                   [Block(**ev(tup(b))) for b in d["blocks"]], [Issue(**i) for i in d["issues"]], d["meta"])
