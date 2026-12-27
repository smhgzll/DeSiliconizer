"""Output backends. Each turns a finished analysis into files of one format.

A backend is a function ``write(ctx, folder) -> list[Path]`` registered under a name. Third
parties add formats with ``@backend("name", "what it writes")``; nothing else needs to change.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

REGISTRY: dict = {}


@dataclass
class Context:
    """Everything a backend may read. Only ``design`` is always present."""
    design: object
    logic: object = None
    model: object = None                # recon.model.LogicModel
    result: object = None               # pipeline.Result with the image data
    clock_hz: float = 27e6
    checks: list = field(default_factory=list)


@dataclass
class Backend:
    name: str
    about: str
    write: Callable


def backend(name, about):
    def deco(fn):
        REGISTRY[name] = Backend(name, about, fn)
        return fn
    return deco


def load_all():
    from . import chipsim, gds, gowin, schematic, spice, verilog      # noqa: F401
    return REGISTRY


def net_names(d):
    """Unique identifiers valid in Verilog and SPICE for every net."""
    out, used = {}, set()
    for n in d.nets:
        s = "".join(c if c.isalnum() or c == "_" else "_" for c in n.name) or f"n{n.id}"
        s = s if s[0].isalpha() else "n_" + s
        s = {"power": "vdd", "ground": "gnd"}.get(n.kind, s)
        if s in used or (n.kind == "signal" and s in ("vdd", "gnd", "clk_sys")):
            s = f"{s}_{n.id}"
        used.add(s)
        out[n.id] = s
    return out


def write_text(path: Path, text: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text if text.endswith("\n") else text + "\n")
    return path
