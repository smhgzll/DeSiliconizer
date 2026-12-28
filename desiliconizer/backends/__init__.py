"""Output backends. Each turns a finished analysis into files of one format.

A backend is a function ``write(ctx, folder) -> list[Path]`` registered under a name. Third
parties add formats with ``@backend("name", "what it writes")``; nothing else needs to change.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import Callable

REGISTRY: dict = {}


def read_blocks(project):
    """What somebody wrote by hand about the blocks of this chip: ``blocks.json`` in the project folder."""
    p = Path(project.folder) / "blocks.json" if project is not None else None
    return json.loads(p.read_text(encoding="utf-8")) if p is not None and p.exists() else None


@dataclass
class Context:
    """Everything a backend may read. Only ``design`` is always present."""
    design: object
    logic: object = None
    model: object = None                # recon.model.LogicModel
    result: object = None               # pipeline.Result with the image data
    clock_hz: float = 27e6
    checks: list = field(default_factory=list)

    @cached_property
    def about(self):
        """See ``read_blocks``."""
        return read_blocks(getattr(self.result, "project", None))

    @cached_property
    def drawing(self):
        """The circuit on sheets, see ``sheets.py``. SVG, KiCad and the browser page show the same one."""
        from ..recon.elements import build_elements
        from ..recon.model import build_model
        from . import sheets
        if self.model is None:
            self.model = build_model(self.design, self.logic)
        return sheets.draw(self.design, build_elements(self.design, self.logic, self.model), self.about)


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
    from . import chipsim, gds, gowin, kicad, schematic, spice, verilog      # noqa: F401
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
