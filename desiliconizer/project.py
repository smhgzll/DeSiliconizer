"""Project folder: image references, calibration and every manual decision, as readable JSON.

Manual input is kept apart from results. Results are always rebuilt from the images
plus this file, so a correction survives any improvement of the algorithms.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

FILE = "project.json"
CLASSES = ("NF", "PF", "PD", "ND")
CLASS_NAMES = {"NF": "substrate field", "PF": "well field", "PD": "p+ diffusion", "ND": "n+ diffusion"}


@dataclass
class Annotations:
    """Each entry is something a person stated. Coordinates are pixels of the reference image."""
    seeds: list = field(default_factory=list)      # {box:[x0,y0,x1,y1], cls}: colour calibration
    tiles: list = field(default_factory=list)      # {x, y, cls}: class of the region at a point
    contacts: list = field(default_factory=list)   # {x, y, present}
    sites: list = field(default_factory=list)      # {x, y, kind}: gate | cross
    metal: list = field(default_factory=list)      # {box, op}: add | cut
    nets: list = field(default_factory=list)       # {x, y, name}: label of the metal at a point
    outlines: list = field(default_factory=list)   # {line: [x0, y0, x1, y1]}: an edge of the silicon that is hard to see


@dataclass
class Project:
    folder: Path
    name: str = "chip"
    images: dict = field(default_factory=dict)     # role -> path; role "top" is the reference
    technology: str = "metalgate_cmos"
    um_per_px: float | None = None
    roi: list | None = None
    sha256: dict = field(default_factory=dict)
    clock: dict = field(default_factory=dict)      # optional hints for exports: net name, frequency
    options: dict = field(default_factory=dict)    # overrides of technology values, by section
    annotations: Annotations = field(default_factory=Annotations)
    notes: str = ""

    @property
    def output(self) -> Path:
        return self.folder / "output"

    def image_path(self, role="top") -> Path:
        p = Path(self.images[role])
        return p if p.is_absolute() else (self.folder / p).resolve()

    def save(self):
        self.folder.mkdir(parents=True, exist_ok=True)
        d = asdict(self)
        d.pop("folder")
        tmp = self.folder / (FILE + ".tmp")
        tmp.write_text(json.dumps(d, indent=1, ensure_ascii=False, default=str) + "\n")
        tmp.replace(self.folder / FILE)
        return self

    @classmethod
    def load(cls, folder):
        folder = Path(folder)
        folder = folder.parent if folder.name == FILE else folder
        d = json.loads((folder / FILE).read_text())
        d["annotations"] = Annotations(**d.get("annotations", {}))
        return cls(folder=folder, **d)

    def check_images(self):
        """Warn when an image is not the one the annotations were made on."""
        bad = []
        for role, want in self.sha256.items():
            p = self.image_path(role)
            if not p.exists():
                bad.append(f"{role}: {p} is missing")
            elif hashlib.sha256(p.read_bytes()).hexdigest() != want:
                bad.append(f"{role}: {p} differs from the image this project was made with")
        return bad
