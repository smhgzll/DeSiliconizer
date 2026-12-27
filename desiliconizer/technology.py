"""Process descriptions. A profile names its extractor, so other processes plug in here."""
from __future__ import annotations

import tomllib
from pathlib import Path

DIR = Path(__file__).parent / "technologies"


def available():
    return sorted(p.stem for p in DIR.glob("*.toml"))


def load(name: str) -> dict:
    p = Path(name)
    p = p if p.suffix == ".toml" and p.exists() else DIR / f"{name}.toml"
    if not p.exists():
        raise FileNotFoundError(f"unknown technology {name!r}; available: {', '.join(available())}")
    with open(p, "rb") as fh:
        return tomllib.load(fh)
