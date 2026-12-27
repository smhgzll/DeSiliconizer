"""External open-source tools, always run as separate programs and always optional."""
from __future__ import annotations

import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

SUITES = [os.environ.get("DESILICONIZER_TOOLS", ""), "~/.local/share/desiliconizer/oss-cad-suite/bin", "/opt/oss-cad-suite/bin"]


def find_tool(name):
    """Full path of a program: PATH first, then known tool suites. None if missing."""
    p = shutil.which(name)
    if p:
        return p
    for s in SUITES:
        q = Path(s).expanduser() / name if s else None
        if q and q.is_file() and os.access(q, os.X_OK):
            return str(q)
    return None


@dataclass
class ToolRun:
    tool: str
    ok: bool | None            # None: the tool is not installed, nothing was checked
    log: str = ""

    @property
    def state(self):
        return {True: "passed", False: "FAILED", None: "not run (tool missing)"}[self.ok]


def run_tool(name, *args, cwd=None, timeout=300) -> ToolRun:
    exe = find_tool(name)
    if exe is None:
        return ToolRun(name, None, f"{name} not found")
    try:
        p = subprocess.run([exe, *map(str, args)], cwd=cwd, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return ToolRun(name, False, f"stopped after {timeout} s")
    return ToolRun(name, p.returncode == 0, p.stdout + p.stderr)
