import functools
import shutil
import sys
from pathlib import Path

import cv2
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from desiliconizer.pipeline import run                      # noqa: E402
from desiliconizer.project import Annotations, Project      # noqa: E402
from desiliconizer.synthdie import circuits, render         # noqa: E402


@pytest.fixture(scope="session")
def synth(tmp_path_factory):
    """synth(name) -> (known die, pipeline result), computed once per session."""
    @functools.lru_cache(None)
    def make(name, seed=0, noise=2.5):
        die = render.render(circuits.ALL[name](), seed=seed, noise=noise)
        folder = tmp_path_factory.mktemp(f"{name}{seed}")
        cv2.imwrite(str(folder / "die.png"), die.image)
        p = Project(folder, name, {"top": "die.png"}, annotations=Annotations(seeds=die.seeds)).save()
        return die, run(p)
    return make


def need(tool):
    from desiliconizer.verify.tools import find_tool
    return pytest.mark.skipif(find_tool(tool) is None, reason=f"{tool} is not installed")
