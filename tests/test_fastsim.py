"""The compiled simulator has to do exactly what the Python one does."""
import random

import pytest

from desiliconizer.ir.model import Design, Evidence, Net, Transistor
from desiliconizer.synthdie import circuits
from desiliconizer.verify import fast
from helpers import design

needs_compiler = pytest.mark.skipif(fast.compiler() is None, reason="no C++ compiler")
EV = Evidence("image", 1)


def soup(seed, nets=14, devices=34):
    """Transistors thrown together at random: fights, loops that never settle, charges that mix."""
    rnd = random.Random(seed)
    d = Design("soup", [Net(0, "gnd", "ground"), Net(1, "vdd", "power"), *(Net(i, f"n{i}") for i in range(2, nets))])
    for i in range(devices):
        g, s, q = rnd.randrange(2, nets), rnd.randrange(nets), rnd.randrange(2, nets)
        if s != q:
            d.transistors.append(Transistor(i, rnd.choice(("nmos", "pmos")), g, s, q, rnd.choice((10, 20, 45)), rnd.choice((5, 12, 60)), (0, 0, 5, 5), EV))
    return d, [("set", rnd.randrange(2, 5), rnd.randrange(2)) if k % 3 else ("clock", rnd.randrange(5, 8), rnd.randrange(1, 9)) for k in range(40)], range(2, nets)


@needs_compiler
@pytest.mark.parametrize("seed", range(30))
def test_random_transistors_give_the_same_values(seed):
    job = soup(seed)
    assert fast.trace(*job) == fast.trace(*job, compiled=False)


@needs_compiler
@pytest.mark.parametrize("name", ["counter", "reset_counter", "lfsr", "shift"])
def test_known_circuits_give_the_same_values(name):
    d, _ = design(circuits.ALL[name]())
    nets = sorted({n for t in d.transistors for n in (t.gate, t.source, t.drain)} - {d.vdd, d.gnd})
    driven = {n for t in d.transistors for n in (t.source, t.drain)}
    free = [n for n in nets if n not in driven]
    script = [*(("set", n, k % 2) for k, n in enumerate(free)), *(("clock", n, 40) for n in free)]
    got = fast.trace(d, script, nets)
    assert got == fast.trace(d, script, nets, compiled=False)
    assert sum(len(v) for v in got.values()) > 100


def test_without_a_compiler_the_python_simulator_does_the_work(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    monkeypatch.setattr(fast, "compiler", lambda: None)
    assert fast.binary() is None
    job = soup(1)
    assert fast.trace(*job) == fast.trace(*job, compiled=False)


@needs_compiler
def test_the_simulator_is_built_once_and_kept(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    exe = fast.binary()
    assert exe.parent == tmp_path / "desiliconizer" and exe.exists()
    monkeypatch.setattr(fast, "compiler", lambda: None)
    assert fast.binary() == exe
