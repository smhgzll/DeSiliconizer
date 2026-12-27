"""From the switching of an output pad to a sound file."""
import wave

import numpy as np
import pytest

from desiliconizer.cli import main
from desiliconizer.project import Project
from desiliconizer.synthdie import circuits
from desiliconizer.verify.sound import Recording, record
from helpers import design


def square(periods, repeat=50):
    """Edges of a pad that gives ``repeat`` periods of each length, in clock edges."""
    ev, t = [(0, 0)], 0
    for p in periods:
        for _ in range(repeat):
            ev += [(t + p // 2, 1), (t + p, 0)]
            t += p
    return ev, t


def test_tones_are_told_apart_with_their_lengths():
    ev, n = square([100, 80, 100])
    got = Recording([ev], n, hz=20_000).tones()
    assert [round(f) for _, _, f in got] == [400, 500, 400]
    assert [round(s, 3) for _, s, _ in got] == pytest.approx([0.1225, 0.098, 0.1225], abs=0.004)


def test_the_file_has_the_pitch_and_the_length_of_the_pad(tmp_path):
    ev, n = square([100], 2000)
    other = [(e, 1 - v) for e, v in ev]
    for pads in ([ev], [ev, other]):
        with wave.open(str(Recording(pads, n, hz=22_050).save(tmp_path / "a.wav"))) as w:
            assert w.getframerate() == 44100 and w.getnframes() == n
            x = np.frombuffer(w.readframes(n), "<i2").astype(float)
        f = np.abs(np.fft.rfft(x))
        assert abs(np.argmax(f) * 44100 / n - 441) < 1 and abs(x.mean()) < 50 and 15000 < np.abs(x).max() <= 16384


def test_a_pad_that_never_moves_is_silent(tmp_path):
    r = Recording([[(0, 1)]], 40_000, hz=20_000)
    assert r.tones() == [] and not r.samples().any() and r.seconds == 1.0


def test_a_divider_is_heard_at_a_fraction_of_its_clock():
    d, ids = design(circuits.ALL["counter"]())
    b = [ids[n] for n in ids if n.startswith("q")]
    driven = {n for t in d.transistors for n in (t.source, t.drain)}
    clock = next(t.gate for t in d.transistors if t.gate not in driven and t.gate not in (d.vdd, d.gnd))
    assert b, sorted(ids)
    r = record(d, clock, b[:1], hz=1000, seconds=0.5, compiled=False)
    (_, _, f), = r.tones()
    assert any(f == pytest.approx(1000 / 2 ** k) for k in range(1, 6))


def test_more_than_two_pads_are_refused():
    d, ids = design(circuits.ALL["counter"]())
    with pytest.raises(ValueError):
        record(d, 2, [3, 4, 5], hz=1000, seconds=1)


def stored_divider(folder, **clock):
    """A project whose analysis is done already: a clock, three divider stages, an output."""
    d, ids = design(circuits.counter(3))
    names = {v: k for k, v in ids.items()}
    for n in d.nets:
        n.name = names[n.id]
    (folder / "output").mkdir()
    (folder / "output" / "design.json").write_text(d.to_json())
    Project(folder, "divider", {"top": "none.png"}, clock=clock).save()
    return [n for n in names.values() if n.startswith("q")] or list(names.values())


def test_the_command_plays_stored_transistors(tmp_path, capsys):
    q = stored_divider(tmp_path, net="clk", hz=8000)
    assert not main(["play", str(tmp_path), "--out", q[0], "--seconds", "0.5"])
    said = capsys.readouterr().out
    assert "4000.0 Hz" in said and "cannot be read from a photo" in said and "--rebuild" in said
    with wave.open(str(tmp_path / "output" / "sound.wav")) as w:
        assert w.getnframes() == 22050


def test_the_command_says_what_is_missing(tmp_path):
    stored_divider(tmp_path)
    with pytest.raises(SystemExit, match="name the clock net"):
        main(["play", str(tmp_path)])
    with pytest.raises(SystemExit, match="no such net: nowhere"):
        main(["play", str(tmp_path), "--clock", "clk", "--hz", "8000", "--out", "nowhere"])
