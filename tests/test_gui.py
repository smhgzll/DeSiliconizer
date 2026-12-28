"""Drives the real window without a screen."""
import os
import time

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
QtWidgets = pytest.importorskip("PySide6.QtWidgets")


def wait(app, w, limit=60):
    end = time.time() + limit
    while w.thread is not None and time.time() < end:
        app.processEvents()
        time.sleep(0.01)
    assert w.thread is None, "background job did not finish"


def test_run_select_annotate(synth, monkeypatch, tmp_path):
    from desiliconizer.gui.app import Window
    from desiliconizer.project import Project
    _, r = synth("gates")
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    p = Project.load(r.project.folder)
    w = Window()
    w.show()
    w.load(p)
    w.run()
    wait(app, w)
    assert w.res is not None, w.pages["Log"].toPlainText()
    t = w.res.design.transistors[0]
    w.on_click((t.bbox[0] + t.bbox[2]) / 2, (t.bbox[1] + t.bbox[3]) / 2)              # transistor in the photo
    assert w.selected == ("transistor", t.id) and f"M{t.id}" in w.info.toPlainText()
    out = w.model.outputs[0] if w.model.outputs else next(iter(w.model.comb))
    w.select_net(out)
    assert w.die.net_item is not None and w.names[out] in w.info.toPlainText()
    b = w.schem.renderer.transformForElement(f"net{out}").mapRect(w.schem.renderer.boundsOnElement(f"net{out}"))
    assert w.schem.net_at(b.center()) == out                                           # and back from the schematic
    seen = []
    monkeypatch.setattr("desiliconizer.gui.app.QDesktopServices.openUrl", lambda u: seen.append(u.toLocalFile()))
    w.browse()
    wait(app, w)
    assert seen == [str(p.output / "chipsim" / "index.html")] and (p.output / "chipsim" / "chip.js").exists()
    n = len(p.annotations.contacts)
    w.set_tool("contact")
    monkeypatch.setattr(w, "ask", lambda *_: "not connected")
    w.on_click(100, 100)
    assert Project.load(p.folder).annotations.contacts[-1] == dict(x=100, y=100, present=False)
    w.undo()
    assert len(Project.load(p.folder).annotations.contacts) == n
    w.set_tool("outline")                                                              # an edge along the box dragged over it
    w.on_box(200, 300, 260, 306)
    w.on_box(200, 300, 206, 380)
    assert [q["line"] for q in Project.load(p.folder).annotations.outlines] == [[200, 303, 260, 303], [203, 300, 203, 380]]
    w.undo()
    w.undo()
    assert not Project.load(p.folder).annotations.outlines
    shot = tmp_path / "window.png"
    app.processEvents()
    w.grab().save(str(shot))
    if os.environ.get("DSI_SHOT"):
        w.set_tool("select")
        w.select_net(out)
        app.processEvents()
        w.grab().save(os.environ["DSI_SHOT"])
    w.close()


def test_second_photo_is_shown(synth, tmp_path):
    import cv2

    from desiliconizer.gui.app import SECOND, Window
    from desiliconizer.project import Annotations, Project
    die, _ = synth("gates")
    for n in ("die.png", "metal.png"):
        cv2.imwrite(str(tmp_path / n), die.image)
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    w = Window()
    w.load(Project(tmp_path, "two", {"top": "die.png", "metal": "metal.png"}, annotations=Annotations(seeds=die.seeds)).save())
    w.run()
    wait(app, w)
    assert w.res is not None, w.pages["Log"].toPlainText()
    assert w.die.layers[SECOND].isVisible()
    w.close()
