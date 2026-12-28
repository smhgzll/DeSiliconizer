"""Desktop application: look, select, correct, run, export."""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import QObject, Qt, QThread, QUrl, Signal
from PySide6.QtGui import QAction, QActionGroup, QColor, QDesktopServices, QFont, QKeySequence, QTextCursor
from PySide6.QtWidgets import (QApplication, QCheckBox, QDockWidget, QFileDialog, QHBoxLayout, QInputDialog, QLabel, QLineEdit, QListWidget,
                               QListWidgetItem, QMainWindow, QMessageBox, QPlainTextEdit, QProgressBar, QPushButton, QSlider, QTabWidget,
                               QTextBrowser, QToolBar, QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget)

from ..project import CLASS_NAMES, Project
from .view import DEVICE, DieView, SchematicView

SECOND = "photo of the metal"
LAYER_COLOURS = {"metal": (255, 255, 255), "pdiff": (220, 60, 170), "ndiff": (40, 200, 70), "pwell": (70, 170, 200), "confidence": None}
TOOLS = [("select", "Select", "Inspect a transistor, wire or gate"), ("sample", "Colour sample", "Drag a box over a known region to calibrate colours"),
         ("region", "Region class", "Click a region and state what it is"), ("contact", "Contact", "Click a wire over diffusion: contact or none"),
         ("site", "Gate / crossing", "Click where metal covers diffusion"), ("metal", "Metal", "Drag a box: add missing metal or cut it"),
         ("outline", "Outline", "Drag a narrow box along an edge of the silicon that is hard to see"),
         ("name", "Name net", "Click a wire and name it")]


class Worker(QObject):
    progress = Signal(str, float, str)
    done = Signal(object, str)

    def __init__(self, fn):
        super().__init__()
        self.fn, self.stop = fn, False

    def run(self):
        try:
            self.done.emit(self.fn(self), "")
        except Exception as e:                       # shown to the user, whatever it is
            self.done.emit(None, f"{type(e).__name__}: {e}" if str(e) else type(e).__name__)


class Window(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("DeSiliconizer")
        self.resize(1500, 950)
        self.project = self.res = self.model = None
        self.thread, self.tool, self.selected = None, "select", None
        self.die = DieView()
        self.setCentralWidget(self.die)
        self.die.clicked.connect(self.on_click)
        self.die.boxed.connect(self.on_box)
        self.die.moved.connect(lambda x, y: self.pos.setText(f"{x:.0f}, {y:.0f}"))
        self._docks()
        self._actions()

    # -- construction ------------------------------------------------------------------
    def _dock(self, title, widget, area):
        d = QDockWidget(title, self)
        d.setObjectName(title)
        d.setWidget(widget)
        self.addDockWidget(area, d)
        return d

    def _docks(self):
        L, R, B = Qt.LeftDockWidgetArea, Qt.RightDockWidgetArea, Qt.BottomDockWidgetArea
        self.layer_box = QWidget()
        self.layer_rows = QVBoxLayout(self.layer_box)
        self._dock("Layers", self.layer_box, L)
        self.blocks = QTreeWidget()
        self.blocks.setHeaderLabels(["Block", "Confidence"])
        self.blocks.itemClicked.connect(lambda i, _: self.go(i.data(0, Qt.UserRole)))
        self._dock("Functional blocks", self.blocks, L)
        self.filter = QLineEdit(placeholderText="Filter issues")
        self.filter.textChanged.connect(self.fill_issues)
        self.issues = QListWidget()
        self.issues.itemClicked.connect(lambda i: self.on_issue(i.data(Qt.UserRole)))
        w = QWidget()
        v = QVBoxLayout(w)
        v.addWidget(self.filter), v.addWidget(self.issues)
        self._dock("Issues", w, L)
        self.info = QTextBrowser(openLinks=False)
        self.info.anchorClicked.connect(lambda u: self.on_link(u.toString()))
        self._dock("Inspector", self.info, R)
        self.schem = SchematicView()
        self.schem.picked.connect(self.select_net)
        self._dock("Schematic", self.schem, R)
        self.code = QTabWidget()
        self.pages = {}
        for n in ("Gate-level Verilog", "Inferred RTL", "SPICE", "Log"):
            e = QPlainTextEdit(readOnly=True)
            e.setFont(QFont("monospace", 9))
            self.pages[n] = e
            self.code.addTab(e, n)
        self._dock("Netlists", self.code, B)
        self.bar, self.pos, self.msg = QProgressBar(), QLabel(), QLabel("Open a project or create one from an image.")
        self.bar.setMaximumWidth(260)
        self.bar.setRange(0, 100)
        self.stop = QPushButton("Cancel", enabled=False)
        self.stop.clicked.connect(self.cancel)
        self.statusBar().addWidget(self.msg, 1)
        for q in (self.pos, self.bar, self.stop):
            self.statusBar().addPermanentWidget(q)
        self._layer_rows([])

    def _actions(self):
        def act(text, fn, key=None, tip=""):
            a = QAction(text, self)
            a.triggered.connect(lambda *_: fn())
            a.setToolTip(tip or text)
            if key:
                a.setShortcut(QKeySequence(key))
            return a
        m = self.menuBar().addMenu("&File")
        m.addActions([act("New project from image...", self.new_project, "Ctrl+N"), act("Open project...", self.open_dialog, "Ctrl+O")])
        m.addSeparator()
        m.addAction(act("Quit", self.close, "Ctrl+Q"))
        self.a_run = act("Run analysis", self.run, "F5", "Rebuild everything from image and annotations")
        self.a_exp = act("Export all formats", self.export, "Ctrl+E")
        self.a_fpga = act("Export and build FPGA bitstream", lambda: self.export(fpga=True))
        m = self.menuBar().addMenu("&Analysis")
        self.a_view = act("Run in the browser", self.browse, "Ctrl+B", "Watch the extracted transistors switch")
        m.addActions([self.a_run, self.a_exp, self.a_fpga, self.a_view])
        m = self.menuBar().addMenu("&View")
        m.addActions([act("Whole die", lambda: self.die.fitInView(self.die.sceneRect(), Qt.KeepAspectRatio), "Home"), act("Whole schematic", lambda: self.show_schematic(None), "Ctrl+H")])
        for d in self.findChildren(QDockWidget):
            m.addAction(d.toggleViewAction())
        bar = QToolBar("Tools", self)
        self.addToolBar(bar)
        g, self.tools = QActionGroup(self), {}
        for i, (k, t, tip) in enumerate(TOOLS):
            a = QAction(t, self, checkable=True)
            a.setToolTip(f"{tip} ({i + 1})")
            a.setShortcut(str(i + 1))
            a.triggered.connect(lambda *_, k=k: self.set_tool(k))
            g.addAction(a), bar.addAction(a)
            self.tools[k] = a
        self.tools["select"].setChecked(True)
        bar.addSeparator()
        bar.addAction(act("Undo annotation", self.undo, "Ctrl+Z"))
        bar.addAction(self.a_run), bar.addAction(self.a_exp)
        self._enable()

    def _enable(self):
        busy = self.thread is not None
        self.a_run.setEnabled(self.project is not None and not busy)
        self.a_exp.setEnabled(self.res is not None and not busy)
        self.a_fpga.setEnabled(self.res is not None and not busy)
        self.a_view.setEnabled(self.res is not None and not busy)
        self.stop.setEnabled(busy)

    def _layer_rows(self, names):
        while self.layer_rows.count():
            w = self.layer_rows.takeAt(0).widget()
            if w:
                w.deleteLater()

        def row(name, item, on, opacity=None):
            w = QWidget()
            h = QHBoxLayout(w)
            h.setContentsMargins(0, 0, 0, 0)
            c = QCheckBox(name, checked=on)
            c.toggled.connect(item.setVisible)
            item.setVisible(on)
            h.addWidget(c)
            if opacity is not None:
                s = QSlider(Qt.Horizontal, minimum=5, maximum=100, value=opacity)
                s.valueChanged.connect(lambda v: item.setOpacity(v / 100))
                h.addWidget(s)
            self.layer_rows.addWidget(w)
        if self.project:
            row("photo", self.die.image, True, 100)
            row("transistors", self.die.devices, True)
            row("issues", self.die.issues, False)
            row("blocks", self.die.blocks, False)
            row("annotations", self.die.manual, True)
            for n in names:
                if n == SECOND:
                    row(n, self.die.layers[n], True, 100)
                else:
                    row({"confidence": "low confidence (red)"}.get(n, n), self.die.layers[n], False, 50)
        self.layer_rows.addStretch()

    # -- project -----------------------------------------------------------------------
    def new_project(self):
        f, _ = QFileDialog.getOpenFileName(self, "Die photograph", "", "Images (*.png *.jpg *.jpeg *.tif *.tiff *.bmp)")
        if not f:
            return
        d = QFileDialog.getExistingDirectory(self, "Folder for the new project")
        if not d:
            return
        if (Path(d) / "project.json").exists():
            return self.error("That folder already holds a project.")
        self.load(Project(Path(d), Path(d).name, {"top": f}).save())
        self.msg.setText("Mark a few colour samples of each class (tool 2), then run (F5).")

    def open_dialog(self):
        d = QFileDialog.getExistingDirectory(self, "Project folder")
        if d:
            self.open(d)

    def open(self, folder):
        try:
            self.load(Project.load(folder))
        except (OSError, ValueError, KeyError) as e:
            self.error(f"Cannot open {folder}: {e}")

    def load(self, project):
        im = cv2.imread(str(project.image_path("top")), cv2.IMREAD_COLOR)
        if im is None:
            return self.error(f"Cannot read image {project.image_path('top')}")
        self.project, self.res, self.model, self.selected = project, None, None, None
        self.die.set_image(im)
        self.setWindowTitle(f"DeSiliconizer: {project.name}")
        for p in project.check_images():
            self.log(f"warning: {p}")
        self._layer_rows([])
        self.show_annotations()
        self._enable()
        self.msg.setText(f"{project.name}: {im.shape[1]} x {im.shape[0]} px. Press F5 to analyse.")

    def error(self, text):
        self.log(text)
        self.msg.setText(text)
        if QApplication.platformName() != "offscreen":
            QMessageBox.warning(self, "DeSiliconizer", text)

    def log(self, text):
        self.pages["Log"].appendPlainText(text)

    # -- background work ---------------------------------------------------------------
    def _start(self, fn, then):
        self.thread, self.worker = QThread(self), Worker(fn)
        self.worker.moveToThread(self.thread)
        self.thread.started.connect(self.worker.run)
        self.worker.progress.connect(self.on_progress)
        self._then = then                              # a bound method runs in the window's thread, a lambda would not
        self.worker.done.connect(self._finish, Qt.QueuedConnection)
        self._enable()
        self.thread.start()

    def _finish(self, r, err):
        self.thread.quit()
        self.thread.wait()
        self.thread = None
        self.bar.setValue(100 if not err else 0)
        self._enable()
        self.error(err) if err else self._then(r)

    def on_progress(self, stage, frac, text):
        if frac is not None and frac >= 0:
            self.bar.setValue(int(100 * frac))
        self.msg.setText(text or stage)
        if text:
            self.log(f"[{stage}] {text}")

    def cancel(self):
        self.worker.stop = True
        self.msg.setText("Cancelling...")

    def run(self):
        from ..pipeline import run
        from ..recon.model import build_model
        if self.project is None or self.thread:
            return

        def job(w):
            r = run(self.project, lambda f, s, t="": w.progress.emit(str(s), float(f), t or ""), lambda: w.stop)
            from ..backends import gds
            masks = gds.layer_masks(r)
            conf = (r.seg.conf * 255).astype(np.uint8)
            conf[0] = 0
            return r, build_model(r.design, r.logic), {**masks, "confidence": conf[r.seg.tiles]}
        self._start(job, self.show_result)

    def export(self, fpga=False):
        from ..output import write_all

        def job(w):
            return write_all(self.res, fpga=fpga, note=lambda s, t: w.progress.emit(s, -1.0, t))

        def then(ctx):
            for c in ctx.checks:
                self.log(f"{c.state}: {c.name}. {c.detail}")
            bad = [c for c in ctx.checks if c.state == "FAILED"]
            self.msg.setText(f"Written to {self.project.output}. " + (f"{len(bad)} of {len(ctx.checks)} checks failed, see Log." if bad else f"{len(ctx.checks)} checks passed or skipped."))
            self.code.setCurrentWidget(self.pages["Log"])
        self._start(job, then)

    def browse(self):
        from ..backends import Context, chipsim

        def job(w):
            chipsim.write(Context(self.res.design, self.res.logic, self.model, self.res), self.project.output)
            return self.project.output / "chipsim" / "index.html"

        def then(page):
            self.msg.setText(f"Written to {page}")
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(page)))
        self._start(job, then)

    # -- results -----------------------------------------------------------------------
    def show_result(self, out):
        from ..backends import net_names, spice, verilog
        self.res, self.model, masks = out
        r, d = self.res, self.res.design
        self.names = net_names(d)
        second = [SECOND] if "metal" in r.project.images else []
        if second:
            self.die.set_photo(SECOND, r.features.bgr)
        for n, m in masks.items():
            self.die.set_layer(n, m, LAYER_COLOURS[n])
        self.net_of_metal = np.full(len(r.raw.metal_stats), -1, int)
        self.net_of_tile = np.full(len(r.seg.stats), -1, int)
        for n in d.nets:
            self.net_of_metal[[i for i in n.metal if i < len(self.net_of_metal)]] = n.id
            self.net_of_tile[[i for i in n.tiles if i < len(self.net_of_tile)]] = n.id
        self.die.devices.set([(*b, DEVICE[t.type], t.ev.source != "image", f"M{t.id} {t.ev.conf:.2f}") for t in d.transistors for b in t.parts])
        self.die.issues.set([(*i.bbox, QColor(230, 40, 30), False, i.kind) for i in d.issues if len(i.bbox) == 4])
        self.die.blocks.set([(*b.bbox, QColor(20, 90, 220), False, b.name) for b in d.blocks])
        self._layer_rows(second + list(masks))
        self.blocks.clear()
        for b in d.blocks:
            it = QTreeWidgetItem([b.name, f"{b.ev.conf:.2f} {b.ev.source}"])
            it.setData(0, Qt.UserRole, b.bbox)
            for k, v in b.params.items():
                if k not in ("present", "rows", "cols"):
                    it.addChild(QTreeWidgetItem([f"{k}: {v}", ""]))
            self.blocks.addTopLevelItem(it)
        self.fill_issues()
        self.pages["Gate-level Verilog"].setPlainText(verilog.gate_level(d, self.model))
        self.pages["Inferred RTL"].setPlainText(verilog.rtl(d, self.model))
        self.pages["SPICE"].setPlainText(spice.netlist(d, r.project.um_per_px or 1.0))
        self.show_schematic(None)
        self._enable()
        t = sum(q.type == "pmos" for q in d.transistors)
        self.msg.setText(f"{t} PMOS + {len(d.transistors) - t} NMOS, {len(d.nets)} nets, {self.model.coverage:.0%} of signal nets explained, {len(d.issues)} open points")

    def fill_issues(self):
        self.issues.clear()
        if self.res:
            q = self.filter.text().lower()
            for i in self.res.design.issues:
                if q in (i.kind + i.text).lower():
                    it = QListWidgetItem(f"{i.kind.replace('_', ' ')}: {i.text}")
                    it.setData(Qt.UserRole, i)
                    self.issues.addItem(it)

    def show_schematic(self, net):
        """The whole schematic, or the neighbourhood of one net."""
        from ..backends.schematic import svg
        if not self.model:
            return
        m, nets = self.model, None
        if net is not None:
            uses = lambda n: {v for g in (m.comb.get(n), m.keep.get(n)) if g for c in g.on1 | g.on0 for v, _ in c}      # noqa: E731
            nets = {net} | uses(net) | {n for n in (*m.comb, *m.keep) if net in uses(n)}
        text = svg(self.res.design, m, nets, None if net is None else f"around {self.names[net]}")
        self.schem.set_svg(text, [*m.comb, *m.keep, *m.cuts])

    def go(self, box):
        if box is not None and len(box) == 4:
            self.die.go(box)

    def on_issue(self, i):
        self.go(i.bbox)
        if not i.bbox and i.refs:
            self.select_net(i.refs[0], zoom=True)
        self.msg.setText(i.text)

    def net_at(self, x, y):
        r = self.res
        h, w = r.raw.metal_lbl.shape
        if not (0 <= x < w and 0 <= y < h):
            return None
        m, t = r.raw.metal_lbl[int(y), int(x)], r.seg.tiles[int(y), int(x)]
        n = self.net_of_metal[m] if m else self.net_of_tile[t] if t else -1
        return int(n) if n >= 0 else None

    def select_at(self, x, y):
        d = self.res.design
        hit = [t for t in d.transistors if any(b[0] <= x <= b[2] and b[1] <= y <= b[3] for b in t.parts)]
        if hit:
            return self.select_transistor(hit[0].id)
        n = self.net_at(x, y)
        if n is None:
            self.selected = None
            self.die.show_net([])
            self.info.setHtml("<p>No net here.</p>")
        else:
            self.select_net(n)

    def _link(self, n):
        return f'<a href="net:{n}">{self.names.get(n, n)}</a>'

    def select_transistor(self, i):
        t = next(q for q in self.res.design.transistors if q.id == i)
        self.select_net(t.gate, keep_info=True)
        self.selected = ("transistor", i)
        um = self.project.um_per_px or 1.0
        self.info.setHtml(f"<h3>M{t.id} ({t.type.upper()})</h3><p>gate {self._link(t.gate)}<br>source {self._link(t.source)}<br>drain {self._link(t.drain)}</p>"
                          f"<p>W = {t.w * um:.1f}, L = {t.l * um:.1f} {'um' if self.project.um_per_px else 'px'}</p><p>Evidence: {t.ev.source}, confidence {t.ev.conf:.2f}<br>{t.ev.note}</p>")
        self.find_code(f"M{t.id} ", "SPICE")

    def select_net(self, n, keep_info=False, zoom=False):
        from ..backends.gds import polygons
        from ..recon.model import REASONS
        r, d, m = self.res, self.res.design, self.model
        net = next(q for q in d.nets if q.id == n)
        self.selected = ("net", n)
        polys, box = [], None
        if net.kind == "signal":
            boxes = [(r.raw.metal_lbl, i, r.raw.metal_stats[i]) for i in net.metal if i < len(r.raw.metal_stats)] + \
                    [(r.seg.tiles, i, r.seg.stats[i]) for i in net.tiles if i < len(r.seg.stats)]
            for lbl, i, (x, y, w, h, *_) in boxes[:600]:
                polys += [p + (x - 1, y - 1) for p in polygons(cv2.copyMakeBorder((lbl[y:y + h, x:x + w] == i).astype(np.uint8), 1, 1, 1, 1, cv2.BORDER_CONSTANT))]
            if polys:
                a = np.vstack(polys)
                box = (*a.min(0), *a.max(0))
        self.die.show_net(polys)
        if zoom:
            self.go(box)
        if keep_info:
            return
        g = [t for t in d.transistors if t.gate == n]
        c = [t for t in d.transistors if n in (t.source, t.drain)]
        role = "gate output" if n in m.comb else "storage node" if n in m.keep else "not explained: " + REASONS.get(m.cuts[n], m.cuts[n]) if n in m.cuts else net.kind if net.kind != "signal" else "internal node"
        lst = lambda q: ", ".join(f'<a href="tr:{t.id}">M{t.id}</a>' for t in q[:40]) or "none"            # noqa: E731
        fn = next((f"<p>{q.type}: {q.function}, confidence {q.ev.conf:.2f}</p>" for q in d.gates if q.output == n), "")
        ct = "".join(f"<li>{q.x:.0f}, {q.y:.0f}: {q.ev.source} {q.ev.conf:.2f}, {q.ev.note}</li>" for q in d.contacts if q.metal in set(net.metal))
        self.info.setHtml(f"<h3>{self.names[n]}</h3><p>{role}</p>{fn}<p>Drives gates of: {lst(g)}</p><p>Source or drain of: {lst(c)}</p><p>Contacts:</p><ul>{ct[:6000] or '<li>none</li>'}</ul>")
        if net.kind == "signal":
            self.show_schematic(n)
            self.find_code(self.names[n], "Gate-level Verilog")

    def find_code(self, word, page):
        e = self.pages[page]
        c = e.document().find(word, 0)
        if not c.isNull():
            c.movePosition(QTextCursor.StartOfLine)
            c.movePosition(QTextCursor.EndOfLine, QTextCursor.KeepAnchor)
            e.setTextCursor(c)
            e.centerCursor()

    def on_link(self, u):
        kind, i = u.split(":")
        if kind == "net":
            self.select_net(int(i), zoom=True)
        else:
            t = next(q for q in self.res.design.transistors if q.id == int(i))
            self.go(t.bbox)
            self.select_transistor(t.id)

    # -- annotations -------------------------------------------------------------------
    def set_tool(self, k):
        self.tool = k
        self.tools[k].setChecked(True)
        self.die.set_box_mode(k in ("sample", "metal", "outline"))
        self.msg.setText(next(t for n, _, t in TOOLS if n == k))

    def ask(self, title, options):
        v, ok = QInputDialog.getItem(self, title, title, options, 0, False)
        return v if ok else None

    def add(self, kind, entry):
        getattr(self.project.annotations, kind).append(entry)
        self.history = [*getattr(self, "history", []), kind]
        self.project.save()
        self.show_annotations()
        self.msg.setText("Saved. Press F5 to apply it to the result.")

    def undo(self):
        h = getattr(self, "history", [])
        if self.project and h:
            getattr(self.project.annotations, h.pop()).pop()
            self.project.save()
            self.show_annotations()
            self.msg.setText("Last annotation removed.")

    def on_click(self, x, y):
        if self.project is None:
            return
        if self.tool == "select":
            if self.res:
                self.select_at(x, y)
        elif self.tool == "region":
            v = self.ask("This region is", [f"{k}: {n}" for k, n in CLASS_NAMES.items()])
            if v:
                self.add("tiles", dict(x=int(x), y=int(y), cls=v.split(":")[0]))
        elif self.tool == "contact":
            v = self.ask("Metal and diffusion are here", ["connected by a contact", "not connected"])
            if v:
                self.add("contacts", dict(x=int(x), y=int(y), present=v.startswith("conn")))
        elif self.tool == "site":
            v = self.ask("The metal here is", ["a transistor gate", "a wire crossing diffusion"])
            if v:
                self.add("sites", dict(x=int(x), y=int(y), kind="gate" if "gate" in v else "cross"))
        elif self.tool == "name":
            v, ok = QInputDialog.getText(self, "Name net", "Net name")
            if ok and v.strip():
                self.add("nets", dict(x=int(x), y=int(y), name=v.strip()))

    def on_box(self, x0, y0, x1, y1):
        if self.project is None:
            return
        if self.tool == "sample":
            v = self.ask("The box shows", [f"{k}: {n}" for k, n in CLASS_NAMES.items()])
            if v:
                self.add("seeds", dict(box=[x0, y0, x1, y1], cls=v.split(":")[0]))
        elif self.tool == "metal":
            v = self.ask("Metal in the box", ["add missing metal", "cut the metal"])
            if v:
                self.add("metal", dict(box=[x0, y0, x1, y1], op=v.split()[0]))
        elif self.tool == "outline":               # along the middle of the box
            x, y = (x0 + x1) // 2, (y0 + y1) // 2
            self.add("outlines", dict(line=[x0, y, x1, y] if x1 - x0 >= y1 - y0 else [x, y0, x, y1]))

    def show_annotations(self):
        a, c = self.project.annotations, QColor(255, 140, 0)
        pt = lambda q: (q["x"] - 8, q["y"] - 8, q["x"] + 8, q["y"] + 8)                          # noqa: E731
        rows = [(*q["box"], c, False, q["cls"]) for q in a.seeds] + [(*q["box"], c, True, q["op"] + " metal") for q in a.metal]
        rows += [(*pt(q), c, False, q.get("cls") or q.get("kind") or q.get("name") or ("contact" if q.get("present") else "no contact"))
                 for q in (*a.tiles, *a.contacts, *a.sites, *a.nets)]
        rows += [(q["line"][0] - 3, q["line"][1] - 3, q["line"][2] + 3, q["line"][3] + 3, c, False, "outline") for q in a.outlines]
        self.die.manual.set(rows)

    def closeEvent(self, e):
        if self.thread:
            self.worker.stop = True
            self.thread.quit()
            self.thread.wait(20000)
        e.accept()


def main(project=None):
    app = QApplication.instance() or QApplication(sys.argv[:1])
    w = Window()
    w.show()
    if project:
        w.open(project)
    return app.exec()
