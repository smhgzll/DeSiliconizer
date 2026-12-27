"""Zoomable die view: image pyramid, translucent layers and vector overlays, drawn on demand."""
from __future__ import annotations

import cv2
import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QImage, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import QGraphicsItem, QGraphicsScene, QGraphicsView

TILE = 512
DEVICE = {"pmos": QColor(200, 40, 190), "nmos": QColor(20, 140, 50)}


class ImageItem(QGraphicsItem):
    """A large image as tiles at several scales; only visible tiles become pixmaps."""

    def __init__(self, img, z=0):
        super().__init__()
        self.setZValue(z)
        self.levels, self.cache = [img], {}
        while max(self.levels[-1].shape[:2]) > 1500:
            self.levels.append(cv2.resize(self.levels[-1], None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA))
        self.h, self.w = img.shape[:2]
        self.setFlag(QGraphicsItem.ItemUsesExtendedStyleOption)

    def boundingRect(self):
        return QRectF(0, 0, self.w, self.h)

    def _tile(self, lv, i, j):
        k = (lv, i, j)
        if k not in self.cache:
            if len(self.cache) > 600:
                self.cache.clear()
            t = np.ascontiguousarray(self.levels[lv][j * TILE:(j + 1) * TILE, i * TILE:(i + 1) * TILE])
            fmt = QImage.Format_BGR888 if t.shape[2] == 3 else QImage.Format_ARGB32
            self.cache[k] = QPixmap.fromImage(QImage(t.data, t.shape[1], t.shape[0], t.strides[0], fmt).copy())
        return self.cache[k]

    def paint(self, p, opt, _=None):
        scale = opt.levelOfDetailFromTransform(p.worldTransform())
        lv = int(np.clip(np.floor(-np.log2(max(scale, 1e-4))), 0, len(self.levels) - 1))
        f, r = 2 ** lv, opt.exposedRect
        p.setRenderHint(QPainter.SmoothPixmapTransform, scale < 3)
        for j in range(max(int(r.top() / f) // TILE, 0), int(r.bottom() / f) // TILE + 1):
            for i in range(max(int(r.left() / f) // TILE, 0), int(r.right() / f) // TILE + 1):
                if j * TILE < self.levels[lv].shape[0] and i * TILE < self.levels[lv].shape[1]:
                    m = self._tile(lv, i, j)
                    p.drawPixmap(QRectF(i * TILE * f, j * TILE * f, m.width() * f, m.height() * f), m, QRectF(m.rect()))


class BoxesItem(QGraphicsItem):
    """Many rectangles in one item, with a line width that stays readable at every zoom."""

    def __init__(self, bounds, z):
        super().__init__()
        self.bounds, self.rows = bounds, []
        self.setZValue(z)
        self.setFlag(QGraphicsItem.ItemUsesExtendedStyleOption)

    def set(self, rows):
        """rows: (x0, y0, x1, y1, QColor, dashed, label)"""
        self.rows = rows
        self.update()

    def boundingRect(self):
        return self.bounds

    def paint(self, p, opt, _=None):
        r = opt.exposedRect
        scale = opt.levelOfDetailFromTransform(p.worldTransform())
        for x0, y0, x1, y1, c, dash, label in self.rows:
            if x1 < r.left() or x0 > r.right() or y1 < r.top() or y0 > r.bottom():
                continue
            pen = QPen(c, 1.6)
            pen.setCosmetic(True)
            if dash:
                pen.setStyle(Qt.DashLine)
            p.setPen(pen)
            fill = QColor(c)
            fill.setAlpha(60)
            p.setBrush(QBrush(fill) if scale > 0.15 else Qt.NoBrush)
            p.drawRect(QRectF(x0, y0, x1 - x0, y1 - y0))
            if label and scale > 0.9:
                p.save()
                p.translate(x0, y0 - 2 / scale)
                p.scale(1 / scale, 1 / scale)
                p.drawText(0, 0, label)
                p.restore()


class DieView(QGraphicsView):
    clicked = Signal(float, float)
    boxed = Signal(int, int, int, int)
    moved = Signal(float, float)

    def __init__(self):
        super().__init__()
        self.setScene(QGraphicsScene(self))
        self.setBackgroundBrush(QColor(28, 32, 38))
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)
        self.setDragMode(QGraphicsView.ScrollHandDrag)
        self.setMouseTracking(True)
        self.box_mode, self._start, self._press = False, None, None
        self.layers, self.net_item = {}, None

    def set_image(self, bgr):
        self.scene().clear()
        self.layers, self.net_item = {}, None
        self.image = ImageItem(bgr)
        self.scene().addItem(self.image)
        self.setSceneRect(self.image.boundingRect())
        b = self.image.boundingRect()
        self.devices, self.issues, self.blocks, self.manual = (BoxesItem(b, z) for z in (20, 22, 21, 25))
        for i in (self.devices, self.issues, self.blocks, self.manual):
            self.scene().addItem(i)
        self.blocks.hide()
        self.fitInView(b, Qt.KeepAspectRatio)

    def set_photo(self, name, bgr):
        """A second photograph of the same place, over the first and below all overlays."""
        if name in self.layers:
            self.scene().removeItem(self.layers[name])
        self.layers[name] = q = ImageItem(bgr)
        q.setZValue(1)
        self.scene().addItem(q)

    def set_layer(self, name, mask, colour):
        """Translucent overlay from a boolean mask, or from 0..255 values as a confidence map."""
        if name in self.layers:
            self.scene().removeItem(self.layers[name])
        a = np.zeros((*mask.shape, 4), np.uint8)
        if colour is None:                             # low confidence red, high confidence clear
            a[..., 2], a[..., 1], a[..., 3] = 230, 40, np.where(mask > 0, 255 - mask, 0)
        else:
            a[mask] = (*colour[::-1], 255)
        a[..., :3] = (a[..., :3].astype(np.uint16) * a[..., 3:] // 255).astype(np.uint8)
        item = ImageItem(a, 5)
        item.setOpacity(0.5)
        item.hide()
        self.layers[name] = item
        self.scene().addItem(item)

    def show_net(self, polys):
        if self.net_item:
            self.scene().removeItem(self.net_item)
            self.net_item = None
        if not polys:
            return
        path = QPainterPath()
        for p in polys:
            path.moveTo(*map(float, p[0]))
            for q in p[1:]:
                path.lineTo(*map(float, q))
            path.closeSubpath()
        pen = QPen(QColor(255, 90, 0), 2)
        pen.setCosmetic(True)
        self.net_item = self.scene().addPath(path, pen, QBrush(QColor(255, 190, 0, 130)))
        self.net_item.setZValue(15)

    def go(self, box, margin=140):
        self.fitInView(QRectF(box[0] - margin, box[1] - margin, box[2] - box[0] + 2 * margin, box[3] - box[1] + 2 * margin), Qt.KeepAspectRatio)

    def wheelEvent(self, e):
        k = 1.0015 ** e.angleDelta().y()
        if 0.03 < self.transform().m11() * k < 40:
            self.scale(k, k)

    def set_box_mode(self, on):
        self.box_mode = on
        self.setDragMode(QGraphicsView.NoDrag if on else QGraphicsView.ScrollHandDrag)

    def mousePressEvent(self, e):
        self._press = e.position()
        if self.box_mode and e.button() == Qt.LeftButton:
            self._start = self.mapToScene(e.position().toPoint())
            self._rubber = self.scene().addRect(QRectF(self._start, self._start), QPen(QColor(255, 60, 60), 0))
            self._rubber.setZValue(50)
            return
        super().mousePressEvent(e)

    def mouseMoveEvent(self, e):
        q = self.mapToScene(e.position().toPoint())
        self.moved.emit(q.x(), q.y())
        if self._start is not None:
            self._rubber.setRect(QRectF(self._start, q).normalized())
            return
        super().mouseMoveEvent(e)

    def mouseReleaseEvent(self, e):
        q = self.mapToScene(e.position().toPoint())
        if self._start is not None:
            r = QRectF(self._start, q).normalized()
            self.scene().removeItem(self._rubber)
            self._start = None
            if r.width() > 3 and r.height() > 3:
                self.boxed.emit(int(r.left()), int(r.top()), int(r.right()), int(r.bottom()))
            return
        super().mouseReleaseEvent(e)
        if self._press is not None and (e.position() - self._press).manhattanLength() < 5 and e.button() == Qt.LeftButton:
            self.clicked.emit(q.x(), q.y())


class SchematicView(QGraphicsView):
    picked = Signal(int)

    def __init__(self):
        super().__init__()
        self.setScene(QGraphicsScene(self))
        self.setDragMode(QGraphicsView.ScrollHandDrag)
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)
        self.renderer, self.ids, self._press = None, [], None

    def set_svg(self, text, nets):
        from PySide6.QtSvg import QSvgRenderer
        from PySide6.QtSvgWidgets import QGraphicsSvgItem
        self.scene().clear()
        self.renderer, self.ids = QSvgRenderer(text.encode(), self), list(nets)
        item = QGraphicsSvgItem()
        item.setSharedRenderer(self.renderer)
        self.scene().addItem(item)
        self.setSceneRect(item.boundingRect())
        self.resetTransform()

    def wheelEvent(self, e):
        k = 1.0015 ** e.angleDelta().y()
        self.scale(k, k)

    def mousePressEvent(self, e):
        self._press = e.position()
        super().mousePressEvent(e)

    def mouseReleaseEvent(self, e):
        super().mouseReleaseEvent(e)
        if self.renderer is None or self._press is None or (e.position() - self._press).manhattanLength() > 5:
            return
        n = self.net_at(self.mapToScene(e.position().toPoint()))
        if n is not None:
            self.picked.emit(n)

    def net_at(self, q: QPointF):
        hit = [(b.width() * b.height(), n) for n in self.ids if self.renderer.elementExists(f"net{n}")
               for b in [self.renderer.transformForElement(f"net{n}").mapRect(self.renderer.boundsOnElement(f"net{n}"))] if b.contains(q)]
        return min(hit)[1] if hit else None
