"""Qt desktop app (PySide6): drag images or a folder in, see where the watermark was found, correct it by
hand if needed, batch-process with the local LaMa engine, review the results.

python -m doubao_wm.app [image or folder ...]"""

import os
import subprocess
import sys
import tempfile
import time
import traceback

from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import QLockFile, QObject, QRunnable, Qt, QThread, QThreadPool, Signal, Slot

from . import __version__, lama, pipeline
from . import settings as S
from .paths import user_root

IMAGE_FILTER = "图片 (*.jpg *.jpeg *.png *.webp *.bmp *.tif *.tiff);;所有文件 (*)"
STATUS_TEXT = {"pending": "待处理", "running": "处理中…", "done": "已去除", "fallback": "未检测到→右下角",
               "manual": "已去除（手动）", "skipped": "已跳过", "error": "出错"}
STATUS_COLOR = {"done": "#2e7d32", "manual": "#1565c0", "fallback": "#b26a00", "error": "#c62828",
                "skipped": "#777777"}
BOX_COLOR = {"auto": "#00e676", "fallback": "#ffb300", "manual": "#40c4ff"}
BOX_LABEL = {"auto": "自动检测", "fallback": "未检测到，默认位置", "manual": "手动框选"}
PREVIEW_MAX = 1600          # longest side of the preview copy of an image
CACHE_SIZE = 8              # preview pixmaps kept in memory


class Item:
    def __init__(self, path):
        self.path = path
        self.status = "pending"
        self.out = None          # result file (the existing one when skipped)
        self.info = None         # pipeline info of the last run
        self.error = None
        self.box = None          # manual (x, y, w, h) override in image pixels
        self.seconds = 0.0
        self.size = None         # (w, h) of the source
        self.thumb = None        # QIcon

    @property
    def name(self):
        return os.path.basename(self.path)


class ItemModel(QtCore.QAbstractTableModel):
    HEADERS = ("", "文件名", "尺寸", "状态", "用时")

    def __init__(self):
        super().__init__()
        self.items = []

    def rowCount(self, parent=None):
        return 0 if parent is not None and parent.isValid() else len(self.items)

    def columnCount(self, parent=None):
        return len(self.HEADERS)

    def headerData(self, section, orientation, role=Qt.DisplayRole):
        if orientation == Qt.Orientation.Horizontal and role == Qt.ItemDataRole.DisplayRole:
            return self.HEADERS[section]
        return None

    def data(self, index, role=Qt.DisplayRole):
        if not index.isValid():
            return None
        it, c, r = self.items[index.row()], index.column(), Qt.ItemDataRole
        if role == r.DisplayRole:
            if c == 1:
                return it.name
            if c == 2:
                return f"{it.size[0]}×{it.size[1]}" if it.size else ""
            if c == 3:
                text = STATUS_TEXT.get(it.status, it.status)
                return f"{text}：{it.error}" if it.error else text
            if c == 4:
                return f"{it.seconds:.1f} 秒" if it.seconds else ""
        elif role == r.DecorationRole and c == 0:
            return it.thumb
        elif role == r.ToolTipRole:
            return it.path if c == 1 else (it.out if c == 3 and it.out else None)
        elif role == r.ForegroundRole and c == 3:
            color = STATUS_COLOR.get(it.status)
            return QtGui.QColor(color) if color else None
        elif role == r.TextAlignmentRole and c in (2, 4):
            return Qt.AlignmentFlag.AlignCenter
        return None

    def add(self, items):
        if items:
            self.beginInsertRows(QtCore.QModelIndex(), len(self.items), len(self.items) + len(items) - 1)
            self.items.extend(items)
            self.endInsertRows()

    def remove_rows(self, rows):
        for r in sorted(rows, reverse=True):
            self.beginRemoveRows(QtCore.QModelIndex(), r, r)
            del self.items[r]
            self.endRemoveRows()

    def row_of(self, item):
        for i, it in enumerate(self.items):
            if it is item:
                return i
        return -1

    def update_item(self, item):
        r = self.row_of(item)
        if r >= 0:
            self.dataChanged.emit(self.index(r, 0), self.index(r, len(self.HEADERS) - 1))


# ---------------------------------------------------------------------------------------------
# background work
# ---------------------------------------------------------------------------------------------
class ThumbLoader(QRunnable):
    """Small icon + pixel size of one image, loaded on the thread pool."""

    class Signals(QObject):
        done = Signal(str, object)      # path, (QIcon, (w, h)) or None

    def __init__(self, path):
        super().__init__()
        self.path = path
        self.signals = ThumbLoader.Signals()

    def run(self):
        try:
            im, _ = pipeline.load_image(self.path)
            size = im.size
            im.thumbnail((150, 150))
            qimg = QtGui.QImage(im.tobytes(), im.width, im.height, im.width * 3,
                                QtGui.QImage.Format.Format_RGB888).copy()
            pix = QtGui.QPixmap.fromImage(qimg)
            pix.setDevicePixelRatio(2.0)       # crisp on HiDPI screens, 75 px otherwise
            self.signals.done.emit(self.path, (QtGui.QIcon(pix), size))
        except Exception:  # noqa: BLE001 - unreadable files stay in the list and fail when processed
            self.signals.done.emit(self.path, None)


class Worker(QThread):
    """Processes the queued items one by one; every result is handed back to the GUI thread as a dict."""

    item_started = Signal(int)
    item_done = Signal(int, dict)
    log = Signal(str)
    all_done = Signal()

    def __init__(self, jobs, cfg, parent=None):
        super().__init__(parent)
        self.jobs = jobs                  # [(row, path, manual box or None)]
        self.cfg = dict(cfg)
        self._cancelled = False

    def cancel(self):
        self._cancelled = True

    def run(self):
        log = self.log.emit
        try:
            dev = lama.warmup(self.cfg["device"], log)
            log(f"设备：{'CUDA 显卡' if dev == 'cuda' else 'CPU'}，共 {len(self.jobs)} 张")
        except Exception as e:  # noqa: BLE001
            log(f"模型加载失败：{e}")
            for row, _, _ in self.jobs:
                self.item_done.emit(row, {"status": "error", "out": None, "info": None,
                                          "error": f"模型加载失败：{e}", "seconds": 0.0})
            self.all_done.emit()
            return
        for row, path, box in self.jobs:
            if self._cancelled:
                break
            self.item_started.emit(row)
            t = time.time()
            res = {"status": "error", "out": None, "info": None, "error": None}
            try:
                dst = pipeline.output_path(path, self.cfg)
                if dst is None:
                    res.update(status="skipped",
                               out=pipeline.output_path(path, {**self.cfg, "on_exist": "overwrite"}))
                else:
                    info = pipeline.process_file(path, dst, self.cfg["threshold"], self.cfg["fallback"],
                                                 self.cfg["device"], log, box, self.cfg["jpeg_quality"])
                    res.update(status="manual" if box else ("done" if info["box"]["found"] else "fallback"),
                               out=info["dst"], info=info)
                    log(f"{STATUS_TEXT[res['status']]}  {os.path.basename(path)}    {pipeline.describe(info)}")
            except Exception as e:  # noqa: BLE001 - this file failed, the others go on
                res["error"] = str(e)
                log(f"出错  {os.path.basename(path)}：{e}")
            res["seconds"] = time.time() - t
            self.item_done.emit(row, res)
        self.all_done.emit()


# ---------------------------------------------------------------------------------------------
# widgets
# ---------------------------------------------------------------------------------------------
class Preview(QtWidgets.QGraphicsView):
    """Shows one image (original or result) with the watermark box; in manual mode a drag draws a new box."""

    box_drawn = Signal(object)           # (x, y, w, h) in image pixels, or None when the drag was too small

    def __init__(self):
        super().__init__()
        self.setScene(QtWidgets.QGraphicsScene(self))
        self.setBackgroundBrush(QtGui.QBrush(QtGui.QColor("#262626")))
        self.setRenderHints(QtGui.QPainter.RenderHint.SmoothPixmapTransform
                            | QtGui.QPainter.RenderHint.Antialiasing)
        self.setTransformationAnchor(QtWidgets.QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.pix = self.scene().addPixmap(QtGui.QPixmap())
        # box outline: a 1 px black line under 1 px coloured dashes (cosmetic pens: always 1 device pixel)
        self.halo = self.scene().addRect(QtCore.QRectF(), QtGui.QPen(QtGui.QColor(0, 0, 0, 120), 0))
        self.halo.setZValue(0.9)
        self.rect = self.scene().addRect(QtCore.QRectF(), QtGui.QPen(QtGui.QColor("#00e676"), 0, Qt.PenStyle.DashLine))
        self.rect.setZValue(1)
        self.temp = self.scene().addRect(QtCore.QRectF(),
                                         QtGui.QPen(QtGui.QColor(BOX_COLOR["manual"]), 0, Qt.PenStyle.DashLine),
                                         QtGui.QBrush(QtGui.QColor(64, 196, 255, 40)))
        self.temp.setZValue(2)
        for item in (self.halo, self.rect, self.temp):
            item.hide()
        self.manual_mode = False
        self.ratio = 1.0                # preview pixels per image pixel
        self.img_size = None            # (w, h) of the full image
        self._start = None
        self.setDragMode(QtWidgets.QGraphicsView.DragMode.ScrollHandDrag)
        self.setMinimumSize(320, 240)

    # ----- image -----
    def set_image(self, pixmap, img_size, refit=True):
        same = self.pix.pixmap().size() == pixmap.size() and not refit
        self.pix.setPixmap(pixmap)
        self.img_size = img_size
        self.ratio = pixmap.width() / img_size[0] if img_size and img_size[0] else 1.0
        self.scene().setSceneRect(QtCore.QRectF(0, 0, pixmap.width(), pixmap.height()))
        if not same:
            self.fit()

    def fit(self):
        if not self.pix.pixmap().isNull():
            self.fitInView(self.scene().sceneRect().adjusted(-12, -12, 12, 12), Qt.AspectRatioMode.KeepAspectRatio)
            self._redraw_box()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.fit()

    def wheelEvent(self, event):
        step = event.angleDelta().y() / 120.0
        if step and self.pix.pixmap() and 0.02 <= self.transform().m11() * 1.25 ** step <= 24:
            self.scale(1.25 ** step, 1.25 ** step)
            self._redraw_box()
        event.accept()

    # ----- box -----
    def set_box(self, box, kind, text=""):
        self._box = (box, kind, text) if box and self.img_size else None
        self._redraw_box()

    def _redraw_box(self):
        if not getattr(self, "_box", None):
            self.halo.hide()
            self.rect.hide()
            self.setToolTip("")
            return
        box, kind, text = self._box
        r = QtCore.QRectF(box[0] * self.ratio, box[1] * self.ratio, box[2] * self.ratio, box[3] * self.ratio)
        self.halo.setRect(r)
        self.rect.setPen(QtGui.QPen(QtGui.QColor(BOX_COLOR[kind]), 0, Qt.PenStyle.DashLine))
        self.rect.setRect(r)
        self.halo.show()
        self.rect.show()
        self.setToolTip(text)

    # ----- manual drawing -----
    def set_manual_mode(self, on):
        self.manual_mode = on
        self.temp.hide()
        self._start = None
        self.setDragMode(QtWidgets.QGraphicsView.DragMode.NoDrag if on
                         else QtWidgets.QGraphicsView.DragMode.ScrollHandDrag)
        self.setCursor(Qt.CursorShape.CrossCursor if on else Qt.CursorShape.ArrowCursor)

    def mousePressEvent(self, event):
        if self.manual_mode and event.button() == Qt.MouseButton.LeftButton and self.img_size:
            self._start = self._clamp(self.mapToScene(event.pos()))
            self.temp.setRect(QtCore.QRectF(self._start, self._start))
            self.temp.show()
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self.manual_mode and self._start is not None:
            p = self._clamp(self.mapToScene(event.pos()))
            self.temp.setRect(QtCore.QRectF(self._start, p).normalized())
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if self.manual_mode and self._start is not None:
            p = self._clamp(self.mapToScene(event.pos()))
            r = QtCore.QRectF(self._start, p).normalized()
            self._start = None
            self.temp.hide()
            if r.width() >= 6 and r.height() >= 4:
                self.box_drawn.emit(tuple(int(round(v / self.ratio)) for v in (r.x(), r.y(), r.width(), r.height())))
            else:
                self.box_drawn.emit(None)
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def _clamp(self, scene_pos):
        rect = self.sceneRect()
        return QtCore.QPointF(min(max(scene_pos.x(), rect.left()), rect.right()),
                              min(max(scene_pos.y(), rect.top()), rect.bottom()))


class MainWindow(QtWidgets.QMainWindow):
    def __init__(self, paths=()):
        super().__init__()
        self.cfg = S.load()
        self.model = ItemModel()
        self.worker = None
        self.cache = {}                 # path -> (QPixmap, (w, h))
        self.last_output = None
        self.hold = False               # "hold to see original" button is pressed
        self.shown_path = None
        self._save_timer = QtCore.QTimer(singleShot=True, interval=400)
        self._save_timer.timeout.connect(lambda: S.save(self.cfg))
        QThreadPool.globalInstance().setMaxThreadCount(4)
        self.setWindowTitle(f"豆包图片去水印 {__version__}")
        self.setAcceptDrops(True)
        self._build()
        self.table.selectionModel().currentRowChanged.connect(self._on_select)
        if self.cfg.get("window"):
            try:
                x, y, w, h = self.cfg["window"]
                self.setGeometry(int(x), int(y), max(900, int(w)), max(600, int(h)))
            except (TypeError, ValueError):
                pass
        self.log(f"豆包图片去水印 {__version__}  ·  修复引擎：本机 LaMa（无需联网）")
        self.add_paths(list(paths))
        self._refresh_buttons()

    # ------------------------------------------------------------------ UI construction
    def _build(self):
        # ---- left: task list ----
        self.table = QtWidgets.QTableView()
        self.table.setModel(self.model)
        h = self.table.horizontalHeader()
        h.setSectionResizeMode(0, QtWidgets.QHeaderView.ResizeMode.Fixed)
        h.setSectionResizeMode(1, QtWidgets.QHeaderView.ResizeMode.Stretch)
        h.setSectionResizeMode(3, QtWidgets.QHeaderView.ResizeMode.Stretch)
        h.setStretchLastSection(False)
        self.table.setColumnWidth(0, 92)
        self.table.setColumnWidth(2, 96)
        self.table.setColumnWidth(4, 72)
        self.table.verticalHeader().setDefaultSectionSize(84)
        self.table.verticalHeader().hide()
        self.table.setIconSize(QtCore.QSize(76, 76))
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QtWidgets.QAbstractItemView.SelectionMode.ExtendedSelection)
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setAlternatingRowColors(True)
        self.table.setShowGrid(False)
        self.table.setWordWrap(False)
        self.table.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.table.customContextMenuRequested.connect(self._table_menu)
        buttons = QtWidgets.QHBoxLayout()
        for text, slot in (("添加图片…", self.pick_files), ("添加文件夹…", self.pick_folder),
                           ("重试选中", self.retry_selected), ("移除", self.remove_selected), ("清空", self.clear_all)):
            b = QtWidgets.QPushButton(text)
            b.clicked.connect(slot)
            buttons.addWidget(b)
        buttons.addStretch(1)
        page = QtWidgets.QWidget()
        pv = QtWidgets.QVBoxLayout(page)
        pv.setContentsMargins(0, 0, 0, 0)
        pv.addWidget(self.table, 1)
        pv.addLayout(buttons)
        self.empty_hint = QtWidgets.QLabel("把图片或文件夹拖到这里\n\n或点「添加图片…」「添加文件夹…」\n\n"
                                           "支持 jpg / png / webp / bmp / tif，整个文件夹可以一次处理")
        self.empty_hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.empty_hint.setStyleSheet("color:#8a8a8a; font-size:14px;")
        self.left_stack = QtWidgets.QStackedWidget()
        self.left_stack.addWidget(self.empty_hint)
        self.left_stack.addWidget(page)
        self.model.rowsInserted.connect(lambda *_: self._stack_update())
        self.model.rowsRemoved.connect(lambda *_: self._stack_update())

        # ---- centre: preview + toolbar ----
        self.preview = Preview()
        self.preview.box_drawn.connect(self._on_box_drawn)
        bar = QtWidgets.QHBoxLayout()
        self.btn_original = QtWidgets.QToolButton(text="显示原图", checkable=True)
        self.btn_original.toggled.connect(lambda _: self._refresh_view())
        self.btn_hold = QtWidgets.QToolButton(text="按住看原图")
        self.btn_hold.pressed.connect(lambda: self._set_hold(True))
        self.btn_hold.released.connect(lambda: self._set_hold(False))
        self.chk_box = QtWidgets.QCheckBox("显示处理区域")
        self.chk_box.setChecked(self.cfg["show_box"])
        self.chk_box.toggled.connect(self._toggle_box)
        self.btn_manual = QtWidgets.QToolButton(text="手动框选", checkable=True, toolTip="在图片上拖出一个框，按这个框处理")
        self.btn_manual.toggled.connect(self._toggle_manual)
        self.btn_auto = QtWidgets.QToolButton(text="恢复自动检测", toolTip="清除手动框选")
        self.btn_auto.clicked.connect(self._reset_box)
        self.btn_fit = QtWidgets.QToolButton(text="适合窗口")
        self.btn_fit.clicked.connect(self.preview.fit)
        self.btn_reveal = QtWidgets.QToolButton(text="打开所在文件夹")
        self.btn_reveal.clicked.connect(self.reveal_current)
        for w in (self.btn_original, self.btn_hold, self.chk_box, self.btn_manual, self.btn_auto, self.btn_fit, self.btn_reveal):
            bar.addWidget(w)
        bar.addStretch(1)
        centre = QtWidgets.QWidget()
        cv = QtWidgets.QVBoxLayout(centre)
        cv.setContentsMargins(0, 0, 0, 0)
        cv.addLayout(bar)
        cv.addWidget(self.preview, 1)

        self.splitter = QtWidgets.QSplitter(Qt.Orientation.Horizontal)
        self.splitter.addWidget(self.left_stack)
        self.splitter.addWidget(centre)
        self.splitter.setStretchFactor(0, 0)
        self.splitter.setStretchFactor(1, 1)
        self.splitter.setSizes([420, 860])

        # ---- bottom: run controls ----
        run = QtWidgets.QHBoxLayout()
        self.btn_start = QtWidgets.QPushButton("开始处理")
        self.btn_start.setMinimumHeight(36)
        self.btn_start.setMinimumWidth(150)
        self.btn_start.clicked.connect(self.start)
        self.btn_cancel = QtWidgets.QPushButton("取消")
        self.btn_cancel.setEnabled(False)
        self.btn_cancel.clicked.connect(self.cancel)
        self.btn_open = QtWidgets.QPushButton("打开输出文件夹")
        self.btn_open.clicked.connect(self.open_output)
        self.btn_log = QtWidgets.QToolButton(text="日志", checkable=True)
        self.btn_log.toggled.connect(lambda on: self.dock_log.setVisible(on))
        self.btn_settings = QtWidgets.QToolButton(text="设置", checkable=True, checked=True)
        self.btn_settings.toggled.connect(lambda on: self.dock_settings.setVisible(on))
        self.progress = QtWidgets.QProgressBar()
        self.progress.setFixedWidth(240)
        self.run_status = QtWidgets.QLabel("")
        for w in (self.btn_start, self.btn_cancel, self.btn_open, self.btn_log, self.btn_settings,
                  self.progress, self.run_status):
            run.addWidget(w)
        run.setStretchFactor(self.run_status, 1)
        run_bar = QtWidgets.QWidget()
        run_bar.setLayout(run)

        # ---- docks ----
        self.dock_settings = QtWidgets.QDockWidget("设置")
        self.dock_settings.setWidget(self._build_settings())
        self.dock_settings.setFeatures(QtWidgets.QDockWidget.DockWidgetFeature.DockWidgetMovable)
        self.dock_settings.setMinimumWidth(360)
        self.dock_log = QtWidgets.QDockWidget("日志")
        self.log_view = QtWidgets.QPlainTextEdit(readOnly=True, maximumBlockCount=5000)
        self.log_view.setPlaceholderText("处理日志")
        self.dock_log.setWidget(self.log_view)
        self.dock_log.setFeatures(QtWidgets.QDockWidget.DockWidgetFeature.DockWidgetMovable)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, self.dock_settings)
        self.addDockWidget(Qt.DockWidgetArea.BottomDockWidgetArea, self.dock_log)
        self.dock_log.hide()

        outer = QtWidgets.QVBoxLayout()
        outer.setContentsMargins(8, 8, 8, 8)
        outer.addWidget(self.splitter, 1)
        outer.addWidget(run_bar)
        root = QtWidgets.QWidget()
        root.setLayout(outer)
        self.setCentralWidget(root)
        self.resize(1320, 840)
        self._stack_update()

    def _build_settings(self):
        w = QtWidgets.QWidget()
        form = QtWidgets.QVBoxLayout(w)
        form.setContentsMargins(8, 8, 8, 8)
        form.setSpacing(10)

        def group(title):
            box = QtWidgets.QGroupBox(title)
            g = QtWidgets.QFormLayout(box)
            g.setLabelAlignment(Qt.AlignmentFlag.AlignLeft)
            g.setHorizontalSpacing(12)
            g.setVerticalSpacing(8)
            form.addWidget(box)
            return g

        cfg = self.cfg
        # detection
        g = group("找水印")
        self.sld_threshold = QtWidgets.QSlider(Qt.Orientation.Horizontal, minimum=30, maximum=60,
                                               value=int(round(cfg["threshold"] * 100)))
        self.lbl_threshold = QtWidgets.QLabel(f"{cfg['threshold']:.2f}")
        self.sld_threshold.valueChanged.connect(self._set_threshold)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(self.sld_threshold, 1)
        row.addWidget(self.lbl_threshold)
        th = QtWidgets.QWidget()
        th.setLayout(row)
        g.addRow("检测阈值（漏检调低）", th)
        self.chk_fallback = QtWidgets.QCheckBox("没检测到时按右下角处理")
        self.chk_fallback.setChecked(cfg["fallback"])
        self.chk_fallback.toggled.connect(lambda v: self._set("fallback", bool(v)))
        g.addRow("", self.chk_fallback)
        # output
        g = group("输出")
        self.cmb_out = QtWidgets.QComboBox()
        self.cmb_out.addItems(["原图旁的「去水印」子文件夹", "指定文件夹"])
        self.cmb_out.setCurrentIndex(1 if cfg["output_mode"] == "custom" else 0)
        self.cmb_out.currentIndexChanged.connect(lambda i: self._set("output_mode", "custom" if i else "beside"))
        g.addRow("位置", self.cmb_out)
        row = QtWidgets.QHBoxLayout()
        self.btn_out_dir = QtWidgets.QPushButton("选择…")
        self.btn_out_dir.clicked.connect(self.pick_output)
        self.lbl_out_dir = QtWidgets.QLabel(cfg["output_dir"] or "（未选择）")
        self.lbl_out_dir.setStyleSheet("color:#666;")
        row.addWidget(self.btn_out_dir)
        row.addWidget(self.lbl_out_dir, 1)
        od = QtWidgets.QWidget()
        od.setLayout(row)
        g.addRow("", od)
        self.cmb_naming = QtWidgets.QComboBox()
        self.cmb_naming.addItems(["文件名不变", "文件名 + 后缀"])
        self.cmb_naming.setCurrentIndex(1 if cfg["naming"] == "suffix" else 0)
        self.cmb_naming.currentIndexChanged.connect(lambda i: self._set("naming", "suffix" if i else "keep"))
        g.addRow("文件名", self.cmb_naming)
        self.edt_suffix = QtWidgets.QLineEdit(cfg["suffix"], maxLength=40)
        self.edt_suffix.textChanged.connect(lambda t: self._set("suffix", t))
        g.addRow("后缀", self.edt_suffix)
        self.cmb_format = QtWidgets.QComboBox()
        self.cmb_format.addItems(["保持原格式", "PNG", "JPG"])
        self.cmb_format.setCurrentIndex({"keep": 0, "png": 1, "jpg": 2}[cfg["format"]])
        self.cmb_format.currentIndexChanged.connect(lambda i: self._set("format", ("keep", "png", "jpg")[i]))
        g.addRow("格式", self.cmb_format)
        self.sld_quality = QtWidgets.QSlider(Qt.Orientation.Horizontal, minimum=60, maximum=100, value=cfg["jpeg_quality"])
        self.lbl_quality = QtWidgets.QLabel(str(cfg["jpeg_quality"]))
        self.sld_quality.valueChanged.connect(self._set_quality)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(self.sld_quality, 1)
        row.addWidget(self.lbl_quality)
        qh = QtWidgets.QWidget()
        qh.setLayout(row)
        g.addRow("JPG 质量", qh)
        self.cmb_exist = QtWidgets.QComboBox()
        self.cmb_exist.addItems(["跳过", "覆盖", "自动编号"])
        self.cmb_exist.setCurrentIndex(("skip", "overwrite", "number").index(cfg["on_exist"]))
        self.cmb_exist.currentIndexChanged.connect(lambda i: self._set("on_exist", ("skip", "overwrite", "number")[i]))
        g.addRow("输出已存在时", self.cmb_exist)
        self.chk_recursive = QtWidgets.QCheckBox("添加文件夹时包含子文件夹")
        self.chk_recursive.setChecked(cfg["recursive"])
        self.chk_recursive.toggled.connect(lambda v: self._set("recursive", bool(v)))
        g.addRow("", self.chk_recursive)
        # engine
        g = group("修复")
        self.cmb_device = QtWidgets.QComboBox()
        self.cmb_device.addItems(["自动", "CPU", "CUDA 显卡（NVIDIA）"])
        self.cmb_device.setCurrentIndex(("auto", "cpu", "cuda").index(cfg["device"]))
        self.cmb_device.currentIndexChanged.connect(lambda i: self._set("device", ("auto", "cpu", "cuda")[i]))
        g.addRow("LaMa 运行设备", self.cmb_device)
        hint = QtWidgets.QLabel("本机 LaMa 引擎，无需联网。每张约 2~5 秒。\n水印压在复杂细节上时，补出的区域会偏模糊。")
        hint.setWordWrap(True)
        hint.setStyleSheet("color:#777;")
        g.addRow("", hint)
        form.addStretch(1)
        reset = QtWidgets.QPushButton("恢复默认设置")
        reset.clicked.connect(self.reset_settings)
        form.addWidget(reset)
        self._sync_settings()
        return w

    # ------------------------------------------------------------------ settings
    def _set(self, key, value):
        self.cfg[key] = value
        self._sync_settings()
        self._save_timer.start()

    def _set_threshold(self, v):
        self.cfg["threshold"] = v / 100.0
        self.lbl_threshold.setText(f"{self.cfg['threshold']:.2f}")
        self._save_timer.start()

    def _set_quality(self, v):
        self.cfg["jpeg_quality"] = int(v)
        self.lbl_quality.setText(str(v))
        self._save_timer.start()

    def _sync_settings(self):
        """Make the widgets show cfg (also after programmatic changes) and enable what applies."""
        cfg = self.cfg
        with QtCore.QSignalBlocker(self.cmb_out), QtCore.QSignalBlocker(self.cmb_naming), \
                QtCore.QSignalBlocker(self.cmb_format), QtCore.QSignalBlocker(self.cmb_exist), \
                QtCore.QSignalBlocker(self.cmb_device), QtCore.QSignalBlocker(self.sld_threshold), \
                QtCore.QSignalBlocker(self.sld_quality), QtCore.QSignalBlocker(self.chk_fallback), \
                QtCore.QSignalBlocker(self.chk_recursive), QtCore.QSignalBlocker(self.edt_suffix):
            self.cmb_out.setCurrentIndex(1 if cfg["output_mode"] == "custom" else 0)
            self.cmb_naming.setCurrentIndex(1 if cfg["naming"] == "suffix" else 0)
            self.cmb_format.setCurrentIndex({"keep": 0, "png": 1, "jpg": 2}[cfg["format"]])
            self.cmb_exist.setCurrentIndex(("skip", "overwrite", "number").index(cfg["on_exist"]))
            self.cmb_device.setCurrentIndex(("auto", "cpu", "cuda").index(cfg["device"]))
            self.sld_threshold.setValue(int(round(cfg["threshold"] * 100)))
            self.sld_quality.setValue(int(cfg["jpeg_quality"]))
            self.chk_fallback.setChecked(bool(cfg["fallback"]))
            self.chk_recursive.setChecked(bool(cfg["recursive"]))
            self.edt_suffix.setText(cfg["suffix"])
        self.lbl_threshold.setText(f"{cfg['threshold']:.2f}")
        self.lbl_quality.setText(str(cfg["jpeg_quality"]))
        self.lbl_out_dir.setText(cfg["output_dir"] or "（未选择）")
        self.lbl_out_dir.setToolTip(cfg["output_dir"])
        self.btn_out_dir.setEnabled(cfg["output_mode"] == "custom")
        self.edt_suffix.setEnabled(cfg["naming"] == "suffix")
        self.lbl_quality.setEnabled(cfg["format"] != "png")

    def reset_settings(self):
        keep = self.cfg["window"]
        self.cfg.clear()
        self.cfg.update(S.DEFAULTS)
        self.cfg["window"] = keep
        self._rebuild_settings()
        self._save_timer.start()

    def _rebuild_settings(self):
        old = self.dock_settings.widget()
        self.dock_settings.setWidget(self._build_settings())
        old.deleteLater()
        self._refresh_buttons()

    def pick_output(self):
        d = QtWidgets.QFileDialog.getExistingDirectory(self, "输出到哪个文件夹", self.cfg["output_dir"] or "")
        if d:
            self._set("output_dir", d)
            self.cmb_out.setCurrentIndex(1)

    # ------------------------------------------------------------------ input list
    def _stack_update(self):
        self.left_stack.setCurrentIndex(1 if self.model.rowCount() else 0)
        self._refresh_buttons()

    def pick_files(self):
        files, _ = QtWidgets.QFileDialog.getOpenFileNames(self, "选择图片", "", IMAGE_FILTER)
        self.add_paths(files)

    def pick_folder(self):
        d = QtWidgets.QFileDialog.getExistingDirectory(self, "选择文件夹")
        self.add_paths([d] if d else [])

    def add_paths(self, paths):
        have = {it.path for it in self.model.items}
        new = []
        for p in paths:
            if os.path.isdir(p):
                new += [Item(f) for f in pipeline.collect_inputs([p], self.cfg["recursive"], self.log)
                        if f not in have and not any(i.path == f for i in new)]
            elif p and os.path.isfile(p):
                q = os.path.normpath(p)
                if q not in have and not any(i.path == q for i in new):
                    new.append(Item(q))
        if not new:
            return
        for it in new:
            loader = ThumbLoader(it.path)
            loader.signals.done.connect(self._on_thumb)
            QThreadPool.globalInstance().start(loader)
        self.model.add(new)
        self.table.setCurrentIndex(self.model.index(len(self.model.items) - len(new), 1))
        self.log(f"添加了 {len(new)} 张图片")

    @Slot(str, object)
    def _on_thumb(self, path, payload):
        for it in self.model.items:
            if it.path == path:
                if payload:
                    it.thumb, it.size = payload
                self.model.update_item(it)
                if self.model.row_of(it) == self.table.currentIndex().row():
                    self._refresh_view()

    def remove_selected(self):
        rows = sorted({i.row() for i in self.table.selectionModel().selectedRows()}, reverse=True)
        if not rows:
            return
        if self.worker and self.worker.isRunning():
            self.log("处理中不能移除，请先取消")
            return
        self.model.remove_rows(rows)
        n = self.model.rowCount()
        self.table.setCurrentIndex(self.model.index(min(rows[0], n - 1), 1) if n else QtCore.QModelIndex())

    def clear_all(self):
        if self.worker and self.worker.isRunning():
            self.log("处理中不能清空，请先取消")
            return
        self.model.remove_rows(list(range(self.model.rowCount())))
        self.cache.clear()

    def retry_selected(self):
        for i in self.table.selectionModel().selectedRows():
            it = self.model.items[i.row()]
            it.status, it.info, it.error, it.seconds = "pending", None, None, 0.0
            self.model.update_item(it)
        self._refresh_buttons()
        self._refresh_view()

    def _table_menu(self, pos):
        index = self.table.indexAt(pos)
        if not index.isValid():
            return
        it = self.model.items[index.row()]
        menu = QtWidgets.QMenu(self)

        def redo():
            it.status, it.info, it.error, it.seconds = "pending", None, None, 0.0
            self.model.update_item(it)
            self._refresh_buttons()
            self._refresh_view()

        menu.addAction("重新处理这张").triggered.connect(lambda _: redo())
        menu.addAction("打开原图位置").triggered.connect(lambda _: reveal(it.path))
        if it.out:
            menu.addAction("打开结果位置").triggered.connect(lambda _: reveal(it.out))
        menu.addAction("移除").triggered.connect(self.remove_selected)
        menu.exec(self.table.viewport().mapToGlobal(pos))

    # ------------------------------------------------------------------ preview
    def current(self):
        r = self.table.currentIndex().row()
        return self.model.items[r] if 0 <= r < self.model.rowCount() else None

    def _pixmap(self, path):
        if path in self.cache:
            pm = self.cache.pop(path)
            self.cache[path] = pm
            return pm
        im, _ = pipeline.load_image(path)
        size = im.size
        im.thumbnail((PREVIEW_MAX, PREVIEW_MAX))
        qimg = QtGui.QImage(im.tobytes(), im.width, im.height, im.width * 3, QtGui.QImage.Format.Format_RGB888).copy()
        pm = (QtGui.QPixmap.fromImage(qimg), size)
        self.cache[path] = pm
        while len(self.cache) > CACHE_SIZE:
            self.cache.pop(next(iter(self.cache)))
        return pm

    def _on_select(self, current, _previous=None):
        self._refresh_view()

    def _refresh_view(self):
        it = self.current()
        if it is None:
            self.preview.pix.setPixmap(QtGui.QPixmap())
            self.preview.set_box(None, "auto")
            self.set_info("")
            self.shown_path = None
            return
        has_result = it.out is not None
        self.btn_original.setEnabled(has_result)
        self.btn_hold.setEnabled(has_result)
        want_original = not has_result or self.hold or self.btn_original.isChecked()
        path = it.path if want_original else it.out
        try:
            pm, size = self._pixmap(path)
        except Exception as e:  # noqa: BLE001 - show the picture as unavailable, keep the app usable
            self.set_info(f"无法显示：{e}")
            return
        self.shown_path = path
        self.preview.set_image(pm, size, refit=False)
        self._refresh_box(it)
        self.btn_original.setText("显示结果" if (has_result and not want_original) else "显示原图")
        parts = [f"{it.size[0]}×{it.size[1]}" if it.size else "", "原图" if want_original else "结果"]
        if it.info:
            parts.append(pipeline.describe(it.info))
        elif it.status == "skipped":
            parts.append("输出已存在，已跳过")
        elif it.status == "error":
            parts.append(it.error or "")
        elif it.box:
            parts.append("手动框选，待处理")
        self.set_info("  ·  ".join(p for p in parts if p))

    def set_info(self, text):
        """Per-image details go to the status bar, where long lines have room."""
        self.statusBar().showMessage(text)

    def _refresh_box(self, it):
        if it.box:
            self.preview.set_box(it.box, "manual", BOX_LABEL["manual"])
        elif it.info:
            b = it.info["box"]
            kind = "manual" if b.get("manual") else ("auto" if b.get("found") else "fallback")
            text = BOX_LABEL[kind] + (f"  score {b['score']:.2f}" if b.get("score") is not None else "")
            self.preview.set_box((b["x"], b["y"], b["w"], b["h"]), kind, text)
        else:
            self.preview.set_box(None, "auto")

    def _set_hold(self, on):
        self.hold = on
        self._refresh_view()

    def _toggle_box(self, on):
        self._set("show_box", bool(on))
        it = self.current()
        if it is not None:
            if on:
                self._refresh_box(it)
            else:
                self.preview.set_box(None, "auto")

    def _toggle_manual(self, on):
        self.preview.set_manual_mode(on)
        it = self.current()
        if on and it is not None:
            self.log("手动框选：在图片上拖出一个框住水印的矩形，然后点「开始处理」")

    def _on_box_drawn(self, box):
        it = self.current()
        if it is None:
            return
        if box is None:
            self.log("框太小，请在图片上拖出一个更大的矩形")
            return
        it.box, it.info, it.error, it.seconds = box, None, None, 0.0
        it.status, it.out = "pending", None
        self.model.update_item(it)
        self._refresh_buttons()
        self._refresh_view()
        self.log(f"已记录手动框选：{it.name}  位置=({box[0]},{box[1]})  大小={box[2]}x{box[3]}")

    def _reset_box(self):
        it = self.current()
        if it is not None and it.box:
            it.box, it.info, it.error, it.seconds = None, None, None, 0.0
            it.status, it.out = "pending", None
            self.model.update_item(it)
            self._refresh_buttons()
            self._refresh_view()
            self.log(f"已恢复自动检测：{it.name}")

    # ------------------------------------------------------------------ processing
    def _pending_count(self):
        return sum(1 for it in self.model.items if it.status == "pending")

    def _refresh_buttons(self):
        n = self._pending_count()
        running = bool(self.worker and self.worker.isRunning())
        self.btn_start.setText("处理中…" if running else (f"开始处理（{n} 张）" if n else "开始处理"))
        self.btn_start.setEnabled(not running and n > 0)
        self.btn_cancel.setEnabled(running)

    def start(self):
        if self.worker and self.worker.isRunning():
            return
        jobs = [(r, it.path, it.box) for r, it in enumerate(self.model.items) if it.status == "pending"]
        if not jobs:
            return
        self.btn_manual.setChecked(False)
        self.progress.setRange(0, len(jobs))
        self.progress.setValue(0)
        self.run_status.setText(f"0 / {len(jobs)}")
        self.worker = Worker(jobs, self.cfg, self)
        self.worker.item_started.connect(self._on_started)
        self.worker.item_done.connect(self._on_done)
        self.worker.log.connect(self.log)
        self.worker.all_done.connect(self._on_all_done)
        self.worker.start()
        self._refresh_buttons()

    def cancel(self):
        if self.worker and self.worker.isRunning():
            self.worker.cancel()
            self.run_status.setText("正在取消（当前这张完成后停止）…")

    @Slot(int)
    def _on_started(self, row):
        it = self.model.items[row]
        it.status = "running"
        self.model.update_item(it)

    @Slot(int, dict)
    def _on_done(self, row, res):
        it = self.model.items[row]
        for k in ("status", "out", "info", "error", "seconds"):
            setattr(it, k, res.get(k))
        self.model.update_item(it)
        if it.out:
            self.last_output = os.path.dirname(it.out)
            self.cache.pop(it.out, None)
        self.progress.setValue(self.progress.value() + 1)
        self.run_status.setText(f"{self.progress.value()} / {self.progress.maximum()}")
        if row == self.table.currentIndex().row():
            self._refresh_view()
        self._refresh_buttons()

    @Slot()
    def _on_all_done(self):
        c = {s: sum(1 for it in self.model.items if it.status == s) for s in ("done", "manual", "fallback", "skipped", "error", "pending")}
        parts = [f"去除 {c['done'] + c['manual']} 张"]
        if c["fallback"]:
            parts.append(f"未检测到 {c['fallback']} 张（已按右下角处理）")
        if c["skipped"]:
            parts.append(f"跳过 {c['skipped']} 张")
        if c["error"]:
            parts.append(f"出错 {c['error']} 张")
        if c["pending"]:
            parts.append(f"未处理 {c['pending']} 张")
        text = "完成：" + "，".join(parts)
        self.run_status.setText(text)
        self.log(text)
        self._refresh_buttons()

    # ------------------------------------------------------------------ folders
    def open_output(self):
        it = self.current()
        target = (os.path.dirname(it.out) if it and it.out else
                  self.last_output or (self.cfg["output_dir"] if self.cfg["output_mode"] == "custom" else None))
        if target and os.path.isdir(target):
            open_folder(target)
        else:
            self.run_status.setText("还没有输出文件夹")

    def reveal_current(self):
        it = self.current()
        if it:
            reveal((it.out or it.path))

    # ------------------------------------------------------------------ misc
    def log(self, text):
        self.log_view.appendPlainText(text)
        if text.startswith("出错") and not self.dock_log.isVisible():
            self.btn_log.setChecked(True)       # errors are easy to miss; show the log

    def dragEnterEvent(self, event):
        if any(u.isLocalFile() for u in event.mimeData().urls()):
            event.acceptProposedAction()

    def dropEvent(self, event):
        self.add_paths([u.toLocalFile() for u in event.mimeData().urls() if u.isLocalFile()])
        event.acceptProposedAction()

    def closeEvent(self, event):
        if self.worker and self.worker.isRunning():
            if QtWidgets.QMessageBox.question(self, "正在处理", "还在处理图片，确定要退出吗？") \
                    != QtWidgets.QMessageBox.StandardButton.Yes:
                event.ignore()
                return
            self.worker.cancel()
            self.worker.wait(5000)
        g = self.geometry()
        self.cfg["window"] = [g.x(), g.y(), g.width(), g.height()]
        S.save(self.cfg)
        event.accept()


def open_folder(path):
    path = os.path.normpath(path)
    try:
        if sys.platform == "win32":
            os.startfile(path)  # noqa: S606
        elif sys.platform == "darwin":
            subprocess.Popen(["open", path])
        else:
            subprocess.Popen(["xdg-open", path])
    except OSError:
        pass


def reveal(path):
    """Show the file in its folder (Explorer / Finder with the file selected)."""
    try:
        if sys.platform == "win32":
            subprocess.Popen(["explorer", f"/select,{os.path.normpath(path)}"])
        elif sys.platform == "darwin":
            subprocess.Popen(["open", "-R", path])
        else:
            subprocess.Popen(["xdg-open", os.path.dirname(os.path.abspath(path))])
    except OSError:
        pass


def install_excepthook():
    def hook(exc_type, exc, tb):
        text = "".join(traceback.format_exception(exc_type, exc, tb))
        try:
            with open(os.path.join(user_root(), "error.log"), "a", encoding="utf-8") as f:
                f.write(text + "\n")
        except OSError:
            pass
        QtWidgets.QMessageBox.critical(None, "程序出错", f"出现未处理的错误，详情已写入 error.log：\n\n{exc}")
    sys.excepthook = hook


def selftest():
    """Headless end-to-end check of the packaged app: window -> list -> processing -> output file.
    Exit code 0 on success; the transcript is written to selftest.log next to the executable
    (a windowed exe has no console). Used by build-windows-portable.yml and by `python -m doubao_wm.app --selftest`."""
    import numpy as np
    from PIL import Image

    from . import detect

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    os.environ["DOUBAO_WM_SETTINGS"] = os.path.join(tempfile.gettempdir(), "doubao-wm-selftest-settings.json")
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    lines = []
    log_path = os.path.join(user_root(), "selftest.log")
    if not os.environ.get("DWM_ENTRY_TRACE"):      # started by python -m: gui_entry.py did not reset the file
        try:
            os.remove(log_path)
        except OSError:
            pass

    def say(text):
        lines.append(text)
        try:                                        # written as we go, so a hung or killed run still shows its progress
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(text + "\n")
        except OSError:
            pass
        try:
            print(text)
        except Exception:  # noqa: BLE001 - no console in a windowed build
            pass

    def spin(seconds):
        end = time.time() + seconds
        while time.time() < end:
            app.processEvents()
            time.sleep(0.01)

    def pump_until(pred, timeout=300):
        end = time.time() + timeout
        while not pred() and time.time() < end:
            app.processEvents()
            time.sleep(0.01)
        spin(0.3)
        return pred()

    code = 1
    try:
        tmp = tempfile.mkdtemp(prefix="dwm-selftest-")
        # a paper-like background with the watermark glyphs pasted at the standard corner
        rng = np.random.default_rng(0)
        bg = np.clip(232 + rng.normal(0, 2.5, (1773, 1330, 3)), 0, 255).astype(np.uint8)
        tpl = np.asarray(Image.open(detect.TEMPLATE_PATH).convert("L")).astype(np.float32) / 255.0
        th, tw = tpl.shape
        region = bg[1701:1701 + th, 1094:1094 + tw].astype(np.float32)
        a = 0.22 * tpl[..., None]
        bg[1701:1701 + th, 1094:1094 + tw] = np.clip(region * (1 - a) + 60 * a, 0, 255).astype(np.uint8)
        src = os.path.join(tmp, "selftest.png")
        Image.fromarray(bg).save(src)
        say(f"selftest: image {src}")
        win = MainWindow([src])
        pump_until(lambda: bool(win.model.items) and win.model.items[0].size is not None, 60)
        win.start()
        finished = pump_until(lambda: win.worker is not None and not win.worker.isRunning()
                              and win.run_status.text().startswith(("完成", "正在")), 300)
        it = win.model.items[0]
        ok = bool(finished and it.status == "done" and it.out and os.path.exists(it.out))
        say(f"selftest: status={it.status} out={it.out} score={it.info['box']['score'] if it.info else None}")
        say(f"selftest: {'OK' if ok else 'FAILED'}")
        say("selftest: log: " + " | ".join(win.log_view.toPlainText().splitlines()[-4:]))
        win.close()
        code = 0 if ok else 1
    except Exception:  # noqa: BLE001
        say("selftest: EXCEPTION\n" + traceback.format_exc())
    return code


_lock = None      # holds the process-wide lock taken by already_running()


def already_running():
    """True when another copy of the app is running. The single-file exe unpacks ~1 GB before its window
    appears, so a second double-click during that time must not start a second copy."""
    global _lock
    lock = QLockFile(os.path.join(tempfile.gettempdir(), "doubao-wm.lock"))
    if lock.tryLock(0):
        _lock = lock
        return False
    return True


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["--selftest"]:
        return selftest()
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv)
    app.setApplicationName("豆包图片去水印")
    app.setOrganizationName("doubao-wm")
    if sys.platform == "win32":
        try:
            import ctypes
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("doubao.wm.remover")
        except Exception:  # noqa: BLE001
            pass
    install_excepthook()
    if already_running():
        QtWidgets.QMessageBox.warning(None, "豆包图片去水印", "程序已经在运行（可能还在启动中，请稍等）。")
        return 2
    win = MainWindow(argv)
    win.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
