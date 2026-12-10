# -*- coding: utf-8 -*-
"""手办桩位公差检测 PegCheck - 图形界面（Qt，深色主题）"""
from pegcheck_i18n import _T
import os
import sys
import traceback
import webbrowser

import pegcheck_perf as perf
perf.early_env()                    # 数学库线程封顶，必须在 numpy 载入前

import numpy as np

import pegcheck_core as core
import pegcheck_health as health
import pegcheck_i18n as i18n

APP_NAME = "PegCheck"
APP_TITLE = _T('手办桩位公差检测')

# ----------------------------------------------------------------- 配色
C = dict(
    bg="#15171c", side="#1b1e24", card="#22262d", card2="#2a2f37", border="#323842",
    text="#e7e9ec", muted="#8d949e", faint="#5d646e",
    accent="#3fb6e8", accent2="#ff9a4a",
    bad="#f2555a", warn="#f5a524", ok="#3ccf7a", info="#7d8590",
)
LEVEL_TEXT = {"bad": _T('不合格'), "warn": _T('需注意'), "ok": _T('合适'), "info": _T('参考')}
PRESETS = [
    (_T('光固化树脂'), 0.10, 0.20),
    (_T('光固化 · 紧配合'), 0.05, 0.10),
    (_T('FDM 熔融沉积'), 0.20, 0.35),
    (_T('自定义'), None, None),
]
UNITS = [(_T('毫米 mm'), 1.0), (_T('厘米 cm'), 10.0), (_T('米 m'), 1000.0),
         (_T('英寸 inch'), 25.4), (_T('自定义'), None)]

QSS = f"""
* {{ font-family: {i18n.ui_font_family()}; font-size: 13px; color: {C['text']}; }}
QMainWindow, QWidget#root {{ background: {C['bg']}; }}
QWidget#side {{ background: {C['side']}; border-right: 1px solid {C['border']}; }}
QLabel#appName {{ font-size: 18px; font-weight: 700; }}
QLabel#appSub {{ color: {C['muted']}; font-size: 12px; }}
QLabel#section {{ color: {C['muted']}; font-size: 12px; font-weight: 600; letter-spacing: 1px; padding-top: 6px; }}
QLabel#muted {{ color: {C['muted']}; }}
QLabel#hint {{ color: {C['faint']}; font-size: 12px; }}
QFrame#card {{ background: {C['card']}; border: 1px solid {C['border']}; border-radius: 10px; }}
QLabel#cardNum {{ font-size: 24px; font-weight: 700; }}
QLabel#cardCap {{ color: {C['muted']}; font-size: 12px; }}

QPushButton {{ background: {C['card2']}; border: 1px solid {C['border']}; border-radius: 7px; padding: 7px 12px; }}
QPushButton:hover {{ background: #333944; border-color: #3d4450; }}
QPushButton:pressed {{ background: #2b3038; }}
QPushButton:disabled {{ color: {C['faint']}; background: {C['card']}; }}
QPushButton#primary {{ background: {C['accent']}; color: #0b1a22; border: none; font-size: 15px; font-weight: 700; padding: 11px; border-radius: 9px; }}
QPushButton#primary:hover {{ background: #5cc6f0; }}
QPushButton#primary[running="true"] {{ background: {C['card2']}; color: {C['text']}; border: 1px solid {C['border']}; }}
QPushButton#seg {{ background: transparent; border: 1px solid transparent; border-radius: 6px; padding: 5px 12px; color: {C['muted']}; }}
QPushButton#seg:checked {{ background: {C['card2']}; border-color: {C['border']}; color: {C['text']}; }}
QPushButton#link {{ background: transparent; border: none; color: {C['muted']}; padding: 4px 6px; }}
QPushButton#link:hover {{ color: {C['text']}; }}

QComboBox, QDoubleSpinBox, QLineEdit {{ background: {C['card']}; border: 1px solid {C['border']}; border-radius: 6px; padding: 5px 8px; min-height: 20px; }}
QComboBox:focus, QDoubleSpinBox:focus, QLineEdit:focus {{ border-color: {C['accent']}; }}
QComboBox::drop-down {{ border: none; width: 22px; }}
QDoubleSpinBox::up-button, QDoubleSpinBox::down-button {{ subcontrol-origin: border; width: 1px; border: none; background: transparent; }}
QComboBox QAbstractItemView {{ background: {C['card']}; border: 1px solid {C['border']}; selection-background-color: #2f3a46; outline: 0; }}
QDoubleSpinBox:disabled, QComboBox:disabled {{ color: {C['faint']}; }}
QCheckBox {{ spacing: 8px; color: {C['muted']}; }}
QCheckBox::indicator {{ width: 16px; height: 16px; border-radius: 4px; border: 1px solid {C['border']}; background: {C['card']}; }}
QCheckBox::indicator:checked {{ background: {C['accent']}; border-color: {C['accent']}; }}

QListWidget {{ background: {C['card']}; border: 1px dashed {C['border']}; border-radius: 8px; padding: 4px; outline: 0; }}
QListWidget::item {{ padding: 5px 6px; border-radius: 5px; }}
QListWidget::item:selected {{ background: #2f3a46; }}
QListWidget::item:hover {{ background: #283039; }}

QTreeWidget {{ background: {C['card']}; border: 1px solid {C['border']}; border-radius: 10px; outline: 0;
              alternate-background-color: #252a31; }}
QTreeWidget::item {{ padding: 5px 2px; border: none; }}
QTreeWidget::item:selected {{ background: #2f3a46; }}
QTreeWidget::item:hover {{ background: #2a313a; }}
QHeaderView::section {{ background: {C['card']}; color: {C['muted']}; border: none; border-bottom: 1px solid {C['border']};
                        padding: 7px 6px; font-size: 12px; font-weight: 600; }}
QTreeView::branch {{ background: transparent; }}

QProgressBar {{ background: {C['card']}; border: none; border-radius: 3px; height: 6px; }}
QProgressBar::chunk {{ background: {C['accent']}; border-radius: 3px; }}
QPlainTextEdit {{ background: #101216; border: 1px solid {C['border']}; border-radius: 8px;
                 font-family: Consolas, {i18n.ui_font_family()}; font-size: 12px; color: #b9c0c8; }}
QSplitter::handle {{ background: {C['bg']}; }}
QScrollBar:vertical {{ background: transparent; width: 10px; margin: 2px; }}
QScrollBar::handle:vertical {{ background: #3a414c; border-radius: 4px; min-height: 30px; }}
QScrollBar::add-line, QScrollBar::sub-line {{ height: 0; width: 0; }}
QScrollBar:horizontal {{ background: transparent; height: 10px; margin: 2px; }}
QScrollBar::handle:horizontal {{ background: #3a414c; border-radius: 4px; min-width: 30px; }}
QToolTip {{ background: {C['card2']}; color: {C['text']}; border: 1px solid {C['border']}; padding: 5px; }}
QTextBrowser {{ background: transparent; border: none; }}
"""


def resource(name):
    base = getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(base, name)


def fmt(x, nd=3):
    return core._fmt(x, nd)


def advice(r, s: core.Settings):
    """把结论翻译成建议怎么改"""
    mid = (s.tol_min + s.tol_max) / 2
    tips = []
    if r.kind == "倒扣":
        d, depth = r.feats["insert"], r.feats["depth"]
        tips.append(_T('两个零件在装好的位置也许间隙正常，但没有任何一个直线方向能把它们装上或拔开（例如桩头比孔口大、有勾住的边）。紫色是挡住的地方。'))
        tips.append(_T('把 {0} 装上去时，挡得最少的插入方向是 ({1:.2f}, {2:.2f}, {3:.2f})，沿它还需要削掉约 {depth:.2f} mm{4}。可以削小桩头 / 扩大孔口，或改分件。').format(r.feats['mover'], d[0], d[1], d[2], _T('以上') if depth >= 5 else '', depth=depth))
        tips.append(_T('只按直线装入判断；能斜着转进去、软胶能掰进去的结构也会列在这里，请自行确认。想看具体撞在哪一步，可以用“装配路径回放”：移动件和方向照上面填。'))
        tips.append(_T('可以点下面的“自动切分修复…”：按接缝拟合平面重新切分两件（不是普通布尔），给出几个候选切面并复验能否直线装入、壁厚、桩有没有穿出。'))
    elif r.kind == "桩位穿出":
        f = r.feats
        tips.append(_T('装好（留了公差、顶到底）的位置下，{0} 的桩有一部分落在 {1} 实体外面、又不在孔里，从外面能直接看到桩头/桩身（品红色点）。多见于方桩插进弧面、斜面零件。').format(f['male'], f['host']))
        tips.append(_T('最远伸出表面约 {0:.2f} mm。可以把桩缩短 / 改细，或把桩挪到 {1} 更厚的位置，或把桩轴转到和这里的表面更垂直的方向。').format(f['out'], f['host']))
        tips.append(_T('这是按真实三角形表面逐点求交算的（不是包围盒），弧面、斜面都按实际表面判断。'))
    elif r.kind == "孔壁过薄":
        f = r.feats
        tips.append(_T('{0} 上为 {1} 挖的孔，周围剩下的壁最薄只有约 {2:.2f} mm（黄/橙色点，镜头对准最薄处），低于设定的 {s_peg_min_wall:.1f} mm。翻硅胶模时这里容易变成破孔、灌不满或开模撕裂。').format(f['host'], f['peg'], f['wall'], s_peg_min_wall=s.peg_min_wall))
        tips.append(_T('可以把桩改细 / 改短、把孔挪向零件更厚的地方，或在外面把这块加厚。'))
    elif r.kind == "桩位":
        side = _T('孔') if r.gender == "凸桩" else _T('桩')
        if r.gender == "套合":
            tips.append(_T('这是一个零件整体套在另一个零件外面（例如头发套在头上），不是小桩，间隙按套合来看。'))
        if r.gap_mean is not None and r.gap_mean < s.zero_gap:
            tips.append(_T('桩和孔几乎贴死（平均单边只有 {r_gap_mean:.3f} mm），打印后基本装不进去。建议单边加大约 {0:.2f} mm 的间隙（孔扩大或桩缩小）。').format(mid - r.gap_mean, r_gap_mean=r.gap_mean))
        elif r.gap_min is not None and r.gap_min < -s.interference_eps and i18n.contains(r.verdict, "干涉"):
            need = mid - r.gap_min if r.gap_mean is None or r.gap_mean < s.tol_min else mid - r.gap_min
            tips.append(_T('桩和孔已经穿插 {0:.3f} mm。建议把桩单边缩小（或孔单边扩大）约 {need:.2f} mm，让间隙回到 {s_tol_min:.2f}–{s_tol_max:.2f} mm。').format(abs(r.gap_min), need=need, s_tol_min=s.tol_min, s_tol_max=s.tol_max))
        elif r.gap_mean is not None and r.gap_mean < s.tol_min:
            tips.append(_T('平均单边间隙 {r_gap_mean:.3f} mm，偏紧。建议单边再放大约 {0:.2f} mm。').format(mid - r.gap_mean, r_gap_mean=r.gap_mean))
        elif r.gap_mean is not None and r.gap_mean > s.tol_max:
            tips.append(_T('平均单边间隙 {r_gap_mean:.3f} mm，偏松，装上会晃。建议单边收小约 {0:.2f} mm。').format(r.gap_mean - mid, r_gap_mean=r.gap_mean))
        else:
            tips.append(_T('平均单边间隙 {r_gap_mean:.3f} mm，在目标范围内。').format(r_gap_mean=r.gap_mean))
        if r.ecc is not None and r.ecc > 0.5 * max(s.tol_max - s.tol_min, 0.02) and r.ecc > 0.02:
            tips.append(_T('桩和孔中心错开约 {r_ecc:.3f} mm，一边紧一边松，检查两个零件的对位。').format(r_ecc=r.ecc))
        if r.end_gap is not None:
            if r.end_gap < -s.interference_eps:
                tips.append(_T('桩头顶到孔底，穿插 {0:.3f} mm，桩需要短一点或孔挖深一点。').format(abs(r.end_gap)))
            else:
                tips.append(_T('桩头到孔底还有 {r_end_gap:.3f} mm。').format(r_end_gap=r.end_gap))
    elif i18n.contains(r.verdict, "疑似"):
        tips.append(_T('这里看起来有穿插，但附近网格不封闭，软件无法确认是真是假。建议在 ZBrush 里放大这个位置看一下。'))
    elif i18n.contains(r.verdict, "干涉") or i18n.contains(r.verdict, "穿插"):
        tips.append(_T('这里两个零件互相穿插 {0:.3f} mm，打印出来会装不进去，需要修掉。').format(abs(r.gap_min or 0)))
    else:
        tips.append(_T('这是两个零件贴在一起的面（切面或靠得很近的表面），仅供参考。'))
    return tips


def _glprobe_main():
    """子进程里试画一帧 3D（离屏）。显卡驱动在这里崩溃也只影响这个子进程。"""
    from PySide6 import QtWidgets
    _app = QtWidgets.QApplication(sys.argv[:1])
    import pyqtgraph.opengl as gl
    from pegcheck_view3d import OffscreenGLView
    v = OffscreenGLView()
    v.resize(160, 120)
    v.addItem(gl.GLMeshItem(meshdata=gl.MeshData.sphere(rows=8, cols=8), shader="shaded", color=(1, .5, .2, 1)))
    v.addItem(gl.GLScatterPlotItem(pos=np.zeros((2, 3), np.float32), size=5))
    img = v.grabFramebuffer()
    return 0 if (not img.isNull() and v.error is None) else 3


class GLProbe:
    """3D 预览能不能用：第一次在子进程里试画（崩溃 / 卡死都不影响主程序），结果按程序版本缓存。"""

    def __init__(self, qs):
        import threading
        self.qs, self.ok, self.why = qs, None, ""
        mode = os.environ.get("PEGCHECK_GL", "").lower()
        if mode == "off":
            self.ok, self.why = False, _T('已用 PEGCHECK_GL=off 关闭')
            return
        if mode in ("on", "widget"):
            self.ok = True
            return
        frozen = getattr(sys, "frozen", False)
        here = sys.executable if frozen else os.path.abspath(__file__)
        try:
            stamp = f"{here}|{os.path.getmtime(here):.0f}"
        except OSError:
            stamp = here
        self.key = "glprobe/" + "".join(ch if ch.isalnum() else "_" for ch in stamp)[-180:]
        cached = qs.value(self.key)
        if cached in ("ok", "fail"):
            self.ok = cached == "ok"
            self.why = "" if self.ok else self._why_text(str(qs.value(self.key + "_why", "")))
            return
        self.cmd = [sys.executable, "--glprobe"] if frozen else [sys.executable, here, "--glprobe"]
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        import subprocess
        try:
            r = subprocess.run(self.cmd, timeout=60, capture_output=True,
                               creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            self.ok = r.returncode == 0
            self.why = "" if self.ok else f"code:{r.returncode & 0xffffffff}"
        except subprocess.TimeoutExpired:
            self.ok, self.why = False, "hang"
        except Exception as e:
            self.ok, self.why = True, ""      # 试不了就照常用
        self.done = True

    def result(self):
        t = getattr(self, "thread", None)
        if t is not None:
            t.join()
            self.thread = None
            if self.ok is not None:
                self.qs.setValue(self.key, "ok" if self.ok else "fail")
                self.qs.setValue(self.key + "_why", self.why)
        return bool(self.ok), self._why_text(self.why)

    @staticmethod
    def _why_text(why):
        """缓存里存的是和语言无关的原因代码（code:N / hang），显示时再翻译"""
        if why.startswith("code:"):
            try:
                return _T('显卡驱动在试画时出错（代码 {0:#x}）').format(int(why[5:]))
            except ValueError:
                pass
        if why == "hang":
            return _T('显卡驱动试画时卡住')
        return why


def main():
    import multiprocessing
    multiprocessing.freeze_support()  # 打包后的 exe 用多进程读取模型时需要
    if len(sys.argv) > 2 and sys.argv[1] == "--selftest":
        return _selftest(sys.argv[2], sys.argv[3:])
    if len(sys.argv) > 1 and sys.argv[1] == "--glprobe":
        return _glprobe_main()

    from PySide6 import QtCore, QtGui, QtWidgets
    from PySide6.QtCore import Qt

    # ------------------------------------------------------------- 后台线程
    class Cancelled(Exception):
        pass

    class Worker(QtCore.QObject):
        log = QtCore.Signal(str)
        progress = QtCore.Signal(int, int, str)
        done = QtCore.Signal(object, object, object)
        failed = QtCore.Signal(str)

        def __init__(self, files, settings, orig_dir=""):
            super().__init__()
            self.files, self.s, self.cancel = files, settings, False
            self.orig_dir = orig_dir

        def _check(self):
            if self.cancel:
                raise Cancelled()

        def run(self):
            try:
                def log(m):
                    self._check()
                    self.log.emit(m)
                perf.set_mode(self.s.perf_mode)
                perf.set_gpu(self.s.gpu_mode)
                self.progress.emit(0, 0, _T('读取模型…'))
                parts = core.load_parts(self.files, self.s, log=log)
                if len(parts) < 2 and not self.s.do_health:
                    self.failed.emit(_T('至少需要两个零件（两个文件，或一个含多个 SubTool 的 OBJ，或勾选按连通块拆分）。'))
                    return

                def prog(k, n, t):
                    self._check()
                    self.progress.emit(k, n, t)
                res = core.check_all(parts, self.s, log=log, progress=prog) if len(parts) >= 2 else []
                hs = []
                if self.s.do_health and parts:
                    origs = {}
                    if self.orig_dir and os.path.isdir(self.orig_dir):
                        want = {os.path.splitext(os.path.basename(p))[0].lower() for p in self.files}
                        ofiles = [os.path.join(self.orig_dir, n) for n in sorted(os.listdir(self.orig_dir))
                                  if n.lower().endswith(core.SUPPORTED_EXT) and os.path.splitext(n)[0].lower() in want]
                        self.progress.emit(0, 0, _T('读取原件 {0} 个…').format(len(ofiles)))
                        log(_T('对比原件：{self_orig_dir}，找到 {0} 个同名文件').format(len(ofiles), self_orig_dir=self.orig_dir))
                        oparts = core.load_parts(ofiles, self.s, log=lambda m: None)
                        origs = {k: v for k, v in health.match_originals(parts, oparts).items() if v is not None}
                    hs = health.check_parts(parts, self.s, originals=origs, log=log, progress=prog)
                self.done.emit(parts, res, hs)
            except Cancelled:
                self.failed.emit(_T('已取消'))
            except Exception:
                self.failed.emit(traceback.format_exc())

    # ------------------------------------------------------------- 小部件
    def dot_icon(color, size=12):
        pm = QtGui.QPixmap(size * 2, size * 2)
        pm.fill(Qt.transparent)
        p = QtGui.QPainter(pm)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        p.setBrush(QtGui.QColor(color))
        p.setPen(Qt.NoPen)
        p.drawEllipse(4, 4, size * 2 - 8, size * 2 - 8)
        p.end()
        return QtGui.QIcon(pm)

    class StatCard(QtWidgets.QFrame):
        def __init__(self, caption, color):
            super().__init__()
            self.setObjectName("card")
            lay = QtWidgets.QVBoxLayout(self)
            lay.setContentsMargins(16, 10, 16, 10)
            lay.setSpacing(0)
            self.num = QtWidgets.QLabel("–")
            self.num.setObjectName("cardNum")
            self.num.setStyleSheet(f"color:{color}")
            cap = QtWidgets.QLabel(caption)
            cap.setObjectName("cardCap")
            lay.addWidget(self.num)
            lay.addWidget(cap)

        def set(self, v):
            self.num.setText(str(v))

    class FileList(QtWidgets.QListWidget):
        dropped = QtCore.Signal(list)

        def __init__(self):
            super().__init__()
            self.setAcceptDrops(True)
            self.setSelectionMode(QtWidgets.QAbstractItemView.ExtendedSelection)

        def dragEnterEvent(self, e):
            e.acceptProposedAction() if e.mimeData().hasUrls() else e.ignore()

        dragMoveEvent = dragEnterEvent

        def dropEvent(self, e):
            self.dropped.emit([u.toLocalFile() for u in e.mimeData().urls()])

        def paintEvent(self, e):
            super().paintEvent(e)
            if self.count() == 0:
                p = QtGui.QPainter(self.viewport())
                p.setPen(QtGui.QColor(C["faint"]))
                p.drawText(self.viewport().rect(), Qt.AlignCenter,
                           _T('把 ZBrush 导出的\nSTL / OBJ 文件或文件夹\n拖到这里'))

    class Viewer(QtWidgets.QWidget):
        """内嵌 3D：A 零件按间隙着色，B 零件半透明"""

        def __init__(self):
            super().__init__()
            lay = QtWidgets.QVBoxLayout(self)
            lay.setContentsMargins(0, 0, 0, 0)
            self.gl = None
            self.items = []
            self.placeholder = QtWidgets.QLabel(_T('选中一行结果，这里显示 3D 色图\n鼠标左键旋转 · 滚轮缩放 · 中键平移'))
            self.placeholder.setObjectName("hint")
            self.placeholder.setAlignment(Qt.AlignCenter)
            self.placeholder.setWordWrap(True)      # 英文/日文提示较长，不换行会把右栏撑宽
            lay.addWidget(self.placeholder)
            self.current = None
            self.show_b = True

        def ensure_preview(self):
            if self.gl is not None:
                return True
            probe = getattr(QtWidgets.QApplication.instance(), "glprobe", None)
            if probe is not None:
                ok, why = probe.result()
                if not ok:
                    self.placeholder.setText(_T('3D 预览在这台电脑上不可用：{why}').format(why=why) + chr(10) +
                                             _T('（常见于虚拟机未开 3D 加速、显卡驱动太旧）') + chr(10) +
                                             _T('检测、报告、导出、自动修复都不受影响；问题位置见右侧文字和报告。'))
                    self.placeholder.show()
                    return False
            try:
                import pyqtgraph.opengl as gl
                if os.environ.get("PEGCHECK_GL", "").lower() == "widget":   # 旧的内嵌 OpenGL 窗口
                    widget = gl.GLViewWidget()
                else:
                    from pegcheck_view3d import OffscreenGLView
                    widget = OffscreenGLView()
                widget.setBackgroundColor(QtGui.QColor("#101216"))
                self.layout().insertWidget(0, widget)
            except Exception as exc:
                self.placeholder.setText(_T('3D 预览不可用：{exc}').format(exc=exc))
                self.placeholder.show()
                return False
            self.gl, self._gl = widget, gl
            return True

        def clear(self):
            if not self.gl:
                return
            for it in self.items:
                self.gl.removeItem(it)
            self.items = []
            self.current = None
            self.gl.hide()
            self.placeholder.show()

        def show_pair(self, pr, s):
            if pr is None or not self.ensure_preview():
                return
            if self.current is pr:
                return
            self.clear()
            gl = self._gl
            self.current = pr
            m = pr.a_mesh
            col = core.region_colors(pr, s).astype(np.float32) / 255.0
            rgba = np.hstack([col, np.ones((len(col), 1), np.float32)])
            md = gl.MeshData(vertexes=m.vertices.astype(np.float32), faces=m.faces.astype(np.uint32),
                             vertexColors=rgba)
            from OpenGL import GL
            # 只画朝向镜头的面：从背面看时能透过去看到里面（比如孔里卡住的台阶）
            a_item = gl.GLMeshItem(meshdata=md, smooth=True, shader="shaded",
                                   glOptions={GL.GL_DEPTH_TEST: True, GL.GL_BLEND: False,
                                              GL.GL_CULL_FACE: True, "glCullFace": (GL.GL_BACK,),
                                              "glDepthMask": (True,)})
            self.gl.addItem(a_item)
            self.items.append(a_item)
            if pr.b_mesh is not None and self.show_b:
                mb = pr.b_mesh
                mdb = gl.MeshData(vertexes=mb.vertices.astype(np.float32), faces=mb.faces.astype(np.uint32))
                from OpenGL import GL
                opts = {GL.GL_DEPTH_TEST: True, GL.GL_BLEND: True, GL.GL_CULL_FACE: False,
                        GL.GL_POLYGON_OFFSET_FILL: True, "glPolygonOffset": (2.0, 4.0),
                        "glBlendFunc": (GL.GL_SRC_ALPHA, GL.GL_ONE_MINUS_SRC_ALPHA), "glDepthMask": (False,)}
                b_item = gl.GLMeshItem(meshdata=mdb, smooth=True, shader="shaded",
                                       color=(0.60, 0.68, 0.80, 0.14), glOptions=opts)
                self.gl.addItem(b_item)
                self.items.append(b_item)
                self.b_item = b_item
            self.placeholder.hide()
            self.gl.show()
            self.focus(m.bounds.mean(axis=0), float(np.linalg.norm(m.extents)))

        def show_health(self, h, s):
            """零件体检：整个零件按壁厚着色（红 = 很薄，橙 = 偏薄；对比模式下改动区域偏蓝）"""
            if h is None or self.current is h or not self.ensure_preview():
                return
            self.clear()
            gl = self._gl
            self.current = h
            m = h.part.mesh
            col = health.thickness_colors(h, s).astype(np.float32) / 255.0
            rgba = np.hstack([col, np.ones((len(col), 1), np.float32)])
            md = gl.MeshData(vertexes=m.vertices.astype(np.float32), faces=m.faces.astype(np.uint32),
                             vertexColors=rgba)
            item = gl.GLMeshItem(meshdata=md, smooth=True, shader="shaded", glOptions="opaque")
            self.gl.addItem(item)
            self.items.append(item)
            self.placeholder.hide()
            self.gl.show()
            self.focus(m.bounds.mean(axis=0), float(np.linalg.norm(m.extents)))

        def clear_marks(self):
            for it in getattr(self, "marks", []):
                if it in self.items:
                    self.gl.removeItem(it)
                    self.items.remove(it)
            self.marks = []

        def add_points(self, pts, color, size=8):
            """问题位置的标记点（不受遮挡，透过对面零件也看得见）"""
            if not self.gl or pts is None or not len(pts):
                return
            from OpenGL import GL
            it = self._gl.GLScatterPlotItem(pos=np.asarray(pts, np.float32), color=color, size=size, pxMode=True)
            it.setGLOptions({GL.GL_DEPTH_TEST: False, GL.GL_BLEND: True,
                             "glBlendFunc": (GL.GL_SRC_ALPHA, GL.GL_ONE_MINUS_SRC_ALPHA)})
            self.gl.addItem(it)
            self.items.append(it)
            self.marks = getattr(self, "marks", []) + [it]

        def show_scene(self, meshes, key, keep_view=False):
            """通用：meshes = [(顶点, 面, (r,g,b,a), 半透明?)]，倒扣修复对比用。"""
            if not self.ensure_preview():
                return
            cam = dict(self.gl.opts) if keep_view and self.current is not None else None
            self.clear()
            self.current = key
            gl = self._gl
            from OpenGL import GL
            lo, hi = None, None
            for v, f, col, trans in meshes:
                if v is None or not len(f):
                    continue
                md = gl.MeshData(vertexes=np.asarray(v, np.float32), faces=np.asarray(f, np.uint32))
                if trans:
                    opts = {GL.GL_DEPTH_TEST: True, GL.GL_BLEND: True, GL.GL_CULL_FACE: False,
                            "glBlendFunc": (GL.GL_SRC_ALPHA, GL.GL_ONE_MINUS_SRC_ALPHA), "glDepthMask": (False,)}
                else:
                    opts = {GL.GL_DEPTH_TEST: True, GL.GL_BLEND: False, GL.GL_CULL_FACE: False}
                it = gl.GLMeshItem(meshdata=md, smooth=False, shader="shaded", color=col, glOptions=opts)
                self.gl.addItem(it)
                self.items.append(it)
                lo = np.min(v, 0) if lo is None else np.minimum(lo, np.min(v, 0))
                hi = np.max(v, 0) if hi is None else np.maximum(hi, np.max(v, 0))
            self.placeholder.hide()
            self.gl.show()
            if cam:
                self.gl.opts.update({k: cam[k] for k in ("center", "distance", "elevation", "azimuth") if k in cam})
                self.gl.update()
            elif lo is not None:
                self.focus((lo + hi) / 2, float(np.linalg.norm(hi - lo)))

        def set_b_alpha(self, alpha):
            """对面零件的透明度：看倒扣时调淡，免得挡住"""
            it = getattr(self, "b_item", None)
            if it is not None and it in self.items:
                it.setColor((0.60, 0.68, 0.80, alpha))

        def focus(self, center, size, view=None):
            """view：从哪个方向看过去（指向相机的向量），不给就用默认斜上方视角。"""
            if not self.gl:
                return
            from pyqtgraph import Vector
            self.gl.opts["center"] = Vector(*[float(x) for x in center])
            el, az = 25.0, 45.0
            if view is not None and np.linalg.norm(view) > 1e-6:
                v = np.asarray(view, float) / np.linalg.norm(view)
                el = float(np.degrees(np.arcsin(np.clip(v[2], -1, 1))))
                if abs(v[2]) < 0.999:
                    az = float(np.degrees(np.arctan2(v[1], v[0])))
                el = float(np.clip(el, -80, 80))       # 正上/正下方时稍微斜一点，看得出立体感
            self.gl.setCameraPosition(distance=max(size * 1.6, 3.0), elevation=el, azimuth=az)

    # ------------------------------------------------------------- 倒扣自动修复
    class FixJob(QtCore.QThread):
        log = QtCore.Signal(str)
        prog = QtCore.Signal(int, int, str)

        def __init__(self, pr, s, gap, wall, parent):
            super().__init__(parent)
            self.pr, self.s, self.gap, self.wall = pr, s, gap, wall
            self.result = self.error = None

        def run(self):
            try:
                import pegcheck_fix as fx
                perf.set_mode(self.s.perf_mode)
                perf.set_gpu(self.s.gpu_mode)
                self.result = fx.plan(self.pr, self.s, gap=self.gap, min_wall=self.wall,
                                      log=self.log.emit, progress=lambda k, n, t: self.prog.emit(k, n, t))
            except Exception as e:
                import pegcheck_fix as fx
                self.error = str(e) if isinstance(e, fx.FixError) else traceback.format_exc()

    class FixDialog(QtWidgets.QDialog):
        """倒扣自动切分修复：候选方案对比 + 3D 看切面位置 + 导出"""
        COLS = [_T('方案'), _T('结论'), _T('法向来源'), _T('切面位置'), _T('与接缝夹角'), _T('换边体积'), _T('装配复验'), _T('问题 / 备注')]

        def __init__(self, parent, pr, s, auto=None):
            super().__init__(parent)
            self.pr, self.s, self.auto = pr, s, auto
            self.fix = None
            self.job = None
            self.setWindowTitle(_T('倒扣自动切分修复 · {pr_a_name} ↔ {pr_b_name}').format(pr_a_name=pr.a.name, pr_b_name=pr.b.name))
            self.resize(1280, 760)
            if os.environ.get("PEGCHECK_TESTPOS"):
                self.setAttribute(Qt.WA_ShowWithoutActivating)
                self.move(parent.pos() + QtCore.QPoint(40, 40))
            v = QtWidgets.QVBoxLayout(self)
            intro = QtWidgets.QLabel(
                _T('不是普通布尔（A − B 会把对方的弧面整个刻进去）：以两件接触/穿插的那一圈为基准拟合平面，切面上方归 <b>{pr_a_name}</b>、下方归 <b>{pr_b_name}</b>，平面两侧和侧壁各留间隙；切分区外原样不动，已识别的桩位整根保护。每个方案都用倒扣检测、桩位穿出/孔壁检查、壁厚体检复验。').format(pr_a_name=pr.a.name, pr_b_name=pr.b.name))
            intro.setWordWrap(True)
            intro.setObjectName("muted")
            v.addWidget(intro)
            row = QtWidgets.QHBoxLayout()

            def sp(val, lo, hi, step):
                x = QtWidgets.QDoubleSpinBox()
                x.setRange(lo, hi)
                x.setSingleStep(step)
                x.setDecimals(2)
                x.setValue(val)
                x.setSuffix(" mm")
                return x
            self.gap = sp((s.tol_min + s.tol_max) / 2, 0.0, 1.0, 0.01)
            self.gap.setToolTip(_T('切面两侧（以及切分区侧壁）之间留的间隙，默认取间隙设置的中间值'))
            self.wall = sp(s.peg_min_wall, 0.3, 5.0, 0.1)
            self.wall.setToolTip(_T('切完以后两边新出现的地方，最薄不能低于这个值（翻硅胶模建议 1.5–2 mm）'))
            for t, w in ((_T('切面间隙'), self.gap), (_T('最小壁厚'), self.wall)):
                l = QtWidgets.QLabel(t)
                l.setObjectName("muted")
                row.addWidget(l)
                row.addWidget(w)
                row.addSpacing(12)
            self.run_btn = QtWidgets.QPushButton(_T('重新计算'))
            self.run_btn.clicked.connect(self.start)
            row.addWidget(self.run_btn)
            row.addStretch(1)
            self.status = QtWidgets.QLabel("")
            self.status.setObjectName("hint")
            row.addWidget(self.status)
            v.addLayout(row)
            self.bar = QtWidgets.QProgressBar()
            self.bar.setTextVisible(False)
            self.bar.setFixedHeight(6)
            v.addWidget(self.bar)
            split = QtWidgets.QSplitter(Qt.Horizontal)
            left = QtWidgets.QWidget()
            lv = QtWidgets.QVBoxLayout(left)
            lv.setContentsMargins(0, 0, 0, 0)
            self.table = QtWidgets.QTableWidget(0, len(self.COLS))
            self.table.setHorizontalHeaderLabels(self.COLS)
            self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
            self.table.setSelectionMode(QtWidgets.QAbstractItemView.SingleSelection)
            self.table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
            self.table.verticalHeader().hide()
            self.table.horizontalHeader().setStretchLastSection(True)
            self.table.setWordWrap(True)
            self.table.itemSelectionChanged.connect(self.show_plan)
            lv.addWidget(self.table, 3)
            self.logbox = QtWidgets.QPlainTextEdit()
            self.logbox.setReadOnly(True)
            lv.addWidget(self.logbox, 1)
            split.addWidget(left)
            right = QtWidgets.QWidget()
            rv = QtWidgets.QVBoxLayout(right)
            rv.setContentsMargins(0, 0, 0, 0)
            self.viewer = Viewer()
            self.viewer.setMinimumSize(380, 300)
            rv.addWidget(self.viewer, 1)
            vr = QtWidgets.QHBoxLayout()
            self.after = QtWidgets.QCheckBox(_T('显示切分后'))
            self.after.setChecked(True)
            self.after.toggled.connect(lambda _: self.show_plan(keep=True))
            self.plane_on = QtWidgets.QCheckBox(_T('显示切面'))
            self.plane_on.setChecked(True)
            self.plane_on.toggled.connect(lambda _: self.show_plan(keep=True))
            vr.addWidget(self.after)
            vr.addWidget(self.plane_on)
            vr.addStretch(1)
            lg = QtWidgets.QLabel(_T("<span style='color:#ff9a4a'>■</span> {pr_a_name} &nbsp;<span style='color:#5b8cff'>■</span> {pr_b_name} &nbsp;<span style='color:#f5d742'>■</span> 切面").format(pr_a_name=pr.a.name, pr_b_name=pr.b.name))
            lg.setObjectName("muted")
            vr.addWidget(lg)
            rv.addLayout(vr)
            split.addWidget(right)
            split.setSizes([720, 520])
            v.addWidget(split, 1)
            bb = QtWidgets.QHBoxLayout()
            self.detail = QtWidgets.QLabel("")
            self.detail.setWordWrap(True)
            self.detail.setObjectName("muted")
            bb.addWidget(self.detail, 1)
            self.exp_btn = QtWidgets.QPushButton(_T('导出选中方案…'))
            self.exp_btn.setEnabled(False)
            self.exp_btn.clicked.connect(self.export)
            close = QtWidgets.QPushButton(_T('关闭'))
            close.clicked.connect(self.reject)
            bb.addWidget(self.exp_btn)
            bb.addWidget(close)
            v.addLayout(bb)
            QtCore.QTimer.singleShot(50, self.start)

        def start(self):
            if self.job is not None:
                return
            self.table.setRowCount(0)
            self.logbox.clear()
            self.exp_btn.setEnabled(False)
            self.run_btn.setEnabled(False)
            self.bar.setRange(0, 0)
            self.status.setText(_T('正在计算候选切面…（大模型可能要几分钟）'))
            self.job = FixJob(self.pr, self.s, self.gap.value(), self.wall.value(), self)
            self.job.log.connect(self.logbox.appendPlainText)
            self.job.prog.connect(self._prog)
            self.job.finished.connect(self._done)
            self.job.start()

        def _prog(self, k, n, t):
            if n:
                self.bar.setRange(0, n)
                self.bar.setValue(k)
            self.status.setText(f"{t} {k}/{n}")

        def _done(self):
            job, self.job = self.job, None
            self.run_btn.setEnabled(True)
            self.bar.setRange(0, 1)
            self.bar.setValue(1)
            if job.error:
                self.status.setText(_T('计算失败'))
                self.logbox.appendPlainText(job.error)
                self.detail.setText(_T("<span style='color:{0}'>没法自动修复：</span>{1}").format(C['bad'], job.error.splitlines()[-1]))
                self._auto_finish()
                return
            self.fix = job.result
            import pegcheck_fix as fx
            self.table.setRowCount(len(self.fix.plans))
            for i, p in enumerate(self.fix.plans):
                r = fx.plan_row(p)
                vals = [str(p.no), p.status, p.source, r[4], f"{p.tilt:.1f}°", f"{p.moved:.1f} mm³", p.undercut,
                        _T('；').join(p.problems + p.notes)]
                for j, t in enumerate(vals):
                    it = QtWidgets.QTableWidgetItem(t)
                    it.setToolTip(t)
                    if j == 1:
                        it.setForeground(QtGui.QColor(C["ok"] if p.ok else (C["bad"] if p.checked else C["muted"])))
                    self.table.setItem(i, j, it)
            self.table.resizeColumnsToContents()
            self.table.setColumnWidth(7, 360)
            best = self.fix.best
            ok = sum(p.ok for p in self.fix.plans)
            if best:
                self.status.setText(_T('{ok} 个方案合格，推荐方案 {best_no}').format(ok=ok, best_no=best.no))
            else:
                self.status.setText(_T('没有合格的方案（原因见表格），不会自动输出'))
            if self.fix.plans:
                self.table.selectRow(0)
            diag = [m for m in self.fix.log if i18n.startswith(m, "诊断")]
            if not best and diag:
                self.detail.setText(f"<span style='color:{C['bad']}'>{diag[-1]}</span><br>" + self.detail.text())
            self._auto_finish()

        def current(self):
            r = self.table.currentRow()
            if self.fix is None or r < 0 or r >= len(self.fix.plans):
                return None
            return self.fix.plans[r]

        def show_plan(self, keep=False):
            p = self.current()
            if p is None:
                return
            self.exp_btn.setEnabled(p.a_new is not None)
            self.exp_btn.setText(_T('导出选中方案…') if p.ok else _T('导出选中方案（不合格）…'))
            n = p.normal
            txt = (_T('方案 {p_no}：{p_status}。法向 ({0:.3f}, {1:.3f}, {2:.3f})，切面位置 {p_offset:.3f}，换边体积 {p_moved:.1f} mm³。').format(n[0], n[1], n[2], p_no=p.no, p_status=p.status, p_offset=p.offset, p_moved=p.moved))
            if p.checked and p.a_new is not None:
                txt += (_T(' 体积 {self_fix_a_name} {0:.0f}→{1:.0f} mm³，{self_fix_b_name} {2:.0f}→{3:.0f} mm³。').format(p.vol_a[0], p.vol_a[1], p.vol_b[0], p.vol_b[1], self_fix_a_name=self.fix.a.name, self_fix_b_name=self.fix.b.name))
            if p.problems:
                txt += _T("<br><span style='color:{0}'>问题：</span>").format(C['bad']) + _T('；').join(p.problems)
            if p.notes:
                txt += _T('<br>备注：') + _T('；').join(p.notes)
            if not p.checked:
                txt += _T('<br>（这个方案没有复验：前面已经有合格方案，或复验数量到上限）')
            self.detail.setText(txt)
            # 3D：只显示切面附近，大模型也不卡
            c, R = p.plane_center, p.plane_size * 0.9 + 3

            def crop(m):
                if m is None:
                    return None, []
                d = np.abs(m.triangles_center - c).max(1)
                f = m.faces[d < R]
                return m.vertices, f
            meshes = []
            if self.after.isChecked() and p.a_new is not None:
                meshes += [(*crop(p.a_new), (1.0, 0.60, 0.29, 1.0), False),
                           (*crop(p.b_new), (0.36, 0.55, 1.0, 0.35), True)]
            else:
                meshes += [(*crop(self.pr.a_mesh), (1.0, 0.60, 0.29, 1.0), False),
                           (*crop(self.pr.b_mesh), (0.36, 0.55, 1.0, 0.35), True)]
            if self.plane_on.isChecked():
                import pegcheck_fix as fx
                u, w = fx._frame(n)
                h = p.plane_size / 2
                q = np.array([c + h * (a * u + b * w) for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
                meshes.append((q, np.array([[0, 1, 2], [0, 2, 3]]), (0.96, 0.84, 0.26, 0.45), True))
            self.viewer.show_scene(meshes, ("fix", p.no, self.after.isChecked(), self.plane_on.isChecked()),
                                   keep_view=keep)

        def export(self, folder=None):
            p = self.current()
            if p is None or p.a_new is None:
                return
            if not p.ok and not folder:
                r = QtWidgets.QMessageBox.question(
                    self, APP_TITLE, _T('这个方案没有通过复验：\n') + "\n".join(p.problems) + _T('\n\n仍然导出吗？'))
                if r != QtWidgets.QMessageBox.Yes:
                    return
            if not folder:
                start = os.path.join(os.path.dirname(self.fix.a.source or ""), _T('倒扣修复输出'))
                folder = QtWidgets.QFileDialog.getExistingDirectory(self, _T('选择输出文件夹（不会覆盖原件）'), start)
                if not folder:
                    return
            import pegcheck_fix as fx
            try:
                files = fx.export(self.fix, p, folder, self.s)
            except Exception as e:
                QtWidgets.QMessageBox.warning(self, APP_TITLE, _T('导出失败：{e}').format(e=e))
                return
            self.status.setText(_T('已导出方案 {p_no} 到 {folder}').format(p_no=p.no, folder=folder))
            self.logbox.appendPlainText(_T('已导出：\n  ') + "\n  ".join(files))
            return files

        def _auto_finish(self):
            """开发自检：PEGCHECK_AUTOFIX=输出文件夹 —— 算完导出推荐方案、截图、退出"""
            if not self.auto:
                return
            def go():
                os.makedirs(self.auto, exist_ok=True)
                lines = []
                if self.fix:
                    import pegcheck_fix as fx
                    lines += ["\t".join(map(str, fx.plan_row(p))) for p in self.fix.plans]
                    best = self.fix.best
                    if best:
                        self.table.selectRow(self.fix.plans.index(best))
                        lines += ["EXPORT\t" + f for f in (self.export(self.auto) or [])]
                lines.append("AUTOFIX DONE")
                QtCore.QTimer.singleShot(2500, lambda: finish(lines))

            def finish(lines):
                self.grab().save(os.path.join(self.auto, "fix_dialog.png"))
                self.parent().grab().save(os.path.join(self.auto, "main.png"))
                with open(os.path.join(self.auto, "autofix.txt"), "w", encoding="utf-8") as f:
                    f.write("\n".join(lines + self.logbox.toPlainText().splitlines()))
                QtWidgets.QApplication.quit()
            QtCore.QTimer.singleShot(300, go)

    # ------------------------------------------------------------- 桩位公差调整
    class TolJob(QtCore.QThread):
        log = QtCore.Signal(str)

        def __init__(self, pr, regions, s, target, end, mode, parent):
            super().__init__(parent)
            self.args = (pr, regions, s, target, end, mode)
            self.result = self.error = None

        def run(self):
            import pegcheck_tol as tol
            pr, regions, s, target, end, mode = self.args
            try:
                perf.set_mode(s.perf_mode)
                self.result = tol.adjust(pr, regions, s, target=target, end_target=end, mode=mode,
                                         log=self.log.emit)
            except Exception as e:
                self.error = str(e) if isinstance(e, tol.TolError) else traceback.format_exc()

    class TolDialog(QtWidgets.QDialog):
        """把选中桩位的单边间隙调到目标值（缩桩 / 扩孔），复验后导出新零件"""
        COLS = [_T('调整'), _T('桩位'), _T('类型'), _T('直径'), _T('现在 平均'), _T('最小'), _T('端部'), _T('现在结论'),
                _T('调整后 平均'), _T('最小'), _T('端部'), _T('复验结论')]

        def __init__(self, parent, pr, s, region=None, auto=None):
            super().__init__(parent)
            self.pr, self.s, self.auto = pr, s, auto
            self.res = None
            self.job = None
            self.setWindowTitle(_T('调整桩位公差 · {pr_a_name} ↔ {pr_b_name}').format(pr_a_name=pr.a.name, pr_b_name=pr.b.name))
            self.resize(1280, 780)
            if os.environ.get("PEGCHECK_TESTPOS"):
                self.setAttribute(Qt.WA_ShowWithoutActivating)
                self.move(parent.pos() + QtCore.QPoint(40, 40))
            v = QtWidgets.QVBoxLayout(self)
            intro = QtWidgets.QLabel(
                _T('把勾选的桩位单边间隙调到目标值：方桩的每个平整侧面各自平移到目标间隙（顺带摆正一边紧一边松），圆桩整圈沿法线统一平移；桩头到孔底不够“端部间隙”时桩头缩短 / 孔底挖深。桩根、孔口外的面不动，零件其他地方一个顶点都不改。改完用同一套检测复验，导出新文件（不覆盖原件）。'))
            intro.setWordWrap(True)
            intro.setObjectName("muted")
            v.addWidget(intro)
            row = QtWidgets.QHBoxLayout()

            def sp(val, lo, hi, step, tip):
                x = QtWidgets.QDoubleSpinBox()
                x.setRange(lo, hi)
                x.setSingleStep(step)
                x.setDecimals(3)
                x.setValue(val)
                x.setSuffix(" mm")
                x.setToolTip(tip)
                return x
            mid = (s.tol_min + s.tol_max) / 2
            self.target = sp(mid, -0.2, 1.0, 0.01, _T('调整后桩和孔之间的单边间隙，默认取间隙设置的中间值'))
            self.end = sp(max(mid, s.tol_max), 0.0, 3.0, 0.05,
                          _T('桩头到孔底至少留这么多；已经够了就不动（不会把桩加长）'))
            self.mode = QtWidgets.QComboBox()
            self.mode.addItems([_T('缩桩（改桩所在的零件）'), _T('扩孔（改孔所在的零件）')])
            self.mode.setToolTip(_T('一般缩桩：桩在外面看不见，改了不影响外形；桩已经很细时选扩孔'))
            for t, w in ((_T('目标单边间隙'), self.target), (_T('端部间隙至少'), self.end), (_T('做法'), self.mode)):
                l = QtWidgets.QLabel(t)
                l.setObjectName("muted")
                row.addWidget(l)
                row.addWidget(w)
                row.addSpacing(12)
            self.run_btn = QtWidgets.QPushButton(_T('计算并复验'))
            self.run_btn.clicked.connect(self.start)
            row.addWidget(self.run_btn)
            row.addStretch(1)
            v.addLayout(row)
            # 状态（含导出路径）放在下一行并自动换行：英文/日文和长路径不会把对话框撑得比屏幕还宽
            self.status = QtWidgets.QLabel(_T('勾选要调整的桩位，然后点“计算并复验”'))
            self.status.setObjectName("hint")
            self.status.setWordWrap(True)
            v.addWidget(self.status)
            self.bar = QtWidgets.QProgressBar()
            self.bar.setTextVisible(False)
            self.bar.setFixedHeight(6)
            self.bar.setRange(0, 1)
            v.addWidget(self.bar)
            split = QtWidgets.QSplitter(Qt.Horizontal)
            left = QtWidgets.QWidget()
            lv = QtWidgets.QVBoxLayout(left)
            lv.setContentsMargins(0, 0, 0, 0)
            self.table = QtWidgets.QTableWidget(len(pr.pegs), len(self.COLS))
            self.table.setHorizontalHeaderLabels(self.COLS)
            self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
            self.table.setSelectionMode(QtWidgets.QAbstractItemView.SingleSelection)
            self.table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
            self.table.verticalHeader().hide()
            self.table.horizontalHeader().setStretchLastSection(True)
            self.table.itemSelectionChanged.connect(lambda: self.show_3d(keep=False))
            for i, r in enumerate(pr.pegs):
                chk = QtWidgets.QTableWidgetItem("")
                chk.setFlags(Qt.ItemIsUserCheckable | Qt.ItemIsEnabled | Qt.ItemIsSelectable)
                on = (r is region) if region is not None else r.level in ("bad", "warn")
                chk.setCheckState(Qt.Checked if on else Qt.Unchecked)
                self.table.setItem(i, 0, chk)
                vals = [f"{_T(r.kind)}{r.index}", _T(r.gender), fmt(r.diameter, 2), fmt(r.gap_mean), fmt(r.gap_min),
                        fmt(r.end_gap), r.verdict]
                for j, t in enumerate(vals, 1):
                    it = QtWidgets.QTableWidgetItem(t)
                    if j == 7:
                        it.setForeground(QtGui.QColor(C.get(r.level, C["muted"])))
                    self.table.setItem(i, j, it)
            self.table.resizeColumnsToContents()
            lv.addWidget(self.table, 3)
            self.logbox = QtWidgets.QPlainTextEdit()
            self.logbox.setReadOnly(True)
            lv.addWidget(self.logbox, 2)
            split.addWidget(left)
            right = QtWidgets.QWidget()
            rv = QtWidgets.QVBoxLayout(right)
            rv.setContentsMargins(0, 0, 0, 0)
            self.viewer = Viewer()
            self.viewer.setMinimumSize(380, 300)
            rv.addWidget(self.viewer, 1)
            vr = QtWidgets.QHBoxLayout()
            self.after = QtWidgets.QCheckBox(_T('显示调整后'))
            self.after.setChecked(True)
            self.after.toggled.connect(lambda _: self.show_3d(keep=True))
            self.other_on = QtWidgets.QCheckBox(_T('显示对面零件'))
            self.other_on.setChecked(True)
            self.other_on.toggled.connect(lambda _: self.show_3d(keep=True))
            vr.addWidget(self.after)
            vr.addWidget(self.other_on)
            vr.addStretch(1)
            lg = QtWidgets.QLabel(_T("<span style='color:#ff9a4a'>■</span> 改的零件 &nbsp;<span style='color:#5b8cff'>■</span> 对面零件"))
            lg.setObjectName("muted")
            vr.addWidget(lg)
            rv.addLayout(vr)
            split.addWidget(right)
            split.setSizes([760, 500])
            v.addWidget(split, 1)
            bb = QtWidgets.QHBoxLayout()
            self.detail = QtWidgets.QLabel("")
            self.detail.setWordWrap(True)
            self.detail.setObjectName("muted")
            bb.addWidget(self.detail, 1)
            self.exp_btn = QtWidgets.QPushButton(_T('导出调整后的零件…'))
            self.exp_btn.setEnabled(False)
            self.exp_btn.clicked.connect(self.export)
            close = QtWidgets.QPushButton(_T('关闭'))
            close.clicked.connect(self.reject)
            bb.addWidget(self.exp_btn)
            bb.addWidget(close)
            v.addLayout(bb)
            sel = pr.pegs.index(region) if region in pr.pegs else 0
            if pr.pegs:
                self.table.selectRow(sel)
            if auto:
                QtCore.QTimer.singleShot(50, self.start)

        def chosen(self):
            return [r for i, r in enumerate(self.pr.pegs) if self.table.item(i, 0).checkState() == Qt.Checked]

        def mode_name(self):
            return "缩桩" if self.mode.currentIndex() == 0 else "扩孔"

        def start(self):
            if self.job is not None:
                return
            regs = self.chosen()
            if not regs:
                self.status.setText(_T('先勾选要调整的桩位'))
                return
            self.res = None
            self.logbox.clear()
            self.exp_btn.setEnabled(False)
            self.run_btn.setEnabled(False)
            for i in range(self.table.rowCount()):
                for j in range(8, 12):
                    self.table.setItem(i, j, QtWidgets.QTableWidgetItem(""))
            self.bar.setRange(0, 0)
            self.status.setText(_T('正在调整并复验…（大模型可能要一两分钟）'))
            self.job = TolJob(self.pr, regs, self.s, self.target.value(), self.end.value(), self.mode_name(), self)
            self.job.log.connect(self.logbox.appendPlainText)
            self.job.finished.connect(self._done)
            self.job.start()

        def _done(self):
            job, self.job = self.job, None
            self.run_btn.setEnabled(True)
            self.bar.setRange(0, 1)
            self.bar.setValue(1)
            if job.error:
                self.status.setText(_T('没法调整'))
                self.logbox.appendPlainText(job.error)
                self.detail.setText(_T("<span style='color:{0}'>没法调整：</span>{1}").format(C['bad'], job.error.strip().splitlines()[-1]))
                self._auto_finish()
                return
            res = self.res = job.result
            for j in res.jobs:
                i = self.pr.pegs.index(j.region)
                q = j.after
                vals = ([fmt(q.gap_mean), fmt(q.gap_min), fmt(q.end_gap), q.verdict] if q is not None
                        else ["-", "-", "-", ""])
                if j.problems:
                    vals[3] = (vals[3] + _T('；') if vals[3] else "") + _T('；').join(j.problems)
                for k, t in enumerate(vals):
                    it = QtWidgets.QTableWidgetItem(t)
                    it.setToolTip(t)
                    if k == 3:
                        lv = "bad" if j.problems else (q.level if q is not None else "bad")
                        it.setForeground(QtGui.QColor(C.get(lv, C["muted"])))
                    self.table.setItem(i, 8 + k, it)
            self.table.resizeColumnsToContents()
            self.exp_btn.setEnabled(bool(res.new_meshes))
            self.exp_btn.setText(_T('导出调整后的零件…') if res.ok else _T('导出调整后的零件（复验有问题）…'))
            txt = (_T('改了：{0}；最大顶点移动 {res_max_move:.3f} mm。').format(_T('、').join(res.new_meshes), res_max_move=res.max_move))
            probs = res.problems + [_T('{j_label}：{p}').format(j_label=j.label, p=p) for j in res.jobs for p in j.problems]
            if probs:
                txt += _T("<br><span style='color:{0}'>问题：</span>").format(C['bad']) + _T('；').join(probs)
            if res.notes:
                txt += _T('<br>备注：') + _T('；').join(res.notes)
            self.detail.setText(txt)
            self.status.setText(_T('复验合格，可以导出') if res.ok else _T('复验有问题（见下方），导出前请确认'))
            self.show_3d(keep=False)
            self._auto_finish()

        def show_3d(self, keep=False):
            r = self.table.currentRow()
            if r < 0 or r >= len(self.pr.pegs):
                return
            reg = self.pr.pegs[r]
            c = np.asarray(reg.feats.get("c_mm", reg.center), float)
            R = (reg.diameter or 4) * 1.2 + 3

            def crop(m):
                if m is None:
                    return None, []
                d = np.abs(m.triangles_center - c).max(1)
                return m.vertices, m.faces[d < R]
            import pegcheck_tol as tol
            male, female = tol._male_female(self.pr, reg)
            tgt, oth = (male, female) if self.mode_name() == "缩桩" else (female, male)
            job = next((j for j in (self.res.jobs if self.res else []) if j.region is reg), None)
            if job is not None and job.target is not None:
                tgt, oth = job.target, job.other
            mesh = tgt.mesh
            if self.after.isChecked() and self.res is not None and tgt.name in self.res.new_meshes:
                mesh = self.res.new_meshes[tgt.name]
            meshes = [(*crop(mesh), (1.0, 0.60, 0.29, 1.0), False)]
            if self.other_on.isChecked():
                meshes.append((*crop(oth.mesh), (0.36, 0.55, 1.0, 0.30), True))
            self.viewer.show_scene(meshes, ("tol", r, self.after.isChecked(), self.other_on.isChecked(),
                                            id(self.res)), keep_view=keep)

        def export(self, folder=None):
            res = self.res
            if res is None or not res.new_meshes:
                return
            if not res.ok and not folder:
                probs = res.problems + [p for j in res.jobs for p in j.problems]
                r = QtWidgets.QMessageBox.question(self, APP_TITLE, _T('复验有问题：\n') + "\n".join(probs) + _T('\n\n仍然导出吗？'))
                if r != QtWidgets.QMessageBox.Yes:
                    return
            if not folder:
                start = os.path.join(os.path.dirname(self.pr.a.source or ""), _T('公差调整输出'))
                folder = QtWidgets.QFileDialog.getExistingDirectory(self, _T('选择输出文件夹（不会覆盖原件）'), start)
                if not folder:
                    return
            import pegcheck_tol as tol
            try:
                files = tol.export(res, folder, self.s)
            except Exception as e:
                QtWidgets.QMessageBox.warning(self, APP_TITLE, _T('导出失败：{e}').format(e=e))
                return
            self.status.setText(_T('已导出到 {folder}').format(folder=folder))
            self.logbox.appendPlainText(_T('已导出：\n  ') + "\n  ".join(files))
            return files

        def _auto_finish(self):
            """开发自检：PEGCHECK_AUTOTOL=输出文件夹 —— 算完导出、截图、退出"""
            if not self.auto:
                return

            def go():
                os.makedirs(self.auto, exist_ok=True)
                lines = []
                if self.res is not None:
                    import pegcheck_tol as tol
                    lines.append(tol.report_text(self.res))
                    lines += ["EXPORT\t" + f for f in (self.export(self.auto) or [])]
                lines.append("AUTOTOL DONE")
                QtCore.QTimer.singleShot(2500, lambda: finish(lines))

            def finish(lines):
                self.grab().save(os.path.join(self.auto, "tol_dialog.png"))
                with open(os.path.join(self.auto, "autotol.txt"), "w", encoding="utf-8") as f:
                    f.write("\n".join(lines + self.logbox.toPlainText().splitlines()))
                QtWidgets.QApplication.quit()
            QtCore.QTimer.singleShot(300, go)

    class ThickJob(QtCore.QThread):
        log = QtCore.Signal(str)

        def __init__(self, part, neighbors, s, ts, parent):
            super().__init__(parent)
            self.args = (part, neighbors, s, ts)
            self.result = self.error = None

        def run(self):
            import pegcheck_thicken as tk
            part, neighbors, s, ts = self.args
            try:
                perf.set_mode(s.perf_mode)
                self.result = tk.thicken_checked(part, neighbors, s, ts, log=self.log.emit)
            except Exception:
                self.error = traceback.format_exc()

    class ThickDialog(QtWidgets.QDialog):
        """布料 / 薄片增厚：先推背面；背面顶到东西推不够时正面往外补一部分；分不清正反的两面各推一半。
        推完和相邻零件复查装配 / 公差，新出现不合格的地方自动收回再查。"""
        DIRS = [(_T('不指定（各方向一样看）'), None), ("+Z", (0, 0, 1)), ("-Z", (0, 0, -1)), ("+Y", (0, 1, 0)),
                ("-Y", (0, -1, 0)), ("+X", (1, 0, 0)), ("-X", (-1, 0, 0))]

        def __init__(self, parent, part, parts, s, auto=None):
            super().__init__(parent)
            import pegcheck_thicken as tk
            self.part, self.s, self.auto = part, s, auto
            self.neighbors = tk.find_neighbors(part, [p for p in parts if p.name != part.name], reach=2.0)
            self.res = None
            self.job = None
            self.setWindowTitle(_T('布料增厚 · {part_name}').format(part_name=part.name))
            self.resize(1280, 780)
            if os.environ.get("PEGCHECK_TESTPOS"):
                self.setAttribute(Qt.WA_ShowWithoutActivating)
                self.move(parent.pos() + QtCore.QPoint(40, 40))
            v = QtWidgets.QVBoxLayout(self)
            intro = QtWidgets.QLabel(
                _T('把薄于目标厚度的布料加厚，尽量不改外观：先只推背面（观众看不到的那面）；背面顶到相邻零件推不够时，正面往外补差额的一部分；两面都看得到、分不清正反的地方两面各推一半。布料边缘按“边缘渐变”保留原来的薄度。只移动顶点，不增删点和面，导出的 OBJ 顶点顺序和原文件一致。推完和相邻零件复查装配与公差，新出现不合格的地方自动收回再查。'))
            intro.setWordWrap(True)
            intro.setObjectName("muted")
            v.addWidget(intro)
            row = QtWidgets.QHBoxLayout()

            def sp(val, lo, hi, step, suffix, tip, dec=2):
                x = QtWidgets.QDoubleSpinBox()
                x.setRange(lo, hi)
                x.setSingleStep(step)
                x.setDecimals(dec)
                x.setValue(val)
                x.setSuffix(suffix)
                x.setToolTip(tip)
                return x
            self.target = sp(1.5, 0.5, 4.0, 0.1, " mm", _T('加厚到多少：大块布料 1.5，小件 1.2 左右'))
            self.edge = sp(1.0, 0.0, 5.0, 0.1, " mm", _T('离布边这么近的地方少推，布边本身保持原来的薄度'))
            self.fill = sp(70, 0, 100, 5, " %", _T('背面推不够时，正面往外补差额的比例；0 = 正面一点都不动'), dec=0)
            self.gap = sp(s.tol_min, 0.0, 1.0, 0.01, " mm", _T('增厚后和相邻零件至少留这么多单边间隙'), dec=3)
            self.front = QtWidgets.QComboBox()
            self.up = QtWidgets.QComboBox()
            for t, _ in self.DIRS:
                self.front.addItem(t)
                self.up.addItem(t)
            self.front.setCurrentIndex(1)
            self.up.setCurrentIndex(3)
            self.front.setToolTip(_T('观众所在的方向（手办正前方），用来判断哪面是正面；ZBrush 导出一般是 +Z'))
            self.up.setToolTip(_T('手办朝上的方向；ZBrush 导出一般是 +Y'))
            self.both = QtWidgets.QCheckBox(_T('分不清正反时两面各推一半'))
            self.both.setChecked(True)
            # 参数分两行：英文/日文标签较长，一行放不下会把对话框撑得比屏幕还宽
            row2 = QtWidgets.QHBoxLayout()
            for k, (t, w) in enumerate(((_T('目标厚度'), self.target), (_T('边缘渐变'), self.edge),
                                        (_T('正面补差额'), self.fill), (_T('间隙至少'), self.gap),
                                        (_T('观众方向'), self.front), (_T('朝上'), self.up))):
                r = row if k < 4 else row2
                l = QtWidgets.QLabel(t)
                l.setObjectName("muted")
                r.addWidget(l)
                r.addWidget(w)
                r.addSpacing(8)
            row.addStretch(1)
            row2.addWidget(self.both)
            self.run_btn = QtWidgets.QPushButton(_T('计算并复查'))
            self.run_btn.clicked.connect(self.start)
            row2.addWidget(self.run_btn)
            row2.addStretch(1)
            v.addLayout(row)
            v.addLayout(row2)
            self.status = QtWidgets.QLabel(
                _T('相邻零件：{0}。设置好后点“计算并复查”').format(_T('、').join(p.name for p in self.neighbors) or _T('无')))
            self.status.setObjectName("hint")
            self.status.setWordWrap(True)
            v.addWidget(self.status)
            self.bar = QtWidgets.QProgressBar()
            self.bar.setTextVisible(False)
            self.bar.setFixedHeight(6)
            self.bar.setRange(0, 1)
            v.addWidget(self.bar)
            split = QtWidgets.QSplitter(Qt.Horizontal)
            self.logbox = QtWidgets.QPlainTextEdit()
            self.logbox.setReadOnly(True)
            split.addWidget(self.logbox)
            right = QtWidgets.QWidget()
            rv = QtWidgets.QVBoxLayout(right)
            rv.setContentsMargins(0, 0, 0, 0)
            self.viewer = Viewer()
            self.viewer.setMinimumSize(420, 320)
            rv.addWidget(self.viewer, 1)
            vr = QtWidgets.QHBoxLayout()
            self.after = QtWidgets.QCheckBox(_T('显示增厚后'))
            self.after.setChecked(True)
            self.after.toggled.connect(lambda _: self.show_3d(keep=True))
            self.other_on = QtWidgets.QCheckBox(_T('显示相邻零件'))
            self.other_on.setChecked(True)
            self.other_on.toggled.connect(lambda _: self.show_3d(keep=True))
            vr.addWidget(self.after)
            vr.addWidget(self.other_on)
            vr.addStretch(1)
            lg = QtWidgets.QLabel(_T("<span style='color:#ff9a4a'>■</span> 这个零件 &nbsp;<span style='color:#5b8cff'>■</span> 相邻零件"))
            lg.setObjectName("muted")
            vr.addWidget(lg)
            rv.addLayout(vr)
            split.addWidget(right)
            split.setSizes([620, 640])
            v.addWidget(split, 1)
            bb = QtWidgets.QHBoxLayout()
            self.detail = QtWidgets.QLabel("")
            self.detail.setWordWrap(True)
            self.detail.setObjectName("muted")
            bb.addWidget(self.detail, 1)
            self.exp_btn = QtWidgets.QPushButton(_T('导出增厚后的零件…'))
            self.exp_btn.setEnabled(False)
            self.exp_btn.clicked.connect(self.export)
            close = QtWidgets.QPushButton(_T('关闭'))
            close.clicked.connect(self.reject)
            bb.addWidget(self.exp_btn)
            bb.addWidget(close)
            v.addLayout(bb)
            QtCore.QTimer.singleShot(0, lambda: self.show_3d(keep=False))
            if auto:
                QtCore.QTimer.singleShot(50, self.start)

        def settings_obj(self):
            import pegcheck_thicken as tk
            return tk.ThickenSettings(target=self.target.value(), edge_width=self.edge.value(),
                                      front_fill=self.fill.value() / 100.0, min_gap=self.gap.value(),
                                      unsure_both=self.both.isChecked(),
                                      view_front=self.DIRS[self.front.currentIndex()][1],
                                      view_up=self.DIRS[self.up.currentIndex()][1])

        def start(self):
            if self.job is not None:
                return
            self.res = None
            self.logbox.clear()
            self.exp_btn.setEnabled(False)
            self.run_btn.setEnabled(False)
            self.bar.setRange(0, 0)
            self.status.setText(_T('正在增厚并复查…（几十万面的零件要一两分钟，上百万面要几分钟）'))
            self.job = ThickJob(self.part, self.neighbors, self.s, self.settings_obj(), self)
            self.job.log.connect(self.logbox.appendPlainText)
            self.job.finished.connect(self._done)
            self.job.start()

        def _done(self):
            job, self.job = self.job, None
            self.run_btn.setEnabled(True)
            self.bar.setRange(0, 1)
            self.bar.setValue(1)
            if job.error:
                self.status.setText(_T('没法增厚'))
                self.logbox.appendPlainText(job.error)
                self.detail.setText(_T("<span style='color:{0}'>出错：</span>{1}").format(C['bad'], job.error.strip().splitlines()[-1]))
                self._auto_finish()
                return
            import pegcheck_thicken as tk
            res = self.res = job.result
            self.exp_btn.setEnabled(True)
            ok = not res.problems or all(i18n.startswith(p, "体检：体积变化") for p in res.problems)
            self.exp_btn.setText(_T('导出增厚后的零件…') if ok else _T('导出增厚后的零件（复查有问题）…'))
            txt = tk.summary_html(res, C)
            self.detail.setText(txt)
            self.status.setText(_T('复查没有新增问题，可以导出') if ok else _T('复查有问题（见下方），导出前请确认'))
            self.show_3d(keep=False)
            self._auto_finish()

        def show_3d(self, keep=False):
            m = self.part.mesh
            if self.after.isChecked() and self.res is not None:
                m = self.res.new_mesh
            lo, hi = self.part.mesh.bounds
            meshes = [(m.vertices, m.faces, (1.0, 0.60, 0.29, 1.0), False)]
            if self.other_on.isChecked():
                for nb in self.neighbors:
                    c = nb.mesh.triangles_center
                    sel = np.all((c >= lo - 3) & (c <= hi + 3), axis=1)
                    meshes.append((nb.mesh.vertices, nb.mesh.faces[sel], (0.36, 0.55, 1.0, 0.25), True))
            self.viewer.show_scene(meshes, ("thick", self.after.isChecked(), self.other_on.isChecked(), id(self.res)),
                                   keep_view=keep)

        def export(self, folder=None):
            res = self.res
            if res is None:
                return
            serious = [p for p in res.problems if not i18n.startswith(p, "体检：体积变化")]
            if serious and not folder:
                r = QtWidgets.QMessageBox.question(self, APP_TITLE, _T('复查有问题：\n') + "\n".join(serious) + _T('\n\n仍然导出吗？'))
                if r != QtWidgets.QMessageBox.Yes:
                    return
            if not folder:
                start = os.path.join(os.path.dirname(self.part.source or ""), _T('布料增厚输出'))
                folder = QtWidgets.QFileDialog.getExistingDirectory(self, _T('选择输出文件夹（不会覆盖原件）'), start)
                if not folder:
                    return
            import pegcheck_thicken as tk
            try:
                files = tk.export(res, folder, self.s)
            except Exception as e:
                QtWidgets.QMessageBox.warning(self, APP_TITLE, _T('导出失败：{e}').format(e=e))
                return
            self.status.setText(_T('已导出到 {folder}').format(folder=folder))
            self.logbox.appendPlainText(_T('已导出：\n  ') + "\n  ".join(files))
            return files

        def _auto_finish(self):
            """开发自检：PEGCHECK_AUTOTHICK=输出文件夹 —— 算完导出、截图、退出"""
            if not self.auto:
                return

            def go():
                os.makedirs(self.auto, exist_ok=True)
                lines = []
                if self.res is not None:
                    import pegcheck_thicken as tk
                    lines.append(tk.report_text(self.res))
                    lines += ["EXPORT\t" + f for f in (self.export(self.auto) or [])]
                lines.append("AUTOTHICK DONE")
                QtCore.QTimer.singleShot(2500, lambda: finish(lines))

            def finish(lines):
                self.grab().save(os.path.join(self.auto, "thick_dialog.png"))
                with open(os.path.join(self.auto, "autothick.txt"), "w", encoding="utf-8") as f:
                    f.write("\n".join(lines + self.logbox.toPlainText().splitlines()))
                QtWidgets.QApplication.quit()
            QtCore.QTimer.singleShot(300, go)

    # ------------------------------------------------------------- 主窗口
    class Main(QtWidgets.QMainWindow):
        def __init__(self):
            super().__init__()
            self.setWindowTitle(f"{APP_TITLE}  ·  {APP_NAME}")
            self.setWindowIcon(QtGui.QIcon(resource("pegcheck.ico")))
            self.resize(1560, 900)
            self.setMinimumSize(1080, 680)
            self.qs = QtCore.QSettings("PegCheck", "PegCheck")
            self.files, self.parts, self.results, self.healths = [], [], [], []
            self.settings = core.Settings()
            self.thread = self.worker = None
            self.filter = "all"
            self.replay_key, self.replay_parts = None, []
            self._build()
            self._restore()

        # ---------------- 布局
        def _build(self):
            root = QtWidgets.QWidget()
            root.setObjectName("root")
            self.setCentralWidget(root)
            h = QtWidgets.QHBoxLayout(root)
            h.setContentsMargins(0, 0, 0, 0)
            h.setSpacing(0)
            # 左栏内容多了：屏幕不够高时可以滚动，不会挤在一起
            sc = QtWidgets.QScrollArea()
            sc.setObjectName("side")
            sc.setWidget(self._sidebar())
            sc.setWidgetResizable(True)
            sc.setFrameShape(QtWidgets.QFrame.NoFrame)
            sc.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
            sc.setFixedWidth(352)
            h.addWidget(sc)
            h.addWidget(self._mainarea(), 1)

        def _sidebar(self):
            side = QtWidgets.QWidget()
            side.setObjectName("side")
            side.setFixedWidth(340)
            v = QtWidgets.QVBoxLayout(side)
            v.setContentsMargins(18, 18, 18, 16)
            v.setSpacing(8)

            head = QtWidgets.QHBoxLayout()
            logo = QtWidgets.QLabel()
            logo.setPixmap(QtGui.QIcon(resource("pegcheck.ico")).pixmap(40, 40))
            head.addWidget(logo)
            tt = QtWidgets.QVBoxLayout()
            tt.setSpacing(0)
            n = QtWidgets.QLabel(APP_TITLE)
            n.setObjectName("appName")
            sub = QtWidgets.QLabel(_T('PegCheck · 检测零件之间桩位配合的间隙'))
            sub.setObjectName("appSub")
            tt.addWidget(n)
            tt.addWidget(sub)
            head.addLayout(tt, 1)
            v.addLayout(head)

            # 界面语言：跟随系统 / 简体中文 / English / 日本語（重启后生效）
            lr = QtWidgets.QHBoxLayout()
            ll = QtWidgets.QLabel("🌐 " + _T('界面语言'))
            ll.setObjectName("hint")
            self.lang = QtWidgets.QComboBox()
            self.lang.addItem(_T('跟随系统'), "")
            for code, name in i18n.LANGS:
                self.lang.addItem(name, code)
            self.lang.setCurrentIndex(max(self.lang.findData(i18n.saved_lang()), 0))
            self.lang.currentIndexChanged.connect(self._lang_changed)
            lr.addWidget(ll)
            lr.addStretch(1)
            lr.addWidget(self.lang)
            v.addLayout(lr)
            v.addSpacing(8)

            # 模型
            row = QtWidgets.QHBoxLayout()
            lab = QtWidgets.QLabel(_T('模型文件'))
            lab.setObjectName("section")
            row.addWidget(lab)
            row.addStretch(1)
            self.count_lab = QtWidgets.QLabel(_T('0 个'))
            self.count_lab.setObjectName("hint")
            row.addWidget(self.count_lab)
            v.addLayout(row)
            self.flist = FileList()
            self.flist.dropped.connect(self.add_paths)
            self.flist.setMinimumHeight(110)
            v.addWidget(self.flist, 1)
            fb = QtWidgets.QHBoxLayout()
            for text, fn, tip in ((_T('＋ 文件'), self.pick_files, _T('选择一个或多个 STL / OBJ')),
                                  (_T('＋ 文件夹'), self.pick_folder, _T('添加文件夹里所有 STL / OBJ')),
                                  (_T('移除'), self.remove_sel, _T('移除选中的文件（Delete 键）')),
                                  (_T('清空'), self.clear_files, _T('清空列表'))):
                b = QtWidgets.QPushButton(text)
                b.setToolTip(tip)
                b.clicked.connect(fn)
                fb.addWidget(b)
            v.addLayout(fb)
            self.replay_btn = QtWidgets.QPushButton(_T('装配路径回放'))
            self.replay_btn.clicked.connect(self.open_replay)
            v.addWidget(self.replay_btn)
            QtGui.QShortcut(QtGui.QKeySequence.Delete, self.flist, self.remove_sel)

            # 参数
            lab = QtWidgets.QLabel(_T('检测参数'))
            lab.setObjectName("section")
            v.addSpacing(6)
            v.addWidget(lab)
            form = QtWidgets.QFormLayout()
            form.setLabelAlignment(Qt.AlignLeft | Qt.AlignVCenter)
            form.setHorizontalSpacing(12)
            form.setVerticalSpacing(8)

            def spin(val, lo, hi, step, dec=2, suffix=" mm"):
                sp = QtWidgets.QDoubleSpinBox()
                sp.setRange(lo, hi)
                sp.setSingleStep(step)
                sp.setDecimals(dec)
                sp.setValue(val)
                sp.setSuffix(suffix)
                sp.setButtonSymbols(QtWidgets.QAbstractSpinBox.NoButtons)
                sp.lineEdit().setTextMargins(6, 0, 0, 0)
                return sp

            self.unit = QtWidgets.QComboBox()
            for t, _ in UNITS:
                self.unit.addItem(t)
            self.unit.currentIndexChanged.connect(self._unit_changed)
            self.unit.setToolTip(_T('3D Print Hub 导出的 STL 已是毫米。ZBrush 直接导出的 OBJ 单位不一定，读取后看日志里的零件尺寸是否像真实大小。'))
            self.scale = spin(1.0, 0.0001, 100000, 1, 4, " mm")
            self.scale.setEnabled(False)
            self.scale.setToolTip(_T('模型里 1 个单位等于多少毫米。读取后看日志里的零件尺寸是否像真实大小。'))
            self.preset = QtWidgets.QComboBox()
            for t, a, b in PRESETS:
                self.preset.addItem(t if a is None else f"{t}  {a:.2f}–{b:.2f}")
            self.preset.currentIndexChanged.connect(self._preset_changed)
            self.tmin = spin(0.10, 0, 5, 0.01, 3)
            self.tmax = spin(0.20, 0, 5, 0.01, 3)
            for sp in (self.tmin, self.tmax):
                sp.valueChanged.connect(self._tol_edited)
            tol = QtWidgets.QHBoxLayout()
            tol.addWidget(self.tmin)
            dash = QtWidgets.QLabel(_T('至'))
            dash.setObjectName("muted")
            tol.addWidget(dash)
            tol.addWidget(self.tmax)
            self.search = spin(1.0, 0.1, 20, 0.1, 2)
            self.search.setToolTip(_T('离对面零件多远以内算配合区域。要大于间隙上限。'))
            self.split = QtWidgets.QCheckBox(_T('文件里有多个零件时按连通块拆分'))
            threads, ram = core.hardware_info()
            auto_n = core.auto_workers()
            self.workers = QtWidgets.QComboBox()
            self.workers.addItem(_T('自动（推荐 {auto_n}）').format(auto_n=auto_n), 0)
            for k in range(1, max(threads, 1) + 1):
                self.workers.addItem(f"{k}", k)
            self.workers.setToolTip(_T('同时检测几对零件。检测到 {threads} 线程、{ram:.0f} GB 内存，\n自动模式用约一半线程，并按每个任务约 3 GB 内存限制。\n开得越多越快，但电脑会更卡、更占内存。').format(threads=threads, ram=ram))

            def flabel(t, tip=""):
                l = QtWidgets.QLabel(t)
                l.setObjectName("muted")
                l.setToolTip(tip)
                return l
            form.addRow(flabel(_T('模型单位')), self.unit)
            form.addRow(flabel(_T('1 单位 =')), self.scale)
            form.addRow(flabel(_T('材料预设')), self.preset)
            form.addRow(flabel(_T('单边间隙'), _T('桩和孔之间一侧的缝隙，直径方向 = 2 倍')), tol)
            form.addRow(flabel(_T('搜索半径'), _T('离对面零件多远以内算配合区域')), self.search)
            form.addRow(flabel(_T('并行任务'), _T('同时检测几对零件')), self.workers)
            self.perf = QtWidgets.QComboBox()
            for k in perf.MODES:
                self.perf.addItem(_T(k), k)
            self.perf.setCurrentIndex(max(self.perf.findData(perf.DEFAULT), 0))
            self.perf.setToolTip(_T('检测时占用多少 CPU：\n省电 / 均衡：只用约 1/4 / 1/2 的线程，并把检测进程设成“低于正常”优先级，\n电脑再忙也让桌面和其他程序先跑，不会卡死（推荐均衡）。\n全速：用一半以上线程、正常优先级，最快，但检测时电脑会比较卡。'))
            form.addRow(flabel(_T('CPU 占用'), _T('检测时占用多少 CPU')), self.perf)
            self.gpu = QtWidgets.QComboBox()
            for k in perf.GPU_MODES:
                self.gpu.addItem(_T(k), k)
            self.gpu.setCurrentIndex(max(self.gpu.findData(perf.GPU_DEFAULT), 0))
            self.gpu.setToolTip(_T('倒扣、桩位穿出检查里的射线计算放到显卡上算（N 卡 / A 卡 / 核显都行，需要 OpenGL 4.3）。\n自动：有能用的显卡就用；显卡不支持、驱动出错或卡住时自动改用 CPU，结果一样，\n程序不会因此崩溃（显卡计算在单独的进程里）。\n关：只用 CPU。'))
            form.addRow(flabel(_T('GPU 加速'), _T('射线计算用显卡算，出错自动改用 CPU')), self.gpu)
            v.addLayout(form)
            v.addWidget(self.split)

            self.do_undercut = QtWidgets.QCheckBox(_T('检查倒扣（能否直线装入）'))
            self.do_undercut.setChecked(True)
            self.do_undercut.setToolTip(_T('桩头比孔口大、有勾住的边时，装好位置的间隙可能完全正常，但实际装不进去。\n勾选后会对每组零件搜索可以直线拔出的方向，找不到就报“倒扣”。检测会慢一些。'))
            v.addWidget(self.do_undercut)
            self.do_pegwall = QtWidgets.QCheckBox(_T('检查桩位穿出 / 孔壁厚度'))
            self.do_pegwall.setChecked(True)
            self.do_pegwall.setToolTip(_T('装好位置下，桩有没有从被装配件外表面穿出（弧面、斜面上的方桩常见），\n以及孔周围剩下的壁够不够厚（太薄翻硅胶模会变成破孔）。所有零件对都跑。'))
            v.addWidget(self.do_pegwall)
            pf = QtWidgets.QFormLayout()
            pf.setLabelAlignment(Qt.AlignLeft | Qt.AlignVCenter)
            pf.setHorizontalSpacing(12)
            self.peg_wall = spin(1.5, 0.2, 10, 0.1, 2)
            self.peg_wall.setToolTip(_T('孔周围剩余壁厚低于这个值就报。翻硅胶模生产建议 1.5–2 mm。\n倒扣自动修复时，切完两边的最小壁厚也默认用这个值。'))
            pf.addRow(flabel(_T('孔壁最小厚度'), _T('孔周围剩余壁厚低于这个值就报')), self.peg_wall)
            v.addLayout(pf)

            # 零件体检
            lab = QtWidgets.QLabel(_T('零件体检'))
            lab.setObjectName("section")
            v.addSpacing(6)
            v.addWidget(lab)
            self.do_health = QtWidgets.QCheckBox(_T('检查壁厚 / 破洞 / 碎块 / 空腔 / 环'))
            self.do_health.setChecked(True)
            self.do_health.setToolTip(_T('每个零件单独检查：太薄的地方、没封闭的破洞、独立小碎块、内部气泡、穿通的洞（环）。\n只放一个零件也能检查。'))
            v.addWidget(self.do_health)
            hf = QtWidgets.QFormLayout()
            hf.setLabelAlignment(Qt.AlignLeft | Qt.AlignVCenter)
            hf.setHorizontalSpacing(12)
            self.min_wall = spin(0.50, 0.05, 5, 0.05, 2)
            self.min_wall.setToolTip(_T('比这个更薄、并且连成一片的地方会被标出来。\n光固化打印一般 0.5–0.8 mm；要翻硅胶模生产建议 0.8–1.0 mm。'))
            hf.addRow(flabel(_T('最小壁厚'), _T('比这个更薄的成片区域会被报告')), self.min_wall)
            v.addLayout(hf)
            ob = QtWidgets.QHBoxLayout()
            self.orig_btn = QtWidgets.QPushButton(_T('对比原件…'))
            self.orig_btn.setToolTip(_T('选择改动前的零件所在文件夹（文件名要和现在的一样）。\n会对比体积变化、改动区域、新出现的环和薄壁。'))
            self.orig_btn.clicked.connect(self.pick_orig)
            self.orig_clear = QtWidgets.QPushButton(_T('不对比'))
            self.orig_clear.clicked.connect(lambda: self._set_orig(""))
            ob.addWidget(self.orig_btn, 1)
            ob.addWidget(self.orig_clear)
            v.addLayout(ob)
            self.orig_lab = QtWidgets.QLabel("")
            self.orig_lab.setObjectName("hint")
            self.orig_lab.setWordWrap(True)
            v.addWidget(self.orig_lab)
            self.orig_dir = ""
            hw = QtWidgets.QLabel(_T('本机 {threads} 线程 · {ram:.0f} GB 内存').format(threads=threads, ram=ram))
            hw.setObjectName("hint")
            v.addWidget(hw)
            v.addSpacing(10)

            self.run_btn = QtWidgets.QPushButton(_T('开始检测'))
            self.run_btn.setObjectName("primary")
            self.run_btn.setCursor(Qt.PointingHandCursor)
            self.run_btn.clicked.connect(self.run_or_cancel)
            v.addWidget(self.run_btn)
            self.prog = QtWidgets.QProgressBar()
            self.prog.setTextVisible(False)
            self.prog.setFixedHeight(6)
            self.prog.hide()
            v.addWidget(self.prog)
            self.status = QtWidgets.QLabel(_T('添加模型后点击“开始检测”'))
            self.status.setObjectName("hint")
            self.status.setWordWrap(True)
            v.addWidget(self.status)
            side.setMinimumHeight(v.sizeHint().height())
            return side

        def _mainarea(self):
            w = QtWidgets.QWidget()
            v = QtWidgets.QVBoxLayout(w)
            v.setContentsMargins(20, 18, 20, 12)
            v.setSpacing(12)

            # 统计卡片 + 导出
            top = QtWidgets.QHBoxLayout()
            top.setSpacing(10)
            self.c_pair = StatCard(_T('配合零件对'), C["text"])
            self.c_peg = StatCard(_T('桩位'), C["accent"])
            self.c_bad = StatCard(_T('不合格'), C["bad"])
            self.c_warn = StatCard(_T('需注意'), C["warn"])
            self.c_health = StatCard(_T('零件体检问题'), C["warn"])
            for c in (self.c_pair, self.c_peg, self.c_bad, self.c_warn, self.c_health):
                top.addWidget(c)
            top.addStretch(1)
            ex = QtWidgets.QVBoxLayout()
            ex.setSpacing(6)
            self.exp_btns = []
            for text, fn, tip in ((_T('导出报告'), self.export_html, _T('生成 HTML 检测报告并打开')),
                                  (_T('导出表格'), self.export_csv, _T('导出 CSV，Excel 可打开')),
                                  (_T('导出色图'), self.export_heat, _T('导出带颜色的 OBJ（可导回 ZBrush 当 Polypaint 看）：配合间隙色图 + 有薄壁零件的壁厚色图'))):
                b = QtWidgets.QPushButton(text)
                b.setToolTip(tip)
                b.clicked.connect(fn)
                b.setEnabled(False)
                b.setMinimumWidth(110)
                self.exp_btns.append(b)
            g = QtWidgets.QGridLayout()
            g.setSpacing(6)
            g.addWidget(self.exp_btns[0], 0, 0)
            g.addWidget(self.exp_btns[1], 0, 1)
            g.addWidget(self.exp_btns[2], 1, 0, 1, 2)
            top.addLayout(g)
            v.addLayout(top)

            # 过滤
            fl = QtWidgets.QHBoxLayout()
            self.seg = QtWidgets.QButtonGroup(self)
            for i, (key, text) in enumerate((("all", _T('全部')), ("problem", _T('只看问题')), ("peg", _T('只看桩位')))):
                b = QtWidgets.QPushButton(text)
                b.setObjectName("seg")
                b.setCheckable(True)
                b.setChecked(i == 0)
                b.clicked.connect(lambda _=False, k=key: self._set_filter(k))
                self.seg.addButton(b)
                fl.addWidget(b)
            fl.addSpacing(10)
            self.search_box = QtWidgets.QLineEdit()
            self.search_box.setPlaceholderText(_T('按零件名筛选…'))
            self.search_box.setClearButtonEnabled(True)
            self.search_box.setMaximumWidth(260)
            self.search_box.textChanged.connect(self._fill_tree)
            fl.addWidget(self.search_box)
            fl.addStretch(1)
            legend = QtWidgets.QLabel(
                _T("<span style='color:{0}'>●</span> 干涉 &nbsp; <span style='color:{1}'>●</span> 过紧 &nbsp;<span style='color:{2}'>●</span> 合适 &nbsp; <span style='color:#5b8cff'>●</span> 过松 &nbsp;<span style='color:#c83ce6'>●</span> 倒扣 &nbsp; <span style='color:#ff33d9'>●</span> 桩穿出 &nbsp;<span style='color:#ffd000'>●</span> 孔壁薄 &nbsp;&nbsp;<span style='color:{3}'>间隙均为单边值，单位 mm</span>").format(C['bad'], C['warn'], C['ok'], C['faint']))
            legend.setObjectName("muted")
            fl.addWidget(legend)
            v.addLayout(fl)

            # 结果 + 详情
            split = QtWidgets.QSplitter(Qt.Horizontal)
            split.setHandleWidth(10)
            self.tree = QtWidgets.QTreeWidget()
            cols = [_T('零件对 / 区域'), _T('结论'), _T('类型'), ("Dia." if i18n.LANG == "en" else _T('直径')), _T('最小'), _T('平均'), _T('最大'), _T('偏心'), _T('端部')]
            self.tree.setColumnCount(len(cols))
            self.tree.setHeaderLabels(cols)
            self.tree.setAlternatingRowColors(True)
            self.tree.setUniformRowHeights(True)
            self.tree.setIconSize(QtCore.QSize(12, 12))
            hd = self.tree.header()
            hd.setStretchLastSection(False)
            hd.setMinimumSectionSize(40)
            hd.setSectionResizeMode(0, QtWidgets.QHeaderView.Stretch)
            hd.setSectionResizeMode(1, QtWidgets.QHeaderView.Interactive)
            hd.resizeSection(1, {"zh": 200, "en": 252}.get(i18n.LANG, 230))
            for i in range(2, len(cols)):
                hd.setSectionResizeMode(i, QtWidgets.QHeaderView.Fixed)
                hd.resizeSection(i, 58)
            hd.setDefaultAlignment(Qt.AlignCenter)
            self.tree.setTextElideMode(Qt.ElideRight)
            self.tree.setIndentation(18)
            self.tree.currentItemChanged.connect(self._select)
            split.addWidget(self.tree)

            det = QtWidgets.QFrame()
            det.setObjectName("card")
            dv = QtWidgets.QVBoxLayout(det)
            dv.setContentsMargins(12, 12, 12, 12)
            dv.setSpacing(8)
            self.viewer = Viewer()
            self.viewer.setMinimumHeight(260)
            dv.addWidget(self.viewer, 3)
            vb = QtWidgets.QHBoxLayout()
            self.show_b = QtWidgets.QCheckBox(_T('显示对面零件'))
            self.show_b.setChecked(True)
            self.show_b.toggled.connect(self._toggle_b)
            vb.addWidget(self.show_b)
            vb.addStretch(1)
            self.fix_btn = QtWidgets.QPushButton(_T('自动切分修复…'))
            self.fix_btn.setToolTip(_T('按两件接缝拟合的平面重新切分（不是普通布尔），给出候选切面并复验'))
            self.fix_btn.clicked.connect(self.open_fix)
            self.fix_btn.hide()
            vb.addWidget(self.fix_btn)
            self.tol_btn = QtWidgets.QPushButton(_T('调整公差…'))
            self.tol_btn.setToolTip(_T('把桩位的单边间隙调到目标值（缩桩或扩孔），复验后导出新零件'))
            self.tol_btn.clicked.connect(self.open_tol)
            self.tol_btn.hide()
            vb.addWidget(self.tol_btn)
            self.thick_btn = QtWidgets.QPushButton(_T('布料增厚…'))
            self.thick_btn.setToolTip(_T('把这个零件薄于目标厚度的布料加厚：先推背面，推不够再补正面，推完复查装配'))
            self.thick_btn.clicked.connect(self.open_thick)
            self.thick_btn.hide()
            vb.addWidget(self.thick_btn)
            reset = QtWidgets.QPushButton(_T('重置视角'))
            reset.setObjectName("link")
            reset.clicked.connect(self._reset_view)
            vb.addWidget(reset)
            dv.addLayout(vb)
            self.detail = QtWidgets.QTextBrowser()
            self.detail.setOpenExternalLinks(False)
            self.detail.setHtml(self._empty_detail())
            dv.addWidget(self.detail, 2)
            split.addWidget(det)
            split.setStretchFactor(0, 3)
            split.setStretchFactor(1, 2)
            split.setSizes([900, 430])
            v.addWidget(split, 1)

            # 日志抽屉
            lb = QtWidgets.QHBoxLayout()
            self.log_btn = QtWidgets.QPushButton(_T('▸ 运行日志'))
            self.log_btn.setObjectName("link")
            self.log_btn.clicked.connect(self._toggle_log)
            lb.addWidget(self.log_btn)
            lb.addStretch(1)
            v.addLayout(lb)
            self.log = QtWidgets.QPlainTextEdit()
            self.log.setReadOnly(True)
            self.log.setMaximumBlockCount(5000)
            self.log.setFixedHeight(150)
            self.log.hide()
            v.addWidget(self.log)
            return w

        # ---------------- 设置
        def _restore(self):
            q = self.qs
            self.unit.setCurrentIndex(int(q.value("unit", 0)))
            self.scale.setValue(float(q.value("scale", 1.0)))
            self.preset.setCurrentIndex(int(q.value("preset", 0)))
            self.tmin.setValue(float(q.value("tmin", 0.10)))
            self.tmax.setValue(float(q.value("tmax", 0.20)))
            self.search.setValue(float(q.value("search", 1.0)))
            self.split.setChecked(q.value("split", "false") == "true")
            wi = self.workers.findData(int(q.value("workers", 0)))
            self.workers.setCurrentIndex(max(wi, 0))
            self.do_health.setChecked(q.value("health", "true") == "true")
            self.do_undercut.setChecked(q.value("undercut", "true") == "true")
            self.min_wall.setValue(float(q.value("min_wall", 0.5)))
            self.do_pegwall.setChecked(q.value("pegwall", "true") == "true")
            self.peg_wall.setValue(float(q.value("peg_wall", 1.5)))
            self.perf.setCurrentIndex(max(self.perf.findData(str(q.value("perf", perf.DEFAULT))), 0))
            self.gpu.setCurrentIndex(max(self.gpu.findData(str(q.value("gpu", perf.GPU_DEFAULT))), 0))
            self._unit_changed()

        def _save(self):
            q = self.qs
            q.setValue("unit", self.unit.currentIndex())
            q.setValue("scale", self.scale.value())
            q.setValue("preset", self.preset.currentIndex())
            q.setValue("tmin", self.tmin.value())
            q.setValue("tmax", self.tmax.value())
            q.setValue("search", self.search.value())
            q.setValue("split", "true" if self.split.isChecked() else "false")
            q.setValue("workers", int(self.workers.currentData()))
            q.setValue("health", "true" if self.do_health.isChecked() else "false")
            q.setValue("undercut", "true" if self.do_undercut.isChecked() else "false")
            q.setValue("min_wall", self.min_wall.value())
            q.setValue("pegwall", "true" if self.do_pegwall.isChecked() else "false")
            q.setValue("peg_wall", self.peg_wall.value())
            q.setValue("perf", self.perf.currentData())
            q.setValue("gpu", self.gpu.currentData())

        def _lang_changed(self, _i):
            code = self.lang.currentData() or ""
            i18n.save_lang(code)
            new = code or i18n.system_lang()
            if new == i18n.LANG:
                return
            msg = {"zh": "界面语言已更改，重启 PegCheck 后生效。现在重启吗？",
                   "en": "The interface language will change after PegCheck restarts. Restart now?",
                   "ja": "表示言語は PegCheck の再起動後に切り替わります。今すぐ再起動しますか？"}[new]
            if QtWidgets.QMessageBox.question(self, APP_NAME, msg) != QtWidgets.QMessageBox.Yes:
                return
            if self.thread is not None:
                return
            os.environ["PEGCHECK_LANG"] = new
            # 打包版：新进程不能沿用本进程的临时解压目录（本进程退出就被删），否则新进程启动即报错
            os.environ["PYINSTALLER_RESET_ENVIRONMENT"] = "1"
            args = sys.argv[1:] if getattr(sys, "frozen", False) else [os.path.abspath(sys.argv[0])] + sys.argv[1:]
            self._save()
            if QtCore.QProcess.startDetached(sys.executable, args):
                QtWidgets.QApplication.quit()

        def pick_orig(self):
            d = QtWidgets.QFileDialog.getExistingDirectory(self, _T('选择改动前的零件文件夹'), self.qs.value("lastdir", ""))
            if d:
                self._set_orig(d)

        def _set_orig(self, d):
            self.orig_dir = d
            if not d:
                self.orig_lab.setText("")
                return
            names = {os.path.splitext(os.path.basename(p))[0].lower() for p in self.files}
            have = [n for n in os.listdir(d) if n.lower().endswith(core.SUPPORTED_EXT)
                    and os.path.splitext(n)[0].lower() in names]
            self.orig_lab.setText(_T('对比原件：{d}\n找到 {0} 个同名文件').format(len(have), d=d) +
                                  ("" if self.files else _T('（先添加现在的零件，名字一样的才会对比）')))

        def _unit_changed(self, *_):
            val = UNITS[self.unit.currentIndex()][1]
            self.scale.setEnabled(val is None)
            if val is not None:
                self.scale.setValue(val)

        def _preset_changed(self, *_):
            _, a, b = PRESETS[self.preset.currentIndex()]
            if a is not None:
                for sp, val in ((self.tmin, a), (self.tmax, b)):
                    sp.blockSignals(True)
                    sp.setValue(val)
                    sp.blockSignals(False)

        def _tol_edited(self, *_):
            for i, (_, a, b) in enumerate(PRESETS):
                if a is not None and abs(a - self.tmin.value()) < 1e-6 and abs(b - self.tmax.value()) < 1e-6:
                    self.preset.blockSignals(True)
                    self.preset.setCurrentIndex(i)
                    self.preset.blockSignals(False)
                    return
            self.preset.blockSignals(True)
            self.preset.setCurrentIndex(len(PRESETS) - 1)
            self.preset.blockSignals(False)

        # ---------------- 文件
        def add_paths(self, paths):
            added = 0
            for p in paths:
                if os.path.isdir(p):
                    for name in sorted(os.listdir(p)):
                        added += self._add_file(os.path.join(p, name))
                else:
                    added += self._add_file(p)
            self._count()
            if self.orig_dir:
                self._set_orig(self.orig_dir)
            if paths and not added:
                self.status.setText(_T('没有可用的模型文件（支持 STL / OBJ / PLY / 3MF / GLB）'))

        def _add_file(self, p):
            if not (os.path.isfile(p) and p.lower().endswith(core.SUPPORTED_EXT)) or p in self.files:
                return 0
            self.files.append(p)
            size = os.path.getsize(p) / 1e6
            it = QtWidgets.QListWidgetItem(f"{os.path.basename(p)}")
            it.setToolTip(f"{p}\n{size:.1f} MB")
            it.setData(Qt.UserRole, p)
            self.flist.addItem(it)
            return 1

        def _count(self):
            self.count_lab.setText(_T('{0} 个').format(len(self.files)))

        def pick_files(self):
            start = self.qs.value("lastdir", "")
            paths, _ = QtWidgets.QFileDialog.getOpenFileNames(
                self, _T('选择模型'), start, _T('3D 模型 (') + " ".join("*" + e for e in core.SUPPORTED_EXT) + _T(');;全部 (*.*)'))
            if paths:
                self.qs.setValue("lastdir", os.path.dirname(paths[0]))
                self.add_paths(paths)

        def pick_folder(self):
            d = QtWidgets.QFileDialog.getExistingDirectory(self, _T('选择放模型的文件夹'), self.qs.value("lastdir", ""))
            if d:
                self.qs.setValue("lastdir", d)
                self.add_paths([d])

        def remove_sel(self):
            for it in self.flist.selectedItems():
                self.files.remove(it.data(Qt.UserRole))
                self.flist.takeItem(self.flist.row(it))
            self._count()

        def clear_files(self):
            self.flist.clear()
            self.files.clear()
            self._count()

        # ---------------- 运行
        def model_key(self):
            return tuple(self.files), self.scale.value(), self.split.isChecked()

        def open_replay(self):
            if not self.files:
                self.status.setText(_T('请先在左侧添加模型，再选择装配零件。'))
                return
            from replay_dialog import ReplayDialog
            key = self.model_key()
            settings = core.Settings(unit_scale=key[1], split_components=key[2], workers=1)
            dialog = ReplayDialog(self, list(self.files), settings,
                                  self.replay_parts if self.replay_key == key else [])
            dialog.exec()
            if dialog.parts:
                self.replay_key, self.replay_parts = key, dialog.parts

        def _read_settings(self):
            s = core.Settings(unit_scale=self.scale.value(), search=self.search.value(),
                              tol_min=self.tmin.value(), tol_max=self.tmax.value(),
                              split_components=self.split.isChecked(),
                              workers=int(self.workers.currentData()),
                              do_health=self.do_health.isChecked(), min_wall=self.min_wall.value(),
                              do_undercut=self.do_undercut.isChecked(),
                              do_pegwall=self.do_pegwall.isChecked(), peg_min_wall=self.peg_wall.value(),
                              perf_mode=self.perf.currentData(), gpu_mode=self.gpu.currentData())
            if s.tol_min > s.tol_max:
                QtWidgets.QMessageBox.warning(self, APP_TITLE, _T('间隙下限不能大于上限。'))
                return None
            if s.search <= s.tol_max:
                QtWidgets.QMessageBox.warning(self, APP_TITLE, _T('搜索半径要大于间隙上限。'))
                return None
            return s

        def run_or_cancel(self):
            if self.worker:
                self.worker.cancel = True
                self.run_btn.setText(_T('正在取消…'))
                self.run_btn.setEnabled(False)
                return
            if not self.files:
                self.status.setText(_T('请先添加模型文件（可直接拖进左侧列表）'))
                return
            s = self._read_settings()
            if not s:
                return
            self._save()
            self.settings = s
            self.run_key = self.model_key()
            self.replay_key, self.replay_parts = None, []
            self.replay_btn.setEnabled(False)
            self.results, self.parts, self.healths = [], [], []
            self._fill_tree()
            self._update_cards()
            self.viewer.clear()
            self.detail.setHtml(self._empty_detail())
            self.log.clear()
            self.prog.setRange(0, 0)
            self.prog.show()
            self.run_btn.setText(_T('取消检测'))
            self.run_btn.setProperty("running", True)
            self.run_btn.style().polish(self.run_btn)
            self.thread = QtCore.QThread()
            self.worker = Worker(list(self.files), s, self.orig_dir)
            self.worker.moveToThread(self.thread)
            self.thread.started.connect(self.worker.run)
            self.worker.log.connect(self._log)
            self.worker.progress.connect(self._progress)
            self.worker.done.connect(self._done)
            self.worker.failed.connect(self._failed)
            self.thread.start()

        def _finish_run(self):
            self.replay_btn.setEnabled(True)
            self.thread.quit()
            self.thread.wait()
            self.thread = self.worker = None
            self.prog.hide()
            self.run_btn.setEnabled(True)
            self.run_btn.setText(_T('开始检测'))
            self.run_btn.setProperty("running", False)
            self.run_btn.style().polish(self.run_btn)

        def _log(self, m):
            self.log.appendPlainText(m)
            if i18n.startswith(m, "已读取"):
                self.status.setText(m)

        def _progress(self, k, n, t):
            if n:
                self.prog.setRange(0, n)
                self.prog.setValue(k)
                self.status.setText(_T('检测中 {k}/{n} · {t}').format(k=k, n=n, t=t))
            else:
                self.status.setText(t)

        def _done(self, parts, results, healths=None):
            self._finish_run()
            self.parts, self.results, self.healths = parts, results, list(healths or [])
            self.replay_key, self.replay_parts = self.run_key, parts
            self._fill_tree()
            self._update_cards()
            for b in self.exp_btns:
                b.setEnabled(bool(results) or bool(self.healths))
            nh = sum(i.level in ("bad", "warn") for h in self.healths for i in h.issues)
            htxt = _T('，零件体检 {nh} 项需注意').format(nh=nh) if self.healths else ""
            if not results and not self.healths:
                self.status.setText(_T('没有找到互相配合的零件。检查单位是否正确、零件是否摆在组装位置。'))
            elif not results:
                self.status.setText(_T('没有互相配合的零件对{htxt}。点击结果查看 3D。').format(htxt=htxt))
            else:
                nb = sum(r.level == "bad" for p in results for r in p.regions)
                self.status.setText(_T('完成：{0} 组配合，{1} 个桩位，{nb} 处不合格{htxt}。点击结果查看 3D 和修改建议。').format(len(results), sum(len(p.pegs) for p in results), nb=nb, htxt=htxt))
                first = self.tree.topLevelItem(0)
                if first:
                    self.tree.setCurrentItem(first.child(0) or first)
            if os.environ.get("PEGCHECK_AUTOFIX"):   # 开发自检：对第一个倒扣自动修复
                for pi, pr in enumerate(self.results):
                    for ri, r in enumerate(pr.regions):
                        if r.kind == "倒扣":
                            it = self._find_item(pi, ri)
                            if it:
                                self.tree.setCurrentItem(it)
                            self.fix_target = pr
                            self._autofix = self.open_fix(auto=os.environ["PEGCHECK_AUTOFIX"])
                            return
            if os.environ.get("PEGCHECK_AUTOTOL"):   # 开发自检：对第一个不合格（没有就第一个）桩位调公差
                hits = [(pi, ri) for pi, pr in enumerate(self.results) for ri, r in enumerate(pr.regions)
                        if r.kind == "桩位"]
                hits.sort(key=lambda h: self.results[h[0]].regions[h[1]].level != "bad")
                if hits:
                    it = self._find_item(*hits[0])
                    if it:
                        self.tree.setCurrentItem(it)
                    pr = self.results[hits[0][0]]
                    self.tol_target = (pr, pr.regions[hits[0][1]])
                    self._autotol = self.open_tol(auto=os.environ["PEGCHECK_AUTOTOL"])
                    return
            if os.environ.get("PEGCHECK_AUTOTHICK"):   # 开发自检：对薄壁面积最大（或指定名字）的零件做布料增厚
                name = os.environ.get("PEGCHECK_THICK_PART")
                cand = [(hi, h) for hi, h in enumerate(self.healths) if not name or h.name == name]
                cand.sort(key=lambda t: -sum(i.area for i in t[1].issues if i.kind == "薄壁"))
                if cand:
                    self.thick_target = cand[0][1]
                    self._autothick = self.open_thick(auto=os.environ["PEGCHECK_AUTOTHICK"])
                    return
            want = os.environ.get("PEGCHECK_SELECT")
            if want:  # 开发自检：截图前选中第一条指定类型的结果（例如 孔壁过薄）
                hit = next(((pi, ri) for pi, pr in enumerate(self.results)
                            for ri, r in enumerate(pr.regions) if r.kind == want), None)
                it = self._find_item(*hit) if hit else None
                if it:
                    self.tree.setCurrentItem(it)
            snap = os.environ.get("PEGCHECK_SNAPSHOT")
            if snap:  # 开发自检：保存窗口截图后退出
                def grab():
                    self.grab().save(snap)
                    QtWidgets.QApplication.quit()
                QtCore.QTimer.singleShot(2500, grab)

        def _failed(self, msg):
            self._finish_run()
            self.status.setText(_T('检测出错，展开“运行日志”查看详情') if "Traceback" in msg else msg)
            if "Traceback" in msg:
                self.log.appendPlainText(msg)
                if self.log.isHidden():
                    self._toggle_log()

        # ---------------- 结果
        def _update_cards(self):
            r = self.results
            if not r and not self.healths:
                for c in (self.c_pair, self.c_peg, self.c_bad, self.c_warn, self.c_health):
                    c.set("–")
                return
            self.c_pair.set(len(r))
            self.c_peg.set(sum(len(p.pegs) for p in r))
            self.c_bad.set(sum(x.level == "bad" for p in r for x in p.regions))
            self.c_warn.set(sum(x.level == "warn" for p in r for x in p.regions))
            self.c_health.set(sum(i.level in ("bad", "warn") for h in self.healths for i in h.issues)
                              if self.healths else "–")

        def _set_filter(self, k):
            self.filter = k
            self._fill_tree()

        def _fill_tree(self, *_):
            self.tree.clear()
            q = self.search_box.text().strip().lower()
            order = {"bad": 0, "warn": 1, "ok": 2, "info": 3}
            pairs = sorted(enumerate(self.results), key=lambda t: (order[t[1].worst_level], t[1].title))
            for pi, pr in pairs:
                if q and q not in pr.a.name.lower() and q not in pr.b.name.lower():
                    continue
                regs = []
                for ri, r in enumerate(pr.regions):
                    if self.filter == "problem" and r.level not in ("bad", "warn"):
                        continue
                    if self.filter == "peg" and r.kind != "桩位":
                        continue
                    regs.append((ri, r))
                if not regs:
                    continue
                lv = pr.worst_level
                npeg = len(pr.pegs)
                nbad = sum(r.level == "bad" for r in pr.regions)
                state = _T('{nbad} 处不合格').format(nbad=nbad) if nbad else LEVEL_TEXT[lv]
                top = QtWidgets.QTreeWidgetItem([_T('{pr_a_name}  ↔  {pr_b_name}     ·  {state}  ·  {npeg} 个桩位').format(pr_a_name=pr.a.name, pr_b_name=pr.b.name, state=state, npeg=npeg)])
                top.setIcon(0, dot_icon(C[lv]))
                f = top.font(0)
                f.setBold(True)
                top.setFont(0, f)
                top.setData(0, Qt.UserRole, (pi, None))
                top.setToolTip(0, _T('{pr_a_name} ↔ {pr_b_name}：{state}，{npeg} 个桩位').format(pr_a_name=pr.a.name, pr_b_name=pr.b.name, state=state, npeg=npeg))
                self.tree.addTopLevelItem(top)
                top.setFirstColumnSpanned(True)
                for ri, r in regs:
                    kind = f"{_T(r.kind)}{r.index}" if r.kind not in ("反向干涉", "倒扣") else _T(r.kind)
                    typ = _T(r.gender) or (_T('切面') if r.kind == "贴合面" else r.feats.get("peg", ""))
                    it = QtWidgets.QTreeWidgetItem([kind, r.verdict, typ, fmt(r.diameter, 2), fmt(r.gap_min),
                                                    fmt(r.gap_mean), fmt(r.gap_max), fmt(r.ecc), fmt(r.end_gap)])
                    it.setIcon(0, dot_icon(C[r.level], 10))
                    it.setForeground(1, QtGui.QColor(C[r.level]))
                    it.setToolTip(1, r.verdict)
                    for c in range(2, 9):
                        it.setTextAlignment(c, Qt.AlignCenter)
                    it.setData(0, Qt.UserRole, (pi, ri))
                    top.addChild(it)
                top.setExpanded(lv in ("bad", "warn") or len(self.results) <= 3)
            # 零件体检
            if self.filter == "peg":
                return
            hs = sorted(enumerate(self.healths), key=lambda t: (order.get(t[1].worst_level, 3), t[1].name))
            for hi, h in hs:
                if q and q not in h.name.lower():
                    continue
                items = [(ii, i) for ii, i in enumerate(h.issues)
                         if self.filter != "problem" or i.level in ("bad", "warn")]
                if self.filter == "problem" and not items:
                    continue
                lv = h.worst_level
                nw = sum(i.level in ("bad", "warn") for i in h.issues)
                cmp = ""
                if h.compare:
                    cmp = _T('  ·  体积 {0:+.1f}%').format(h.compare['dvol'])
                state = _T('{nw} 项需注意').format(nw=nw) if nw else (_T('正常') if lv == "ok" else _T('仅提示'))
                top = QtWidgets.QTreeWidgetItem([_T('零件体检：{h_name}     ·  {state}  ·  {h_volume:,.0f} mm³（树脂约 {h_resin_g:.1f} g）{cmp}').format(h_name=h.name, state=state, h_volume=h.volume, h_resin_g=h.resin_g, cmp=cmp)])
                top.setIcon(0, dot_icon(C[lv if lv in C else "ok"]))
                f = top.font(0)
                f.setBold(True)
                top.setFont(0, f)
                top.setData(0, Qt.UserRole, ("h", hi, None))
                self.tree.addTopLevelItem(top)
                top.setFirstColumnSpanned(True)
                for ii, i in items:
                    val = fmt(i.value, 2) if i.kind == "薄壁" else ""
                    it = QtWidgets.QTreeWidgetItem([_T(i.kind), i.verdict, _T('新') if i.is_new else "", "", val, "", "", "", ""])
                    it.setIcon(0, dot_icon(C[i.level], 10))
                    it.setForeground(1, QtGui.QColor(C[i.level]))
                    it.setToolTip(1, i.verdict)
                    for c in range(2, 9):
                        it.setTextAlignment(c, Qt.AlignCenter)
                    it.setData(0, Qt.UserRole, ("h", hi, ii))
                    top.addChild(it)
                top.setExpanded(lv in ("bad", "warn") and len(self.healths) <= 6)

        def _find_item(self, pi, ri):
            for i in range(self.tree.topLevelItemCount()):
                top = self.tree.topLevelItem(i)
                for j in range(top.childCount()):
                    if top.child(j).data(0, Qt.UserRole) == (pi, ri):
                        return top.child(j)
            return None

        def _select(self, cur, _prev=None):
            if not cur:
                return
            data = cur.data(0, Qt.UserRole)
            if data and data[0] == "h":
                self.fix_btn.hide()
                self.tol_btn.hide()
                self.tol_target = None
                _, hi, ii = data
                h = self.healths[hi]
                self.thick_target = h if ii is None or h.issues[ii].kind == "薄壁" else None
                self.thick_btn.setVisible(self.thick_target is not None)
                self.viewer.show_health(h, self.settings)
                if ii is None:
                    self.detail.setHtml(self._health_html(h))
                    self.viewer.focus(h.part.mesh.bounds.mean(axis=0), float(np.linalg.norm(h.part.mesh.extents)))
                else:
                    i = h.issues[ii]
                    self.detail.setHtml(self._issue_html(h, i))
                    if i.vert_idx is not None and len(i.vert_idx):
                        pts = h.part.mesh.vertices[i.vert_idx]
                        size = float(np.linalg.norm(pts.max(0) - pts.min(0)))
                        self.viewer.focus(pts.mean(axis=0), max(size * 2.5, 6.0))
                return
            pi, ri = data
            pr = self.results[pi]
            self.thick_target = None
            self.thick_btn.hide()
            self.viewer.show_pair(pr, self.settings)
            self.viewer.clear_marks()
            self.fix_target = pr if ri is not None and pr.regions[ri].kind == "倒扣" else None
            self.fix_btn.setVisible(self.fix_target is not None)
            reg = pr.regions[ri] if ri is not None else None
            if reg is not None and reg.kind == "桩位":
                self.tol_target = (pr, reg)
            elif ri is None and pr.pegs:
                self.tol_target = (pr, None)
            else:
                self.tol_target = None
            self.tol_btn.setVisible(self.tol_target is not None)
            if ri is None:
                self.detail.setHtml(self._pair_html(pr))
                if pr.a_mesh is not None:
                    self.viewer.focus(pr.a_mesh.bounds.mean(axis=0), float(np.linalg.norm(pr.a_mesh.extents)))
            else:
                r = pr.regions[ri]
                self.detail.setHtml(self._region_html(pr, r))
                if "pts" in r.feats:        # 桩位穿出 / 孔壁过薄：标记点 + 镜头对准
                    pts = np.asarray(r.feats["pts"])
                    col = (1.0, 0.2, 0.85, 1.0) if r.kind == "桩位穿出" else (1.0, 0.8, 0.0, 1.0)
                    self.viewer.set_b_alpha(0.08)
                    self.viewer.add_points(pts, col)
                    if r.kind == "孔壁过薄":
                        self.viewer.add_points(np.asarray([r.feats["worst"]]), (1.0, 0.25, 0.1, 1.0), 16)
                    size = float(np.linalg.norm(np.ptp(pts, axis=0)))
                    cen = r.feats.get("worst", pts.mean(axis=0))
                    self.viewer.focus(cen, max(size * 1.6, 5.0), r.feats.get("view"))
                elif r.vert_idx is not None and len(r.vert_idx):
                    pts = pr.a_mesh.vertices[r.vert_idx]
                    size = float(np.linalg.norm(pts.max(0) - pts.min(0)))
                    view = None
                    dist = max(size * 2.5, 6.0)
                    if r.kind == "倒扣":   # 挡住的面朝着拔出方向，镜头放到那一侧、拉近看
                        view = pr.a_mesh.vertex_normals[r.vert_idx].sum(axis=0)
                        dist = max(size * 0.9, 3.0)
                    self.viewer.set_b_alpha(0.05 if r.kind == "倒扣" else 0.14)
                    self.viewer.focus(pts.mean(axis=0), dist, view)

        def _toggle_b(self, on):
            self.viewer.show_b = on
            cur = self.viewer.current
            if cur is not None and not isinstance(cur, health.PartHealth):
                self.viewer.current = None
                self.viewer.show_pair(cur, self.settings)
                self._select(self.tree.currentItem())

        def _reset_view(self):
            pr = self.viewer.current
            if isinstance(pr, health.PartHealth):
                m = pr.part.mesh
                self.viewer.focus(m.bounds.mean(axis=0), float(np.linalg.norm(m.extents)))
            elif pr is not None:
                self.viewer.focus(pr.a_mesh.bounds.mean(axis=0), float(np.linalg.norm(pr.a_mesh.extents)))

        def _toggle_log(self):
            vis = self.log.isHidden()
            self.log.setVisible(vis)
            self.log_btn.setText(("▾" if vis else "▸") + _T(' 运行日志'))

        # ---------------- 详情 HTML
        def _empty_detail(self):
            return (_T("<div style='color:{0}; line-height:160%'><b style='color:#e7e9ec'>使用步骤</b><br>1. 在 ZBrush 里保持零件组装好的位置，每个 SubTool 导出一个 STL / OBJ<br>2. 拖进左侧列表，确认单位和间隙范围<br>3. 点“开始检测”，然后点结果查看 3D 和修改建议</div>").format(C['muted']))

        def _pair_html(self, pr):
            lv = pr.worst_level
            n = {k: sum(r.level == k for r in pr.regions) for k in ("bad", "warn", "ok", "info")}
            return (_T("<div style='line-height:165%'><span style='font-size:15px; font-weight:700'>{pr_a_name} ↔ {pr_b_name}</span><br><span style='color:{0}'>● {1}</span>&nbsp;&nbsp;<span style='color:{2}'>{3} 个桩位 · {4} 不合格 · {5} 需注意 · {6} 合适</span><br>").format(C[lv], LEVEL_TEXT[lv], C['muted'], len(pr.pegs), n['bad'], n['warn'], n['ok'], pr_a_name=pr.a.name, pr_b_name=pr.b.name)
                    + (_T("<span style='color:{0}'>无倒扣：{pr_a_name} 可沿 ({1:.2f}, {2:.2f}, {3:.2f}) 直线拔出</span><br>").format(C['ok'], pr.pull[0], pr.pull[1], pr.pull[2], pr_a_name=pr.a.name) if pr.pull else "") +
                    _T("<span style='color:{0}'>3D 中着色的是 {pr_a_name} 的配合区域，半透明的是 {pr_b_name}。展开这一组可逐个查看桩位。</span></div>").format(C['faint'], pr_a_name=pr.a.name, pr_b_name=pr.b.name))

        def _region_html(self, pr, r):
            s = self.settings
            title = f"{_T(r.kind)}{r.index}" if r.kind not in ("反向干涉", "倒扣") else _T(r.kind)
            rows = []
            if r.kind == "桩位":
                rows = [(_T('类型'), _T('{pr_a_name} 上是{r_gender}').format(pr_a_name=pr.a.name, r_gender=_T(r.gender))), (_T('直径'), f"{fmt(r.diameter, 2)} mm"),
                        (_T('单边间隙'), _T('最小 {0} · 平均 <b>{1}</b> · 最大 {2} mm').format(fmt(r.gap_min), fmt(r.gap_mean), fmt(r.gap_max))),
                        (_T('直径间隙'), _T('约 {0} mm').format(fmt(2 * r.gap_mean if r.gap_mean is not None else None))),
                        (_T('偏心'), f"{fmt(r.ecc)} mm"), (_T('端部间隙'), f"{fmt(r.end_gap)} mm"),
                        (_T('目标'), _T('单边 {s_tol_min:.2f}–{s_tol_max:.2f} mm').format(s_tol_min=s.tol_min, s_tol_max=s.tol_max))]
            elif r.kind == "倒扣":
                rows = [(_T('挡住量'), _T('约 {0:.2f} mm').format(r.feats['depth'])), (_T('挡住面积'), f"{r.area:.1f} mm²")]
            elif r.kind == "桩位穿出":
                rows = [(_T('桩'), _T('{0} 的{1}').format(r.feats['male'], r.feats['peg'])), (_T('露出面积'), f"{r.area:.1f} mm²"),
                        (_T('伸出表面'), _T('约 {0:.2f} mm').format(r.feats['out']))]
            elif r.kind == "孔壁过薄":
                rows = [(_T('孔'), _T('{0} 上，配 {1}').format(r.feats['host'], r.feats['peg'])), (_T('最薄'), f"<b>{r.feats['wall']:.2f}</b> mm"),
                        (_T('要求'), f"≥ {s.peg_min_wall:.1f} mm"), (_T('薄区面积'), f"{r.area:.1f} mm²")]
            elif r.gap_min is not None:
                rows = [(_T('间隙'), _T('最小 {0} · 平均 {1} · 最大 {2} mm').format(fmt(r.gap_min), fmt(r.gap_mean), fmt(r.gap_max))),
                        (_T('面积'), f"{r.area:.1f} mm²")]
            tr = "".join(f"<tr><td style='color:{C['muted']}; padding:2px 14px 2px 0'>{k}</td><td>{v}</td></tr>"
                         for k, v in rows)
            tips = "".join(f"<li style='margin-bottom:4px'>{t}</li>" for t in advice(r, s))
            pos = ", ".join(f"{x:.2f}" for x in r.center)
            return (_T("<div style='line-height:160%'><span style='font-size:15px; font-weight:700'>{title}</span>&nbsp;&nbsp;<span style='color:{0}; font-weight:600'>● {r_verdict}</span><br><span style='color:{1}'>{pr_a_name} ↔ {pr_b_name} · 位置 ({pos})</span><div style='margin-top:8px; color:{2}; font-weight:600'>建议</div><ul style='margin-top:2px; margin-left:-20px'>{tips}</ul><table style='margin-top:4px'>{tr}</table></div>").format(C[r.level], C['faint'], C['muted'], title=title, r_verdict=r.verdict, pr_a_name=pr.a.name, pr_b_name=pr.b.name, pos=pos, tips=tips, tr=tr))

        def _health_html(self, h):
            s = self.settings
            lv = h.worst_level
            rows = [(_T('体积'), _T('{h_volume:,.1f} mm³ · 树脂约 {h_resin_g:.1f} g').format(h_volume=h.volume, h_resin_g=h.resin_g)),
                    (_T('表面积'), f"{h.area:,.0f} mm²"),
                    (_T('结构'), _T('{h_shells} 个壳 · {h_holes} 处破洞 · {h_genus} 个环（穿通的洞）').format(h_shells=h.shells, h_holes=h.holes, h_genus=h.genus)),
                    (_T('封闭'), _T('是') if h.watertight else _T('否'))]
            if h.compare:
                c = h.compare
                rows += [(_T('对比原件'), _T('体积 {0:,.1f} → {1:,.1f} mm³（{2:+.1f}%）').format(c['vol0'], c['vol1'], c['dvol'])),
                         (_T('改动'), _T('约 {0:,.0f} mm² 表面，最远移动 {1:.2f} mm').format(c['changed_area'], c['max_move'])),
                         (_T('环'), f"{c['genus0']} → {c['genus1']}")]
            tr = "".join(f"<tr><td style='color:{C['muted']}; padding:2px 14px 2px 0'>{k}</td><td>{v}</td></tr>"
                         for k, v in rows)
            lvt = {"ok": _T('正常'), "info": _T('仅提示'), "warn": _T('需注意'), "bad": _T('不合格')}[lv]
            return (_T("<div style='line-height:165%'><span style='font-size:15px; font-weight:700'>{h_name}</span>&nbsp;&nbsp;<span style='color:{0}'>● {lvt}</span><table style='margin-top:6px'>{tr}</table><div style='color:{1}; margin-top:6px'>3D 颜色：红 = 薄于 {2:.2f} mm，橙 = 薄于 {s_min_wall:.2f} mm").format(C[lv if lv in C else 'ok'], C['faint'], s.min_wall * 0.5, h_name=h.name, lvt=lvt, tr=tr, s_min_wall=s.min_wall) + (_T('，蓝灰 = 和原件相比改动过的地方') if h.compare else "") +
                    _T('。展开这一项可逐个定位问题。</div></div>'))

        def _issue_html(self, h, i):
            tips = {
                "薄壁": _T('这里比设定的最小壁厚还薄，打印后容易断、去支撑或打磨时会碰坏；翻硅胶模时容易撕模、灌不满。可以在 ZBrush 里加厚、把锋利的边修圆，或者改成一体不分件。'),
                "破洞": _T('网格这里没有封闭。切片软件可能自动补洞也可能出错，最好在 ZBrush 里 Close Holes 或 DynaMesh。'),
                "碎块": _T('和主体不相连的小碎片，打印时会掉进料槽或成为废料。确认不需要的话删掉。'),
                "内部空腔": _T('零件内部有一个封闭的空腔（气泡）。光固化打印时里面会残留液态树脂，可能鼓包开裂；需要的话开排液孔或填实。'),
                "反向壳": _T('一个法线朝里的独立壳，切片软件可能把它当成负体积。通常是残留的多余网格，确认后删掉。'),
                "新增环": _T('和原件相比多出了穿通的洞或圈，通常是切削切穿了薄的地方。翻模时需要额外分模线或型芯，打印没问题但要确认外观是否接受。'),
                "体积变化": _T('和原件相比体积变化很大，说明切掉或补上了不少材料，建议在 ZBrush 里叠在原件上目视对比。'),
                "零厚度接触": _T('两个表面只在一点或一条线上贴住（零厚度）。多数切片软件能处理，个别会报非流形错误。'),
                "非流形边": _T('有边被三个以上的面共用，切片软件可能出错。'),
            }
            pos = ", ".join(f"{x:.2f}" for x in i.center)
            extra = ""
            if i.kind == "薄壁":
                extra = _T('<br>最薄约 <b>{0}</b> mm · 面积约 {i_area:.1f} mm²').format(fmt(i.value, 2), i_area=i.area)
            return (_T("<div style='line-height:160%'><span style='font-size:15px; font-weight:700'>{i_kind}</span>&nbsp;&nbsp;<span style='color:{0}; font-weight:600'>● {i_verdict}</span><br><span style='color:{1}'>{h_name} · 位置 ({pos})</span>{extra}<div style='margin-top:8px; color:{2}; font-weight:600'>说明</div><div>{3}</div></div>").format(C[i.level], C['faint'], C['muted'], tips.get(i.kind, ''), i_kind=_T(i.kind), i_verdict=i.verdict, h_name=h.name, pos=pos, extra=extra))

        # ---------------- 倒扣自动修复
        def open_fix(self, auto=None):
            pr = getattr(self, "fix_target", None)
            if pr is None:
                return
            dlg = FixDialog(self, pr, self.settings, auto=auto)
            if auto:
                dlg.show()
                return dlg
            dlg.exec()

        # ---------------- 桩位公差调整
        def open_tol(self, auto=None):
            tg = getattr(self, "tol_target", None)
            if tg is None:
                return
            dlg = TolDialog(self, tg[0], self.settings, region=tg[1], auto=auto)
            if auto:
                dlg.show()
                return dlg
            dlg.exec()

        # ---------------- 布料增厚
        def open_thick(self, auto=None):
            h = getattr(self, "thick_target", None)
            if h is None:
                return
            dlg = ThickDialog(self, h.part, self.parts, self.settings, auto=auto)
            if auto:
                dlg.show()
                return dlg
            dlg.exec()

        # ---------------- 导出
        def export_html(self):
            p, _ = QtWidgets.QFileDialog.getSaveFileName(self, _T('导出报告'), _T('桩位公差报告.html'), "HTML (*.html)")
            if p:
                core.export_html(self.results, self.settings, p, self.parts, healths=self.healths)
                webbrowser.open("file:///" + p.replace("\\", "/"))

        def export_csv(self):
            p, _ = QtWidgets.QFileDialog.getSaveFileName(self, _T('导出表格'), _T('桩位公差.csv'), "CSV (*.csv)")
            if p:
                core.export_csv(self.results, p, healths=self.healths)
                self.status.setText(_T('已导出 {p}').format(p=p))

        def export_heat(self):
            d = QtWidgets.QFileDialog.getExistingDirectory(self, _T('选择保存色图的文件夹'))
            if not d:
                return
            for pr in self.results:
                o, ply = core.export_heatmap(pr, self.settings, d)
                self._log(_T('已导出 {o}\n        {ply}').format(o=o, ply=ply))
            for h in self.healths:
                if any(i.kind == "薄壁" for i in h.issues):
                    self._log(_T('已导出 {0}').format(health.export_thickness(h, self.settings, d)))
            self.status.setText(_T('色图已导出到 {d}（OBJ 可导回 ZBrush 看颜色）').format(d=d))
            QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(d))

        def closeEvent(self, e):
            self._save()
            if self.worker:
                self.worker.cancel = True
                self.thread.quit()
                self.thread.wait(3000)
            super().closeEvent(e)

    # ------------------------------------------------------------- 启动
    QtWidgets.QApplication.setHighDpiScaleFactorRoundingPolicy(Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)
    if sys.platform == "win32":
        try:
            import ctypes
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("PegCheck.App")
        except Exception:
            pass
    app = QtWidgets.QApplication(sys.argv)
    # Qt 自带按钮（是/否、取消、打开文件对话框等）跟随界面语言；英文是 Qt 默认，不用加载
    qt_lang = {"zh": "zh_CN", "ja": "ja"}.get(i18n.LANG)
    if qt_lang:
        tr_qt = QtCore.QTranslator(app)
        if tr_qt.load("qtbase_" + qt_lang, QtCore.QLibraryInfo.path(QtCore.QLibraryInfo.TranslationsPath)):
            app.installTranslator(tr_qt)
    app.setStyle("Fusion")
    pal = app.palette()
    for role, col in ((QtGui.QPalette.Window, C["bg"]), (QtGui.QPalette.Base, C["card"]),
                      (QtGui.QPalette.Text, C["text"]), (QtGui.QPalette.WindowText, C["text"]),
                      (QtGui.QPalette.Button, C["card2"]), (QtGui.QPalette.ButtonText, C["text"]),
                      (QtGui.QPalette.Highlight, "#2f3a46"), (QtGui.QPalette.HighlightedText, C["text"]),
                      (QtGui.QPalette.AlternateBase, "#252a31")):
        pal.setColor(role, QtGui.QColor(col))
    app.setPalette(pal)
    app.setStyleSheet(QSS)
    app.glprobe = GLProbe(QtCore.QSettings("PegCheck", "PegCheck"))   # 后台先试画一帧 3D
    w = Main()
    if sys.platform == "win32":  # 深色标题栏
        try:
            import ctypes
            v = ctypes.c_int(1)
            ctypes.windll.dwmapi.DwmSetWindowAttribute(int(w.winId()), 20, ctypes.byref(v), ctypes.sizeof(v))
        except Exception:
            pass
    if os.environ.get("PEGCHECK_TESTPOS"):   # 开发自检：在主显示器左上角打开、不抢焦点
        w.setAttribute(Qt.WA_ShowWithoutActivating)
        w.move(app.primaryScreen().availableGeometry().topLeft() + QtCore.QPoint(20, 20))
    w.show()
    # 命令行传入的文件/文件夹直接加入
    if len(sys.argv) > 1:
        if sys.argv[1:] in (["--sample", "blocked"], ["--sample", "clear"]):
            from replay import BOW, sample_parts
            paths = [BOW, *sample_parts(sys.argv[2] == "blocked")]
            missing = [str(p) for p in paths if not p.is_file()]
            if missing:
                QtWidgets.QMessageBox.warning(w, APP_TITLE, _T('样例网格缺失：') + chr(10) + chr(10).join(missing))
            else:
                w.unit.setCurrentIndex(0)
                w.scale.setValue(1)
                w.split.setChecked(False)
                w.add_paths([str(p) for p in paths])
                QtCore.QTimer.singleShot(0, w.open_replay)
        else:
            w.add_paths(sys.argv[1:])
        if os.environ.get("PEGCHECK_ORIG"):   # 开发自检：指定对比原件文件夹
            w._set_orig(os.environ["PEGCHECK_ORIG"])
        if os.environ.get("PEGCHECK_AUTORUN"):
            QtCore.QTimer.singleShot(500, w.run_or_cancel)
    return app.exec()


def _selftest(out_path, files):
    """隐藏的自检模式：PegCheck.exe --selftest 结果.txt a.stl b.stl"""
    s = core.Settings()
    lines = []
    try:
        parts = core.load_parts(files, s, log=lines.append)
        res = core.check_all(parts, s, log=lines.append)
        for pr in res:
            lines += ["\t".join(map(str, row)) for row in core.rows_for(pr)]
        for pr in res:            # 有倒扣就顺便跑一遍自动切分修复（确认 manifold3d 等已打包）
            if any(r.kind == "倒扣" for r in pr.regions):
                import pegcheck_fix as fx
                fix = fx.plan(pr, s, log=lambda m: None)
                lines += ["FIX\t" + "\t".join(map(str, fx.plan_row(p))) for p in fix.plans]
                break
        for h in health.check_parts(parts, s, log=lines.append):
            lines += [f"HEALTH\t{h.name}\t{i.kind}\t{i.verdict}\t{i.level}" for i in h.issues]
        from PySide6 import QtWidgets  # noqa: F401  确认界面组件已打包
        import pyqtgraph.opengl  # noqa: F401
        lines.append("SELFTEST OK")
    except Exception:
        lines.append(traceback.format_exc())
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main() or 0)
