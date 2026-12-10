"""离屏 3D 视图：用显卡在后台帧缓冲里画，再当成图片贴到普通控件上。

pyqtgraph 自带的 GLViewWidget 基于 QOpenGLWidget，会让整个窗口改走 OpenGL 合成；
在装了 Parsec / 向日葵 / MuMu 等虚拟显示器驱动的电脑上，会随机出现 3D 黑屏或整窗白屏卡死。
这里复用 pyqtgraph 的相机、鼠标操作和绘制逻辑（GLViewMixin），只把输出换成离屏帧缓冲，
窗口本身保持普通绘制，不受影响。
"""
from pegcheck_i18n import _T
from OpenGL import GL
from PySide6 import QtCore, QtGui, QtOpenGL, QtWidgets
from pyqtgraph.opengl.GLViewWidget import GLViewMixin


_SHARE_CTX = None   # 第一个离屏 GL 环境，后建的都和它共享资源

class OffscreenGLView(GLViewMixin, QtWidgets.QWidget):
    def __init__(self, parent=None):
        self._ctx = None
        self._surf = None
        self._fbo = None
        self._img = None
        self._pending = False
        self.error = None
        super().__init__(parent)
        self.setFocusPolicy(QtCore.Qt.FocusPolicy.ClickFocus)
        self.setAttribute(QtCore.Qt.WidgetAttribute.WA_OpaquePaintEvent)
        self.setMinimumSize(20, 20)

    # ---- GLViewMixin 需要的 QOpenGLWidget 接口
    def context(self):
        return self._ctx

    def isValid(self):
        return self._ctx is not None

    def makeCurrent(self):
        if self._ctx is not None:
            self._ctx.makeCurrent(self._surf)
            if self._fbo is not None:
                self._fbo.bind()

    def doneCurrent(self):
        if self._ctx is not None:
            self._ctx.doneCurrent()

    def addItem(self, item):
        if self._ctx is not None:
            self._ctx.makeCurrent(self._surf)    # 已初始化时 addItem 会立刻建显存缓冲
        super().addItem(item)

    def grabFramebuffer(self):
        self._render(force=True)
        return QtGui.QImage(self._img) if self._img is not None else QtGui.QImage()

    # ---- 重绘：合并多次请求，下一轮事件循环里画一次
    def update(self, *args):
        if args:
            return QtWidgets.QWidget.update(self, *args)
        if not self._pending:
            self._pending = True
            QtCore.QTimer.singleShot(0, self._render)

    def _ensure(self):
        if self._ctx is not None:
            return True
        fmt = QtGui.QSurfaceFormat.defaultFormat()
        fmt.setDepthBufferSize(24)
        ctx = QtGui.QOpenGLContext()
        ctx.setFormat(fmt)
        # 所有离屏视图共享同一组 GL 资源：pyqtgraph 的着色器程序全局只编译一次，
        # 不共享的话第二个窗口（各种对话框里的 3D）用到别的环境的程序编号，会报 GLError 1281、画面全黑
        global _SHARE_CTX
        if _SHARE_CTX is not None:
            ctx.setShareContext(_SHARE_CTX)
        if not ctx.create():
            self.error = _T('无法创建 OpenGL 环境')
            return False
        surf = QtGui.QOffscreenSurface()
        surf.setFormat(ctx.format())
        surf.create()
        if not surf.isValid() or not ctx.makeCurrent(surf):
            self.error = _T('无法创建离屏绘制表面')
            return False
        self._ctx, self._surf = ctx, surf
        if _SHARE_CTX is None:
            _SHARE_CTX = ctx            # 模块级强引用，窗口关掉也不释放，后面的环境一直能挂上来
        self.initializeGL()
        return True

    def _render(self, force=False):
        self._pending = False
        if not force and not self.isVisible() and self._img is not None:
            return
        try:
            if not self._ensure():
                QtWidgets.QWidget.update(self)
                return
            dpr = self.devicePixelRatioF()
            w, h = max(1, int(self.width() * dpr)), max(1, int(self.height() * dpr))
            self._ctx.makeCurrent(self._surf)
            if self._fbo is None or self._fbo.width() != w or self._fbo.height() != h:
                f = QtOpenGL.QOpenGLFramebufferObjectFormat()
                f.setAttachment(QtOpenGL.QOpenGLFramebufferObject.Attachment.CombinedDepthStencil)
                f.setSamples(4)                      # 抗锯齿
                self._fbo = QtOpenGL.QOpenGLFramebufferObject(QtCore.QSize(w, h), f)
            self._fbo.bind()
            GL.glViewport(0, 0, w, h)
            GL.glDepthMask(True)          # 半透明零件会关掉深度写入，残留下来会让下一帧清不掉深度、前后错乱
            vp = self.getViewport()
            self.paint(region=vp, viewport=vp)
            GL.glFinish()
            img = self._fbo.toImage()
            self._fbo.release()
            img.setDevicePixelRatio(dpr)
            self._img = img
            self.error = None
        except Exception as exc:                     # 显卡出错时不影响主窗口
            self.error = _T('3D 绘制出错：{exc}').format(exc=exc)
        QtWidgets.QWidget.update(self)

    def paintEvent(self, ev):
        p = QtGui.QPainter(self)
        bg = QtGui.QColor.fromRgbF(*self.opts["bgcolor"])
        if self._img is None:
            p.fillRect(self.rect(), bg)
        else:
            p.drawImage(0, 0, self._img)
            iw, ih = self._img.width() / self._img.devicePixelRatio(), self._img.height() / self._img.devicePixelRatio()
            if iw < self.width() or ih < self.height():   # 窗口刚拉大、新图还没画好
                p.fillRect(QtCore.QRectF(iw, 0, self.width() - iw, self.height()), bg)
                p.fillRect(QtCore.QRectF(0, ih, iw, self.height() - ih), bg)
        if self.error:
            p.setPen(QtGui.QColor("#e5484d"))
            p.drawText(self.rect().adjusted(8, 8, -8, -8), QtCore.Qt.AlignmentFlag.AlignTop | QtCore.Qt.TextFlag.TextWordWrap,
                       self.error)
        p.end()

    def resizeEvent(self, ev):
        super().resizeEvent(ev)
        self.update()

    def showEvent(self, ev):
        super().showEvent(ev)
        self.update()
