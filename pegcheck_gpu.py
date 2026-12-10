# -*- coding: utf-8 -*-
"""可选 GPU 加速（OpenGL 4.3 compute shader，N 卡 / A 卡 / 核显通用；不依赖 CUDA、torch）。

安全做法：所有 GPU 计算都在一个单独的子进程里跑（离屏 OpenGL 上下文）。
显卡驱动崩溃 / 卡死 / 不支持 4.3 时只是这个子进程没了，主程序自动改用 CPU 算，结果不变。
- 子进程第一次被用到时才启动，自检：编译着色器 + 算一个小例子和 CPU 对拍，不一致就不用 GPU。
- 每次派发的工作量按实测耗时自动切小（目标约 30ms 一批），不会触发 Windows 显卡超时重置（TDR），
  桌面也不卡；省电 / 均衡档每批之间再让出一点时间给别的程序用显卡。
- 任何一步出错：记下原因（界面日志里能看到），本次运行之后都走 CPU。

对外只有：set_mode("自动"/"关")、available()、status()、以及各个加速函数（失败返回 None，调用方回落 CPU）。
"""
from pegcheck_i18n import _T
import os
import sys
import threading
import time

MODES = ("自动", "关")
DEFAULT = "自动"
_state = {"mode": DEFAULT}
_lock = threading.Lock()
_server = None          # 主进程里：_Server 实例
_disabled = ""          # 非空 = 本次运行不再用 GPU 的原因

TIMEOUT = 120.0         # 一次请求最多等多久（秒），超时当作驱动卡死，杀掉子进程改用 CPU


def set_mode(mode):
    if mode not in MODES:
        mode = DEFAULT
    _state["mode"] = mode
    if os.environ.get("PEGCHECK_GPU", "").lower() == "off":
        _state["mode"] = "关"
    return _state["mode"]          # 关的时候子进程留着闲置（不占资源），再打开不用重新初始化


def mode():
    return _state["mode"]


def enabled():
    return _state["mode"] != "关" and os.environ.get("PEGCHECK_GPU", "").lower() != "off" and not _disabled


def status():
    """给界面 / 日志看的一句话。"""
    if _state["mode"] == "关" or os.environ.get("PEGCHECK_GPU", "").lower() == "off":
        return _T('GPU 加速：关')
    if _disabled:
        return _T('GPU 加速：未使用（{_disabled}），已改用 CPU').format(_disabled=_disabled)
    if _server is not None and _server.info:
        return _T('GPU 加速：{_server_info}').format(_server_info=_server.info)
    return _T('GPU 加速：自动（用到时启动）')


def _disable(why):
    global _disabled, _server
    _disabled = why or _T('GPU 出错')
    s, _server = _server, None
    if s is not None:
        s.kill()


def reset():
    """清掉“本次运行不再用 GPU”的标记（测试用 / 用户换了驱动后重试）。"""
    global _disabled
    shutdown()
    _disabled = ""


def shutdown():
    global _server
    with _lock:
        s, _server = _server, None
    if s is not None:
        s.kill()


def _get_server():
    """返回可用的 GPU 子进程；不可用返回 None（并记下原因）。"""
    global _server
    if not enabled():
        return None
    with _lock:
        if _server is None and not _disabled:
            try:
                _server = _Server()
            except Exception as e:
                _disable(str(e) or type(e).__name__)
        return _server


class _Missing(Exception):
    pass


_MISSING = "mesh-missing"


def call(op, params, arrays, timeout=None):
    """在 GPU 子进程里跑 op。返回结果数组的元组；任何失败返回 None（调用方用 CPU 算）。"""
    srv = _get_server()
    if srv is None:
        return None
    params = dict(params, frac=_budget_frac())
    try:
        return srv.request(op, params, arrays, timeout or TIMEOUT)
    except _Missing:
        return _MISSING
    except Exception as e:
        with _lock:
            _disable(str(e) if isinstance(e, RuntimeError) else f"{type(e).__name__}: {e}")
        return None


# --------------------------------------------------------------------------- #
# 加速函数（主进程调用；返回 None = 请用 CPU 算）
# --------------------------------------------------------------------------- #
_keys = {}              # id(三角形数组) -> (弱引用, 缓存号)
_next_key = [0]
MIN_RAY_TRIS = 3000     # 挡面三角形太少时 CPU 本来就快


def _mesh_key(tri):
    import weakref
    with _lock:
        k = _keys.get(id(tri))
        if k is not None and k[0]() is tri:
            return k[1], False
        _next_key[0] += 1
        key = _next_key[0]
        try:
            ref = weakref.ref(tri)
        except TypeError:
            return key, True
        _keys[id(tri)] = (ref, key)
        weakref.finalize(tri, _keys.pop, id(tri), None)
        return key, True


def ray_t(pts, dirs, tri, fn, exits=False, after=None):
    """同 pegcheck_undercut._ray_t，但 dirs 可以是一个方向 (3,) 或每个点自己的方向 (n,3)。
    tri 必须是同一个数组对象才能复用 GPU 上已建好的 BVH。GPU 不可用时返回 None。"""
    if not enabled() or len(tri) < MIN_RAY_TRIS or not len(pts):
        return None
    import numpy as np
    key, new = _mesh_key(tri)
    srv = _get_server()
    if srv is None:
        return None
    sent = srv.__dict__.setdefault("sent", set())
    if key in sent and not new:
        args = (None, None)
    else:
        args = (np.asarray(tri, np.float64), np.asarray(fn, np.float64))
    params = {"key": key, "exits": bool(exits)}
    pts = np.asarray(pts, np.float64)
    after = None if after is None else np.asarray(after, np.float64)
    out = call("ray", params, (*args, pts, np.asarray(dirs, np.float64), after))
    if out is _MISSING:
        # 子进程按大小淘汰了这个网格：重新带上网格再来一次
        out = call("ray", params, (np.asarray(tri, np.float64), np.asarray(fn, np.float64),
                                   pts, np.asarray(dirs, np.float64), after))
    if out is None:
        return None
    sent.add(key)
    return out[0]


# --------------------------------------------------------------------------- #
# 主进程：子进程管理
# --------------------------------------------------------------------------- #
class _Server:
    def __init__(self):
        import multiprocessing as mp
        ctx = mp.get_context("spawn")
        self.conn, child = ctx.Pipe()
        self.proc = ctx.Process(target=_child_main, args=(child, _budget_frac()), daemon=True)
        self.proc.start()
        child.close()
        self.req_lock = threading.Lock()
        self.info = ""
        if not self.conn.poll(30):
            self.kill()
            raise RuntimeError(_T('显卡初始化超时'))
        try:
            ok, info = self.conn.recv()
        except EOFError:
            self.proc.join(3)                      # 先等进程真正退出，才拿得到退出码
            code = self.proc.exitcode
            self.kill()
            raise RuntimeError(_T('显卡驱动初始化时出错（代码 {0:#x}）').format((code or 0) & 0xffffffff))
        if not ok:
            self.kill()
            raise RuntimeError(info)
        self.info = info

    def request(self, op, params, arrays, timeout):
        with self.req_lock:
            try:
                self.conn.send((op, params, arrays))
                t0 = time.time()
                while not self.conn.poll(0.5):
                    if not self.proc.is_alive():
                        break
                    if time.time() - t0 > timeout:
                        raise RuntimeError(_T('显卡计算超时（驱动可能卡住）'))
                ok, out = self.conn.recv()
            except (EOFError, OSError):
                self.proc.join(3)
                raise RuntimeError(_T('显卡计算进程意外退出（代码 {0:#x}，多半是显卡驱动出错）').format((self.proc.exitcode or 0) & 0xffffffff))
        if not ok:
            if out == _MISSING:
                raise _Missing()
            raise RuntimeError(out)
        return out

    def kill(self):
        try:
            self.conn.close()
        except Exception:
            pass
        try:
            if self.proc.is_alive():
                self.proc.kill()
            self.proc.join(2)
        except Exception:
            pass


def _budget_frac():
    try:
        import pegcheck_perf as perf
        return perf.MODES.get(perf.mode(), 0.5)
    except Exception:
        return 0.5


# --------------------------------------------------------------------------- #
# 子进程：离屏 OpenGL 4.3 上下文 + compute shader
# --------------------------------------------------------------------------- #
class _GL:
    def __init__(self, frac):
        os.environ.setdefault("QT_LOGGING_RULES", "*=false")
        from PySide6 import QtGui
        self.app = QtGui.QGuiApplication.instance() or QtGui.QGuiApplication(["pegcheck-gpu"])
        fmt = QtGui.QSurfaceFormat()
        fmt.setVersion(4, 3)
        fmt.setProfile(QtGui.QSurfaceFormat.CoreProfile)
        self.ctx = QtGui.QOpenGLContext()
        self.ctx.setFormat(fmt)
        if not self.ctx.create():
            raise RuntimeError(_T('无法创建 OpenGL 上下文'))
        f = self.ctx.format()
        if (f.majorVersion(), f.minorVersion()) < (4, 3):
            raise RuntimeError(_T('显卡只支持 OpenGL {0}.{1}（需要 4.3）').format(f.majorVersion(), f.minorVersion()))
        self.surf = QtGui.QOffscreenSurface()
        self.surf.setFormat(f)
        self.surf.create()
        if not self.ctx.makeCurrent(self.surf):
            raise RuntimeError(_T('无法激活 OpenGL 上下文'))
        from OpenGL import GL
        self.GL = GL
        self.renderer = GL.glGetString(GL.GL_RENDERER).decode("utf-8", "replace").strip()
        self.progs = {}
        self.bufs = []
        self.frac = frac            # 档位：<1 时每批之间让出一点显卡时间
        self.target = 0.03          # 每批目标耗时（秒）

    def program(self, name, src):
        p = self.progs.get(name)
        if p is None:
            GL = self.GL
            sh = GL.glCreateShader(GL.GL_COMPUTE_SHADER)
            GL.glShaderSource(sh, src)
            GL.glCompileShader(sh)
            if not GL.glGetShaderiv(sh, GL.GL_COMPILE_STATUS):
                raise RuntimeError(_T('着色器编译失败：') + GL.glGetShaderInfoLog(sh).decode("utf-8", "replace")[:300])
            p = GL.glCreateProgram()
            GL.glAttachShader(p, sh)
            GL.glLinkProgram(p)
            if not GL.glGetProgramiv(p, GL.GL_LINK_STATUS):
                raise RuntimeError(_T('着色器链接失败：') + GL.glGetProgramInfoLog(p).decode("utf-8", "replace")[:300])
            self.progs[name] = p
        return p

    def ssbo(self, binding, arr):
        """上传数组到 SSBO（不走 PyOpenGL 的数组转换：那条路在本机会破坏堆内存）。"""
        import ctypes
        import numpy as np
        GL = self.GL
        arr = np.ascontiguousarray(arr)
        b = GL.glGenBuffers(1)
        GL.glBindBuffer(GL.GL_SHADER_STORAGE_BUFFER, b)
        n = max(arr.nbytes, 16)
        GL.glBufferData(GL.GL_SHADER_STORAGE_BUFFER, n, None, GL.GL_DYNAMIC_COPY)
        if arr.nbytes:
            GL.glBufferSubData(GL.GL_SHADER_STORAGE_BUFFER, 0, arr.nbytes, ctypes.c_void_p(arr.ctypes.data))
        GL.glBindBufferBase(GL.GL_SHADER_STORAGE_BUFFER, binding, b)
        self.bufs.append(b)
        return b

    def read(self, b, out):
        import ctypes
        GL = self.GL
        GL.glBindBuffer(GL.GL_SHADER_STORAGE_BUFFER, b)
        GL.glGetBufferSubData(GL.GL_SHADER_STORAGE_BUFFER, 0, out.nbytes, ctypes.c_void_p(out.ctypes.data))
        return out

    def free(self):
        if self.bufs:
            import numpy as np
            self.GL.glDeleteBuffers(len(self.bufs), np.array(self.bufs, np.uint32))
            self.bufs = []

    def run(self, prog, n, uniforms, cost_per_item=1.0):
        """把 n 个工作项分批派发（每批 64 的倍数），按实测耗时自动调整批大小。
        uniforms：{名字: (类型, 值)}，类型 'i' / 'f' / 'v3'。着色器用 uniform int u_base 作批起点。"""
        GL = self.GL
        GL.glUseProgram(prog)
        for k, (t, v) in uniforms.items():
            loc = GL.glGetUniformLocation(prog, k)
            if loc < 0:
                continue
            if t == "i":
                GL.glUniform1i(loc, int(v))
            elif t == "f":
                GL.glUniform1f(loc, float(v))
            elif t == "v3":
                GL.glUniform3f(loc, float(v[0]), float(v[1]), float(v[2]))
        lb = GL.glGetUniformLocation(prog, "u_base")
        ln = GL.glGetUniformLocation(prog, "u_n")
        GL.glUniform1i(ln, int(n))
        batch = max(64, int(getattr(self, "_rate", 2e9) / max(cost_per_item, 1.0) * self.target) // 64 * 64)
        i = 0
        while i < n:
            m = min(batch, n - i)
            GL.glUniform1i(lb, i)
            t0 = time.perf_counter()
            GL.glDispatchCompute((m + 63) // 64, 1, 1)
            GL.glFinish()
            dt = time.perf_counter() - t0
            rate = m * max(cost_per_item, 1.0) / max(dt, 1e-4)
            self._rate = rate if not hasattr(self, "_rate") else 0.5 * self._rate + 0.5 * rate
            batch = max(64, min(1 << 22, int(self._rate / max(cost_per_item, 1.0) * self.target) // 64 * 64))
            i += m
            if self.frac < 1.0:
                time.sleep(dt * (1.0 / self.frac - 1.0))   # 均衡档：显卡约一半时间在算；省电档：约四分之一
        GL.glMemoryBarrier(GL.GL_ALL_BARRIER_BITS)


def _child_main(conn, frac):
    """GPU 子进程主循环。驱动在这里崩溃只会让这个进程退出。"""
    if os.name == "nt":
        try:                       # 驱动崩溃时不弹“程序已停止工作”对话框，直接退出（主进程会改用 CPU）
            import ctypes
            ctypes.windll.kernel32.SetErrorMode(0x0001 | 0x0002 | 0x8000)
        except Exception:
            pass
    try:
        import numpy as np
        import pegcheck_gpu_kernels as K
        gl = _GL(frac)
        K.selftest(gl)
        conn.send((True, _T('{gl_renderer}（OpenGL compute）').format(gl_renderer=gl.renderer)))
    except Exception as e:
        try:
            conn.send((False, f"{type(e).__name__}: {e}"[:300]))
        except Exception:
            pass
        return
    while True:
        try:
            msg = conn.recv()
        except (EOFError, OSError):
            return
        try:
            op, params, arrays = msg
            crash = os.environ.get("PEGCHECK_GPU_CRASHTEST", "")
            if crash == "crash":                 # 测试用：模拟显卡驱动崩溃
                os._exit(0xC0000005 & 0x7FFFFFFF)
            if crash == "hang":                  # 测试用：模拟驱动卡死
                time.sleep(3600)
            gl.frac = params.get("frac", gl.frac)
            out = K.OPS[op](gl, params, *arrays)
            gl.free()
            conn.send((True, out))
        except Exception as e:
            gl.free()
            try:
                missing = isinstance(e, KeyError) and e.args == ("mesh-missing",)
                conn.send((False, "mesh-missing" if missing else f"{type(e).__name__}: {e}"[:300]))
            except Exception:
                return
