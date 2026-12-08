# -*- coding: utf-8 -*-
"""CPU 占用调度（不要在这里 import numpy：early_env 必须在 numpy 载入之前调用）

以前满载的原因：读模型开多个子进程 × 每个子进程里 OpenBLAS 默认开满所有核 × KD 树查询也用全部核，
三层叠加把 CPU 吃满、桌面卡顿。现在：
- 数学库（OpenBLAS / OpenMP / MKL）线程封顶，子进程继承；
- 档位决定总线程预算：并行任务数、KD 树查询线程都在预算里分；
- 省电 / 均衡档把进程设成“低于正常”优先级：再忙也让桌面和其他程序先跑，不会卡死。
- GPU 加速（自动 / 关）：射线求交放到显卡上（OpenGL compute，单独子进程，驱动出错自动回落 CPU），
  显卡也按档位分批让出时间（见 pegcheck_gpu）。
"""
import os

MODES = {"省电": 0.25, "均衡": 0.5, "全速": 1.0}
DEFAULT = "均衡"
GPU_MODES = ("自动", "关")
GPU_DEFAULT = "自动"
_state = {"mode": DEFAULT}


def early_env(blas_threads=4):
    """程序最开始调用（numpy 载入前）：限制数学库线程。用户自己设过环境变量的不覆盖。"""
    for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ.setdefault(k, str(blas_threads))


class single_thread_children:
    """with 块里新开的子进程，数学库只用 1 个线程（多进程读模型时，进程数已经占满预算）。"""
    KEYS = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")

    def __enter__(self):
        self.old = {k: os.environ.get(k) for k in self.KEYS}
        for k in self.KEYS:
            os.environ[k] = "1"

    def __exit__(self, *a):
        for k, v in self.old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def threads():
    return os.cpu_count() or 4


def budget(mode=None):
    """这一档最多用多少个线程。"""
    frac = MODES.get(mode or _state["mode"], MODES[DEFAULT])
    return max(1, int(threads() * frac))


def kd_workers():
    """KD 树批量查询用的线程数（按档位，最多 8：再多也快不了多少）。"""
    return max(1, min(8, budget()))


def set_mode(mode):
    if mode not in MODES:
        mode = DEFAULT
    _state["mode"] = mode
    set_priority(mode != "全速")
    return mode


def mode():
    return _state["mode"]


def set_priority(low=True):
    """Windows：进程优先级设为 低于正常 / 正常（子进程会继承）。"""
    if os.name != "nt":
        return
    try:
        import ctypes
        BELOW_NORMAL, NORMAL = 0x4000, 0x20
        k = ctypes.windll.kernel32
        k.GetCurrentProcess.restype = ctypes.c_void_p        # 句柄是 -1，默认 int 返回值会被截断导致设置失败
        k.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        k.SetPriorityClass(k.GetCurrentProcess(), BELOW_NORMAL if low else NORMAL)
    except Exception:
        pass


def set_gpu(mode):
    """GPU 加速：自动（有能用的显卡就用，出错自动改用 CPU）/ 关。"""
    import pegcheck_gpu
    return pegcheck_gpu.set_mode(mode if mode in GPU_MODES else GPU_DEFAULT)


def gpu_status():
    import pegcheck_gpu
    return pegcheck_gpu.status()
