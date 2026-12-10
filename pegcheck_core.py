# -*- coding: utf-8 -*-
"""
手办桩位公差检测 - 核心算法

思路
----
1. 读入从 ZBrush 导出的各个零件（STL / OBJ / PLY；OBJ 可按 SubTool 分组拆分）。
2. 对每一对包围盒相互靠近的零件 (A, B)，计算 A 的每个顶点到 B 表面的“带符号距离”
   （正 = 有缝隙，负 = 穿插/干涉）。
3. 只保留距离小于“搜索半径”的顶点，这就是两个零件的接触/配合区域。
4. 用法线统计估计插入方向（轴向），把接触区域分成“侧壁”和“端面”：
     - 侧壁顶点按网格连通性分组；绕轴一圈都有顶点的分组 = 一个桩位（凸桩或孔）
     - 桩位投影范围内的端面顶点 = 桩头/孔底的端部间隙
     - 其余区域 = 贴合面（切面）或其他靠近区域
5. 每个桩位输出：直径、单边间隙(最小/平均/最大)、偏心量、端部间隙、结论。
6. 反向再检查一次 B 的顶点是否插进 A，避免漏掉干涉。
"""
from __future__ import annotations
from pegcheck_i18n import _T, contains
import pegcheck_i18n as i18n

import math
import os
from dataclasses import dataclass, field

import pegcheck_perf as perf
perf.early_env()                    # 数学库线程封顶，必须在 numpy 载入前

import numpy as np
import trimesh
import pegcheck_undercut as undercut
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

import threading

_RTREE_LOCK = threading.Lock()  # 保护“给每个网格创建自己的锁”这一步


_SIDE = {}  # id(mesh) -> 缓存字典（不放进 mesh.metadata：trimesh 截取子网格时会深拷贝 metadata）


def _side(mesh):
    d = _SIDE.get(id(mesh))
    if d is None:
        import weakref
        with _RTREE_LOCK:
            d = _SIDE.get(id(mesh))
            if d is None:
                d = {"lock": threading.Lock()}
                _SIDE[id(mesh)] = d
                weakref.finalize(mesh, _SIDE.pop, id(mesh), None)
    return d


def _mesh_lock(mesh):
    """每个网格一把锁：同一个网格的 R 树不能多线程同时查询，不同网格可以并行。"""
    return _side(mesh)["lock"]

SUPPORTED_EXT = (".stl", ".obj", ".ply", ".off", ".glb", ".gltf", ".3mf", ".npz")


# --------------------------------------------------------------------------- #
# 数据结构
# --------------------------------------------------------------------------- #
@dataclass
class Settings:
    unit_scale: float = 1.0        # 1 个模型单位 = 多少 mm
    search: float = 1.0            # 搜索半径 (mm)，超过这个距离不算配合区域
    tol_min: float = 0.10          # 期望单边间隙下限 (mm)
    tol_max: float = 0.20          # 期望单边间隙上限 (mm)
    split_components: bool = False  # 一个文件里有多个不相连的零件时，按连通块拆开
    min_peg_area: float = 0.3      # 桩位侧壁最小面积 (mm²)，过滤噪点
    min_region_area: float = 2.0   # 贴合面/其他区域最小面积 (mm²)
    interference_eps: float = 0.02   # 小于 -这个值 才算干涉 (mm)，过滤网格误差
    min_peg_diameter: float = 1.0    # 桩/孔最小直径 (mm)，更小的当成表面细节
    min_reverse_verts: int = 10      # 反向穿插至少多少个顶点才报告
    workers: int = 0                 # 并行任务数，0 = 按电脑配置自动
    perf_mode: str = "均衡"          # CPU 占用：省电 / 均衡 / 全速（见 pegcheck_perf）
    gpu_mode: str = "自动"           # GPU 加速：自动 / 关（见 pegcheck_gpu，出错自动改用 CPU）
    min_interf_area: float = 0.1     # 穿插面积至少多少 mm² 才算干涉（几个零星顶点不算）
    min_interf_frac: float = 0.02    # 或者占配合面积的比例
    zero_gap: float = 0.03           # 平均间隙低于这个值 = 零间隙（做成了贴死）
    # 倒扣
    do_undercut: bool = True         # 检查能不能直线装进去 / 拔出来
    undercut_allow: float = 0.05     # 挡住深度小于这个值忽略 (mm)
    undercut_min_area: float = 0.3   # 挡住面积小于这个值忽略 (mm²)
    # 桩位穿出 / 孔壁过薄
    do_pegwall: bool = True          # 检查桩有没有从被装配件外表面穿出、孔周围壁厚够不够
    peg_min_wall: float = 1.5        # 孔壁最小厚度 (mm)，翻硅胶模建议 1.5–2
    peg_expose_area: float = 0.2     # 桩露出面积小于这个值忽略 (mm²)
    peg_thin_area: float = 0.2       # 孔壁薄区面积小于这个值忽略 (mm²)
    # 零件体检
    do_health: bool = True           # 检测壁厚 / 破洞 / 碎块 / 空腔 / 环
    min_wall: float = 0.5            # 最小壁厚 (mm)，更薄的成片区域报告
    thin_min_area: float = 1.0       # 薄区至少多大面积才报告 (mm²)
    thin_warn_area: float = 10.0     # 薄区面积超过这个值算“需注意”，更小的只作提示（发丝边缘天然就薄）
    min_shell_vol: float = 1.0       # 小于这个体积的独立壳算碎块 (mm³)
    vol_change_warn: float = 10.0    # 对比原件：体积变化超过这个百分比提醒


@dataclass
class Part:
    name: str
    mesh: trimesh.Trimesh
    source: str

    @property
    def size(self):
        return self.mesh.extents


@dataclass
class Region:
    kind: str                 # "桩位" / "贴合面" / "其他接近区域"
    index: int
    gender: str = ""          # "凸桩" / "孔" （以分析侧零件 A 为准）
    diameter: float | None = None
    gap_min: float | None = None
    gap_mean: float | None = None
    gap_max: float | None = None
    ecc: float | None = None          # 偏心量 (mm)
    end_gap: float | None = None      # 端部间隙 (mm)
    area: float = 0.0
    center: tuple = (0.0, 0.0, 0.0)
    verdict: str = ""
    level: str = "ok"                 # ok / warn / bad / info
    vert_idx: np.ndarray | None = field(default=None, repr=False)
    feats: dict = field(default_factory=dict, repr=False)   # 形状特征（调试 / 判断真假桩用）


@dataclass
class PairResult:
    a: Part
    b: Part
    axis: np.ndarray
    regions: list
    reverse_min: float | None         # B 顶点到 A 的最小带符号距离
    reverse_interf_count: int
    a_sd: np.ndarray = field(repr=False)  # A 局部网格顶点的带符号距离（远处为 inf）
    a_mesh: trimesh.Trimesh = field(default=None, repr=False)  # A 在配合区附近的局部(加密)网格
    b_mesh: trimesh.Trimesh = field(default=None, repr=False)  # B 在配合区附近的局部网格（3D 显示用）
    pull: tuple | None = None         # 倒扣检查：A 可以直线拔出的方向（None = 没找到 / 没检查）

    @property
    def title(self):
        return f"{self.a.name}  <->  {self.b.name}"

    @property
    def pegs(self):
        return [r for r in self.regions if r.kind == "桩位"]

    @property
    def worst_level(self):
        order = {"bad": 3, "warn": 2, "ok": 1, "info": 0}
        lv = [r.level for r in self.regions]
        return max(lv, key=lambda x: order[x]) if lv else "info"


# --------------------------------------------------------------------------- #
# 硬件 / 并行
# --------------------------------------------------------------------------- #
def total_ram_gb():
    try:
        import ctypes

        class MS(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
        m = MS()
        m.dwLength = ctypes.sizeof(MS)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
        return m.ullTotalPhys / 1024 ** 3
    except Exception:
        return 8.0


def hardware_info():
    return (os.cpu_count() or 4), total_ram_gb()


def auto_workers(mode=None):
    """按电脑配置和 CPU 占用档位决定同时跑几个任务：档位线程预算的一半（全速 = 线程数一半，
    均衡 = 四分之一，省电 = 八分之一），并按内存限制（每个任务预留约 3 GB）。"""
    threads, ram = hardware_info()
    by_cpu = max(1, perf.budget(mode) // 2)
    by_ram = max(1, int(ram * 0.6 // 3))
    return max(1, min(by_cpu, by_ram, 16))


def resolve_workers(s, n_tasks):
    perf.set_mode(getattr(s, "perf_mode", perf.DEFAULT))
    perf.set_gpu(getattr(s, "gpu_mode", perf.GPU_DEFAULT))
    w = s.workers if s.workers and s.workers > 0 else auto_workers(getattr(s, "perf_mode", None))
    return max(1, min(w, n_tasks))


# --------------------------------------------------------------------------- #
# 读取
# --------------------------------------------------------------------------- #
def _scene_meshes(loaded):
    """把 trimesh.load 的结果统一变成 [(name, Trimesh)]，并应用场景变换。"""
    # 只取几何：不复制材质/贴图（OBJ 带 .mtl 贴图时复制材质会依赖 PIL，且贴图缺失也会出错）
    def _geom(g):
        return trimesh.Trimesh(np.array(g.vertices), np.array(g.faces), process=False)

    if isinstance(loaded, trimesh.Trimesh):
        return [(None, _geom(loaded))]
    out = []
    if isinstance(loaded, trimesh.Scene):
        for node in loaded.graph.nodes_geometry:
            T, gname = loaded.graph[node]
            g = loaded.geometry.get(gname)
            if not isinstance(g, trimesh.Trimesh) or len(g.faces) == 0:
                continue
            m = _geom(g)
            m.apply_transform(T)
            out.append((gname, m))
    return out


def _read_obj(path):
    """自己读 OBJ（不用 trimesh 的解析器：它在本机 Python 3.14 上偶发类型错乱崩溃，且会合并重合顶点改变拓扑）。
    返回 (全部顶点 V, [(组名, 面数组(全局顶点下标, 已三角化))])。按 g / o 分组，同名组合并。"""
    import re
    with open(path, "rb") as f:
        data = f.read()
    vlines, groups, order = [], {}, []
    cur = None
    for ln in data.split(b"\n"):
        h = ln[:2]
        if h == b"v ":
            vlines.append(ln)
        elif h == b"f ":
            if cur not in groups:
                groups[cur] = []
                order.append(cur)
            groups[cur].append(ln)
        elif h in (b"g ", b"o "):
            name = ln[2:].strip().decode("utf-8", "replace") or None
            cur = name
            if name not in groups:
                groups[name] = []
                order.append(name)
    nv = len(vlines)
    V = np.array([l.split()[1:4] for l in vlines], dtype=float) if nv else np.zeros((0, 3))
    out = []
    strip = re.compile(rb"/\S*")
    for name in order:
        fl = groups[name]
        if not fl:
            continue
        toks = [strip.sub(b"", l).split()[1:] for l in fl]
        tris = []
        lens = np.fromiter((len(t) for t in toks), int, len(toks))
        for L in np.unique(lens):
            if L < 3:
                continue
            arr = np.array([t for t, n in zip(toks, lens) if n == L], dtype=np.int64)
            arr = np.where(arr < 0, nv + arr, arr - 1)
            for k in range(1, L - 1):          # 多边形按扇形三角化
                tris.append(arr[:, [0, k, k + 1]])
        if tris:
            out.append((name, np.vstack(tris)))
    return V, out


def _obj_meshes(path):
    """OBJ → [(组名, Trimesh)]，每组只保留用到的顶点；不合并重合顶点。"""
    V, groups = _read_obj(path)
    res = []
    for name, F in groups:
        used, inv = np.unique(F.ravel(), return_inverse=True)
        res.append((name, trimesh.Trimesh(V[used], inv.reshape(-1, 3), process=False)))
    return res, V, groups


_POLYGROUP_NAME = __import__("re").compile(r"^(Group\d+|ZBrush_def\w*_group|default)(_\d+)?$", 2)


def _groups_are_polygroups(meshes):
    """ZBrush 把多边形组写成 g GroupN / g ZBrush_defualt_group；全是这种名字 = 同一个零件的多边形组，
    不是多个 SubTool（多 SubTool 导出时 g 用的是 SubTool 名）。"""
    return all(gname is not None and _POLYGROUP_NAME.match(str(gname)) for gname, _ in meshes)


PINHOLE_PERIMETER = 2.0   # mm；周长小于它的开口算“针眼”，局部绕数判断基本不受影响
MESSY_OPENINGS = 100      # 开口或非流形边多到这个数，说明网格整体比较乱


def _closure_report(m):
    """统计网格不封闭的具体情况：开口（边界环）个数与周长、非流形边、面朝向是否一致。"""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    e = np.sort(np.asarray(m.edges), axis=1)
    u, cnt = np.unique(e, axis=0, return_counts=True)
    be = u[cnt == 1]
    rep = {"open_edges": len(be), "nonmanifold": int((cnt > 2).sum()),
           "loops": 0, "max_perim": 0.0, "consistent": bool(m.is_winding_consistent)}
    if len(be):
        nv = len(m.vertices)
        g = coo_matrix((np.ones(len(be)), (be[:, 0], be[:, 1])), shape=(nv, nv))
        _, lab = connected_components(g, directed=False)
        lab_e = lab[be[:, 0]]
        L = np.linalg.norm(m.vertices[be[:, 0]] - m.vertices[be[:, 1]], axis=1)
        _, li = np.unique(lab_e, return_inverse=True)
        perim = np.bincount(li, weights=L)
        rep["loops"] = len(perim)
        rep["max_perim"] = float(perim.max())
    return rep


def _closure_message(m, pname):
    """按严重程度给出不封闭提示：[信息] 只是壳贴在一起 / [提示] 针眼小洞 / [警告] 大洞或网格很乱。"""
    try:
        r = _closure_report(m)
    except Exception:
        return _T('[提示] {pname} 不是封闭网格，内外判断可能不准（建议 DynaMesh / 3D Print Hub 导出）').format(pname=pname)
    if r["loops"] >= MESSY_OPENINGS or r["nonmanifold"] >= MESSY_OPENINGS or not r["consistent"]:
        bits = [_T('{0} 个开口').format(r['loops']), _T('{0} 处非流形边').format(r['nonmanifold'])]
        if not r["consistent"]:
            bits.append(_T('面朝向不一致'))
        return (_T('[警告] {pname} 网格较乱（{0}），附近的检测结果需要复核（建议 DynaMesh 或重新合并后导出）').format(_T('、').join(bits), pname=pname))
    if r["loops"] and r["max_perim"] >= PINHOLE_PERIMETER:
        return (_T('[警告] {pname} 有 {0} 个破洞，最大一个周长 {1:.1f} mm，洞口附近内外判断可能不准（建议 ZBrush Close Holes / 3D Print Hub 导出）').format(r['loops'], r['max_perim'], pname=pname))
    if r["loops"]:
        return (_T('[提示] {pname} 有 {0} 个针眼小洞（最大周长 {1:.2f} mm），对间隙检测影响很小；打印/翻模前可在 ZBrush 里 Close Holes').format(r['loops'], r['max_perim'], pname=pname))
    if r["nonmanifold"]:
        return (_T('[信息] {pname} 有 {0} 处几个壳贴在同一条边/点上，各壳本身封闭，不影响检测').format(r['nonmanifold'], pname=pname))
    return None


def _load_one(path, unit_scale, split_components):
    """读一个文件（可在子进程里运行）。返回 ([(名称, 顶点, 面)], 日志)。"""
    base = os.path.splitext(os.path.basename(path))[0]
    ext = os.path.splitext(path)[1].lower()
    logs_pre = []
    if ext == ".npz":
        # PegCheck replay cache: preserve indexed triangles and assembled pose.
        with np.load(path, allow_pickle=False) as cache:
            v, f = cache["V"], cache["T"]
        if (v.ndim != 2 or v.shape[1] != 3 or f.ndim != 2 or f.shape[1] != 3
                or not len(f) or not len(v) or not np.isfinite(v).all()
                or f.dtype.kind not in "iu" or f.min() < 0 or f.max() >= len(v)):
            raise ValueError(_T('{path}: 非法 V/T 网格').format(path=path))
        if not split_components:
            scaled = v if unit_scale == 1 else v * unit_scale
            return [(base, scaled, f)], [_T('已读取 {base}: {0:,} 顶点，尺寸 {1} mm').format(len(v), np.ptp(scaled, axis=0).round(2), base=base)]
        meshes = [(None, trimesh.Trimesh(v, f, process=False))]
    elif ext == ".obj":
        # ZBrush 导出多个 SubTool 时用 g 分组
        meshes, V, groups = _obj_meshes(path)
        if len(meshes) > 1 and _groups_are_polygroups(meshes):
            # ZBrush 单个 SubTool 导出时，每个多边形组(polygroup)也写成一个 g；
            # 这些组彼此共享边界顶点，属于同一个零件，合并回来（不同 SubTool 之间不共享顶点）
            logs_pre = [_T('{base}: {0} 个 g 分组彼此相连，判定为多边形组，按一个零件处理').format(len(meshes), base=base)]
            F = np.vstack([f for _, f in groups])
            used, inv = np.unique(F.ravel(), return_inverse=True)
            meshes = [(None, trimesh.Trimesh(V[used], inv.reshape(-1, 3), process=False))]
    else:
        meshes = _scene_meshes(trimesh.load(path, force="scene"))
    out, logs = [], logs_pre
    if not meshes:
        logs.append(_T('[跳过] {base}: 没有读到网格').format(base=base))
        return out, logs
    multi = len(meshes) > 1
    for gname, m in meshes:
        name = f"{base}/{gname}" if multi and gname else base
        m.apply_scale(unit_scale)
        pieces = [m]
        if split_components:
            pieces = [p for p in m.split(only_watertight=False) if len(p.faces) >= 20]
        for i, p in enumerate(pieces):
            pname = name if len(pieces) == 1 else f"{name}#{i + 1}"
            try:
                p.fix_normals()
            except Exception:
                pass
            if not p.is_watertight:
                msg = _closure_message(p, pname)
                if msg:
                    logs.append(msg)
            e = p.extents
            logs.append(_T('已读取 {pname}: {0:,} 顶点, 尺寸 {1:.1f} × {2:.1f} × {3:.1f} mm').format(len(p.vertices), e[0], e[1], e[2], pname=pname))
            out.append((pname, np.asarray(p.vertices), np.asarray(p.faces)))
    return out, logs


def load_parts(paths, settings, log=print):
    """读取所有模型。文件多时用多个进程同时读（OBJ 解析很吃单核）。"""
    paths = list(paths)
    n = resolve_workers(settings, len(paths))
    total_mb = sum(os.path.getsize(p) for p in paths if os.path.exists(p)) / 1e6
    if len(paths) < 3 or total_mb < 40:
        n = 1  # 文件少/小时，开进程的开销比读取本身还大
    results = [None] * len(paths)
    if n > 1:
        import concurrent.futures as cf
        import multiprocessing as mp
        log(_T('并行读取：{n} 个进程').format(n=n))
        try:
            with perf.single_thread_children(),                     cf.ProcessPoolExecutor(max_workers=n, mp_context=mp.get_context("spawn")) as ex:
                futs = {ex.submit(_load_one, p, settings.unit_scale, settings.split_components): k
                        for k, p in enumerate(paths)}
                for f in cf.as_completed(futs):
                    k = futs[f]
                    results[k] = f.result()
                    for m in results[k][1]:
                        log(m)
        except Exception as e:  # 进程池不可用时退回单进程
            log(_T('[提示] 并行读取失败（{e}），改为逐个读取').format(e=e))
            results = [None] * len(paths)
    for k, p in enumerate(paths):
        if results[k] is None:
            results[k] = _load_one(p, settings.unit_scale, settings.split_components)
            for m in results[k][1]:
                log(m)
    parts = []
    for path, (items, _) in zip(paths, results):
        for pname, v, f in items:
            parts.append(Part(pname, trimesh.Trimesh(v, f, process=False), path))
    return parts


# --------------------------------------------------------------------------- #
# 距离计算
# --------------------------------------------------------------------------- #
def _vertex_area(mesh):
    w = np.repeat(mesh.area_faces / 3.0, 3)
    return np.bincount(mesh.faces.ravel(), weights=w, minlength=len(mesh.vertices))


def _closest_knn(dst: trimesh.Trimesh, pts, k=12, chunk=150_000):
    """dst 三角形已经很小（局部加密后），用三角形中心的 KD 树取 k 个候选，再向量化求最近点。
    比 trimesh.proximity.closest_point 快很多。"""
    from scipy.spatial import cKDTree
    tree = cKDTree(dst.triangles_center)
    k = min(k, len(dst.faces))
    tris_all = dst.triangles
    closest = np.empty_like(pts)
    dist = np.empty(len(pts))
    tri = np.empty(len(pts), np.int64)
    for i in range(0, len(pts), chunk):
        p = pts[i:i + chunk]
        _, cand = tree.query(p, k=k)
        cand = cand.reshape(len(p), -1)
        T = tris_all[cand.ravel()]
        P = np.repeat(p, cand.shape[1], axis=0)
        C = trimesh.triangles.closest_point(T, P).reshape(len(p), -1, 3)
        D = np.linalg.norm(C - p[:, None, :], axis=2)
        j = np.argmin(D, axis=1)
        r = np.arange(len(p))
        closest[i:i + chunk] = C[r, j]
        dist[i:i + chunk] = D[r, j]
        tri[i:i + chunk] = cand[r, j]
    return closest, dist, tri


def _angle_vertex_normals(mesh: trimesh.Trimesh):
    """角度加权的顶点法线（缓存在 metadata 里）"""
    vn = _side(mesh).get("angle_vn")
    if vn is None:
        ang = np.nan_to_num(mesh.face_angles)
        # 用 bincount 累加（np.add.at 在本机 numpy 2.5 + Python 3.14 下偶发访问违例崩溃，且更慢）
        idx = mesh.faces.ravel()
        w = np.repeat(mesh.face_normals, 3, axis=0) * ang.ravel()[:, None]
        n = len(mesh.vertices)
        acc = np.stack([np.bincount(idx, weights=w[:, k], minlength=n) for k in range(3)], axis=1)
        vn = acc / np.maximum(np.linalg.norm(acc, axis=1, keepdims=True), 1e-12)
        _side(mesh)["angle_vn"] = vn
    return vn


def _edge_lookup(mesh: trimesh.Trimesh):
    """(较小顶点号, 较大顶点号) -> 所属的面，用排序数组做查找（缓存）"""
    lk = _side(mesh).get("edge_lookup")
    if lk is None:
        es = np.sort(mesh.faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1)
        keys = es[:, 0].astype(np.int64) * (len(mesh.vertices) + 1) + es[:, 1]
        order = np.argsort(keys, kind="stable")
        lk = (keys[order], np.repeat(np.arange(len(mesh.faces)), 3)[order])
        _side(mesh)["edge_lookup"] = lk
    return lk


def _boundary_vertices(mesh: trimesh.Trimesh):
    """开放边界（只属于一个面的棱）上的顶点（缓存）"""
    bv = _side(mesh).get("boundary_v")
    if bv is None:
        keys, _ = _edge_lookup(mesh)
        uniq, cnt = np.unique(keys, return_counts=True)
        once = uniq[cnt == 1]
        nv1 = len(mesh.vertices) + 1
        bv = np.zeros(len(mesh.vertices), bool)
        bv[(once // nv1).astype(np.int64)] = True
        bv[(once % nv1).astype(np.int64)] = True
        _side(mesh)["boundary_v"] = bv
    return bv


def _pseudo_normals(dst: trimesh.Trimesh, tri, closest, tol=1e-4):
    """返回 (法线, 不可靠标记)。最近点落在开放边界上时内外无法判断，标为不可靠。"""
    fn = dst.face_normals[tri]
    unreliable = np.zeros(len(tri), bool)
    out = fn.copy()
    bary = trimesh.triangles.points_to_barycentric(dst.triangles[tri], closest)
    bary = np.nan_to_num(bary, nan=1.0 / 3)
    small = bary < tol
    nz = small.sum(axis=1)
    vm = nz >= 2                                   # 最近点在顶点上
    if vm.any():
        vid = dst.faces[tri[vm], np.argmax(bary[vm], axis=1)]
        out[vm] = _angle_vertex_normals(dst)[vid]
        unreliable[vm] = _boundary_vertices(dst)[vid]
    em = nz == 1                                   # 最近点在棱上
    if em.any():
        f = tri[em]
        k = np.argmax(small[em], axis=1)           # 棱对面的那个角
        F = dst.faces[f]
        r = np.arange(len(f))
        a, b = F[r, (k + 1) % 3], F[r, (k + 2) % 3]
        lo, hi = np.minimum(a, b), np.maximum(a, b)
        keys, faces_of = _edge_lookup(dst)
        q = lo.astype(np.int64) * (len(dst.vertices) + 1) + hi
        i0 = np.searchsorted(keys, q)
        nb = np.full(len(f), -1)
        for off in (0, 1, 2):
            j = np.minimum(i0 + off, len(keys) - 1)
            hit = (keys[j] == q) & (faces_of[j] != f) & (nb < 0)
            nb[hit] = faces_of[j][hit]
        has = nb >= 0
        out_e = fn[em].copy()
        out_e[has] += dst.face_normals[nb[has]]
        out[em] = out_e
        unreliable[np.nonzero(em)[0][~has]] = True
    ln = np.linalg.norm(out, axis=1, keepdims=True)
    out = np.where(ln > 1e-12, out / np.maximum(ln, 1e-12), fn)
    return out, unreliable


def signed_distance_near(src: trimesh.Trimesh, dst: trimesh.Trimesh, search: float, eps=0.005):
    """src 每个顶点到 dst 表面的带符号距离；不在配合区的返回 inf。
    正数 = 在 dst 外面（有缝隙），负数 = 在 dst 里面（干涉）。
    只保留“面对面”的顶点：分缝处外表面连续（法线同向）的那一圈不算配合面。"""
    n = len(src.vertices)
    sd = np.full(n, np.inf)
    lo, hi = dst.bounds[0] - search, dst.bounds[1] + search
    v = src.vertices
    idx = np.nonzero(np.all((v >= lo) & (v <= hi), axis=1))[0]
    if len(idx) == 0 or len(dst.faces) == 0:
        return sd
    pts = v[idx]
    if dst.edges_unique_length.max() <= 2.0:
        closest, dist, tri = _closest_knn(dst, pts)
    else:
        with _mesh_lock(dst):
            closest, dist, tri = trimesh.proximity.closest_point(dst, pts)
    # 判断内外用“角度加权伪法线”：最近点落在面内用面法线、落在棱上用两侧面法线之和、
    # 落在顶点上用角度加权顶点法线。在尖角/折棱处也不会翻转（平滑插值法线会）。
    nrm, unreliable = _pseudo_normals(dst, tri, closest)
    side = np.einsum("ij,ij->i", pts - closest, nrm)
    # 最近点在开放边界上：内外无法判断，按“在外面”处理，避免误报干涉
    s = np.where((side < 0) & ~unreliable, -dist, dist)
    facing = np.einsum("ij,ij->i", src.vertex_normals[idx], nrm) < -0.3
    keep = (s < search) & (s > -search) & (facing | (s < -eps))
    sd[idx[keep]] = s[keep]
    return sd


def _near_faces(fmin, fmax, dst: trimesh.Trimesh, margin):
    """src 的面（用包围盒 fmin/fmax 表示）里，哪些离 dst 表面在 margin 以内（保守估计：宁多勿漏）。
    每个三角形用包围球近似：小三角形（高模）用 KD 树最近点查询；
    大三角形（低模，如椅子）逐个做球形范围查询。不用 rtree 的批量查询（结果多时会崩溃）。"""
    from scipy.spatial import cKDTree
    out = np.zeros(len(fmin), bool)
    lo, hi = fmin.min(axis=0) - margin, fmax.max(axis=0) + margin
    tri = dst.triangles
    tmin, tmax = tri.min(axis=1), tri.max(axis=1)
    sel = np.all(tmax >= lo, axis=1) & np.all(tmin <= hi, axis=1)
    if not sel.any():
        return out
    cen = (tmin[sel] + tmax[sel]) / 2
    r_dst = np.linalg.norm(tmax[sel] - tmin[sel], axis=1) / 2
    c_src = (fmin + fmax) / 2
    r_src = np.linalg.norm(fmax - fmin, axis=1) / 2
    T = 1.0
    big = r_dst > T
    if big.any():
        # 大三角形（低模零件）先切成小三角形，再和其余三角形一起用同一个半径上限查询
        btri = tri[sel][big]
        area = float(np.linalg.norm(np.cross(btri[:, 1] - btri[:, 0], btri[:, 2] - btri[:, 0]), axis=1).sum() / 2)
        e = max(1.5, math.sqrt(area / 1_000_000 * 2.3))      # 切完大约不超过 100 万个三角形
        v = btri.reshape(-1, 3)
        f = np.arange(len(v)).reshape(-1, 3)
        try:
            v2, f2 = trimesh.remesh.subdivide_to_size(v, f, max_edge=e, max_iter=16)
            t2 = v2[f2]
            mn, mx = t2.min(axis=1), t2.max(axis=1)
            cen = np.vstack([cen[~big], (mn + mx) / 2])
            r_dst = np.concatenate([r_dst[~big], np.linalg.norm(mx - mn, axis=1) / 2])
        except ValueError:
            pass
        T = max(T, float(r_dst.max()))
    d, _ = cKDTree(cen).query(c_src, k=1, distance_upper_bound=margin + T + float(r_src.max()) + 1e-6)
    out |= d <= margin + T + r_src
    return out


def local_mesh(src: trimesh.Trimesh, dst: trimesh.Trimesh, s: "Settings", target_edge=0.3,
               max_faces=2_500_000):
    """截取 src 在 dst 表面附近（search 范围内）的面，并把长边加密到 <= target_edge mm。
    低面数的硬表面桩也能被正确采样；ZBrush 高模基本不会变。面数预估过多时自动放宽加密尺寸。"""
    lo, hi = dst.bounds[0] - s.search * 1.5, dst.bounds[1] + s.search * 1.5
    tri = src.triangles
    tmin, tmax = tri.min(axis=1), tri.max(axis=1)
    keep = np.nonzero(np.all(tmax >= lo, axis=1) & np.all(tmin <= hi, axis=1))[0]
    if len(keep) == 0:
        return None
    keep = keep[_near_faces(tmin[keep], tmax[keep], dst, s.search * 1.5)]
    if len(keep) == 0:
        return None
    sub = src.submesh([keep], append=True, repair=False)
    # 预估加密后的面数，太多就放宽
    el = sub.edges_unique_length.max() if len(sub.faces) else 0
    longest = np.linalg.norm(sub.triangles[:, [1, 2, 0]] - sub.triangles, axis=2).max(axis=1)
    edge = target_edge
    while True:
        est = np.sum(np.maximum(1.0, np.ceil(longest / edge)) ** 2)
        if est <= max_faces or edge > 5:
            break
        edge *= 1.5
    if el <= edge:
        return trimesh.Trimesh(sub.vertices, sub.faces, process=True)
    try:
        v, f = trimesh.remesh.subdivide_to_size(sub.vertices, sub.faces, max_edge=edge, max_iter=12)
        return trimesh.Trimesh(v, f, process=True)
    except ValueError:
        return sub


# --------------------------------------------------------------------------- #
# 区域分析
# --------------------------------------------------------------------------- #
def _components(mesh, mask):
    """mask 内顶点按网格边连通分组，返回 [顶点索引数组]"""
    e = mesh.edges_unique
    ok = mask[e[:, 0]] & mask[e[:, 1]]
    e = e[ok]
    n = len(mesh.vertices)
    g = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n))
    _, labels = connected_components(g, directed=False)
    labels = np.where(mask, labels, -1)
    sel = labels[mask]
    order = np.argsort(sel, kind="stable")
    verts = np.nonzero(mask)[0][order]
    sel = sel[order]
    if len(sel) == 0:
        return []
    cuts = np.nonzero(np.diff(sel))[0] + 1
    return np.split(verts, cuts)


def estimate_axis(normals, weights):
    """插入方向：法线协方差矩阵中“与另外两个特征值差别最大”的那个特征向量。
    纯圆柱侧壁 -> 最小特征值；大贴合面 -> 最大特征值。"""
    M = (normals * weights[:, None]).T @ normals
    lam, vec = np.linalg.eigh(M)
    lam = lam / max(lam.sum(), 1e-12)
    score = [abs(lam[i] - np.mean(np.delete(lam, i))) for i in range(3)]
    ax = vec[:, int(np.argmax(score))]
    # 让轴大致指向 +Z/+Y/+X 之一，输出更直观
    if ax[np.argmax(np.abs(ax))] < 0:
        ax = -ax
    return ax


def _plane_basis(axis):
    t = np.array([1.0, 0, 0]) if abs(axis[0]) < 0.9 else np.array([0, 1.0, 0])
    u = np.cross(axis, t)
    u /= np.linalg.norm(u)
    v = np.cross(axis, u)
    return u, v


def _wpercentile(x, w, q):
    """加权分位数"""
    o = np.argsort(x)
    cw = np.cumsum(w[o])
    if cw[-1] <= 0:
        return float(np.percentile(x, q))
    return float(x[o][np.searchsorted(cw, cw[-1] * q / 100.0)])


def _wmean(x, w):
    return float(np.sum(x * w) / max(np.sum(w), 1e-12))


def _real_interference(r: Region, s: Settings):
    """穿插要有一定面积才算数：几个零星顶点（网格噪点、折面误差）不算。"""
    f = r.feats
    if not f:
        return r.gap_min is not None and r.gap_min < -s.interference_eps
    big = f.get("interf_area", 0) >= s.min_interf_area or f.get("interf_frac", 0) >= s.min_interf_frac
    deep = r.gap_min is not None and r.gap_min < -s.interference_eps
    return big and deep and plausible(abs(r.gap_min), f.get("interf_area", 0))


def _judge_peg(r: Region, s: Settings):
    msgs = []
    level = "ok"
    interf = _real_interference(r, s)
    if r.gap_mean is not None and r.gap_mean < s.zero_gap:
        msgs.append(_T('零间隙') + (_T('，局部穿插 {0:.3f}mm').format(abs(r.gap_min)) if interf else ""))
        level = "bad"
    elif interf:
        msgs.append(_T('干涉 {0:.3f}mm').format(abs(r.gap_min)))
        level = "bad"
    elif r.gap_mean < s.tol_min:
        msgs.append(_T('过紧'))
        level = "bad" if r.gap_mean < s.tol_min * 0.5 else "warn"
    elif r.gap_mean > s.tol_max:
        msgs.append(_T('过松'))
        level = "bad" if r.gap_mean > s.tol_max * 2 else "warn"
    else:
        msgs.append(_T('合适'))
    span = max(s.tol_max - s.tol_min, 0.02)
    if r.ecc is not None and r.ecc > 0.5 * span and r.ecc > 0.02:
        msgs.append(_T('偏心 {r_ecc:.3f}mm').format(r_ecc=r.ecc))
        if level == "ok":
            level = "warn"
    if r.end_gap is not None and r.end_gap < -s.interference_eps:
        msgs.append(_T('端部顶死'))
        level = "bad"
    r.verdict = _T('，').join(msgs)
    r.level = level


def analyze_pair(a: Part, b: Part, s: Settings, sd=None):
    A = a.mesh
    if sd is None:
        sd = signed_distance_near(A, b.mesh, s.search)
    near = np.isfinite(sd)
    if near.sum() < 3:
        return None
    va = _vertex_area(A)
    vn = A.vertex_normals
    idx = np.nonzero(near)[0]
    axis = estimate_axis(vn[idx], va[idx])
    u, v = _plane_basis(axis)

    cosang = np.abs(vn @ axis)
    wall = near & (cosang < 0.6)
    cap = near & ~wall
    used = np.zeros(len(sd), bool)
    regions = []

    P = A.vertices
    P2 = np.stack([P @ u, P @ v], axis=1)
    PZ = P @ axis

    cz = PZ[cap]
    z_plane = float(np.median(cz)) if len(cz) else float(np.median(PZ[near]))
    # ---- 桩位：侧壁连通块 ----
    for comp in _components(A, wall):
        area = va[comp].sum()
        if area < s.min_peg_area:
            continue
        w = va[comp]
        c2 = np.average(P2[comp], axis=0, weights=w)
        d2 = P2[comp] - c2
        rr = np.linalg.norm(d2, axis=1)
        ang = np.arctan2(d2[:, 1], d2[:, 0])
        bins = np.unique(np.floor((ang + np.pi) / (2 * np.pi) * 36).astype(int) % 36)
        coverage = len(bins) / 36.0
        if coverage < 0.7:
            continue  # 不是绕一圈的结构，留给后面当普通区域
        rmed = float(np.median(rr))
        if 2 * rmed < s.min_peg_diameter:
            continue  # 太细，多半是头发尖、褶皱等表面细节
        g_all = sd[comp]
        # 只用“真正面对面”的那一圈：间隙在典型值附近的顶点。
        # 伸出孔外的桩身、孔口外的面离得远，不能算进平均值。
        typical = float(np.percentile(g_all, 30))
        close = g_all < min(s.search * 0.6, max(typical, 0) + 0.3)
        if close.sum() < 8:
            continue
        cb = np.unique(np.floor((ang[close] + np.pi) / (2 * np.pi) * 36).astype(int) % 36)
        if len(cb) / 36.0 < 0.6:
            continue  # 只有一侧贴近：不是桩孔配合，是表面靠近
        n2 = np.stack([vn[comp] @ u, vn[comp] @ v], axis=1)
        outward = _wmean(np.einsum("ij,ij->i", n2, d2) / np.maximum(rr, 1e-9), w)
        g, wc, angc = g_all[close], w[close], ang[close]
        # ---- 形状检查：真桩/孔的侧壁法线朝径向、截面接近圆或方、侧壁有一定高度
        n2n = n2 / np.maximum(np.linalg.norm(n2, axis=1, keepdims=True), 1e-9)
        cosr = np.einsum("ij,ij->i", n2n, d2) / np.maximum(rr, 1e-9)
        radial = float(np.average(np.abs(cosr), weights=w))
        cv = float(np.sqrt(np.average((rr[close] - rmed) ** 2, weights=wc)) / max(rmed, 1e-9))
        height = float(PZ[comp].max() - PZ[comp].min())
        if radial < 0.6 or cv > 0.5 or height < max(0.55, 0.25 * 2 * rmed):
            continue  # 弯曲表面靠在一起、弧形切面、贴在表面上的小凸起等，不当成桩位
        # 偏心：g(θ) ≈ a + b cosθ + c sinθ
        X = np.stack([np.ones_like(angc), np.cos(angc), np.sin(angc)], axis=1)
        sw = np.sqrt(wc)
        coef, *_ = np.linalg.lstsq(X * sw[:, None], g * sw, rcond=None)
        ecc = float(math.hypot(coef[1], coef[2]))
        # 端部：投影在桩截面内、轴向范围靠近的端面顶点
        z0, z1 = PZ[comp].min(), PZ[comp].max()
        zm = float(np.average(PZ[comp], weights=w))
        cap_idx = np.nonzero(cap & ~used)[0]
        if len(cap_idx):
            dd = np.linalg.norm(P2[cap_idx] - c2, axis=1)
            zz = PZ[cap_idx]
            rin = 0.95 * float(np.percentile(rr, 10))   # 内切半径，方桩也适用
            # 桩头/孔底在侧壁中点远离贴合面的那一侧
            far = (zz - z_plane) * np.sign(zm - z_plane) > abs(zm - z_plane)
            m = (dd < rin) & far & (zz > z0 - s.search - rmed) & (zz < z1 + s.search + rmed)
            tip = cap_idx[m]
        else:
            tip = cap_idx
        end_gap = float(_wpercentile(sd[tip], va[tip], 2)) if len(tip) else None
        used[comp] = True
        used[tip] = True
        cen3 = c2[0] * u + c2[1] * v + axis * float(np.average(PZ[comp], weights=w))
        r = Region(
            kind="桩位", index=0,
            gender=("套合" if 2 * rmed >= 15 else ("凸桩" if outward > 0 else "孔")),
            diameter=2 * rmed,
            gap_min=_wpercentile(g, wc, 2), gap_mean=_wmean(g, wc), gap_max=_wpercentile(g, wc, 98),
            ecc=ecc, end_gap=end_gap, area=float(area),
            center=tuple(cen3 / s.unit_scale), vert_idx=np.concatenate([comp, tip]),
        )
        sgn = 1 if outward > 0 else -1
        interf = g < -s.interference_eps
        r.feats = dict(
            cv=cv, axn=float(np.median(cosang[comp])), radial=radial,
            sign=float(np.average(np.sign(cosr) == sgn, weights=w)),
            interf_area=float(wc[interf].sum()), interf_frac=float(wc[interf].sum() / max(wc.sum(), 1e-12)),
            raw_min=float(g.min()), height=height, close_area=float(wc.sum()), n_close=int(close.sum()),
            outward=float(outward),   # > 0：A 这一侧是凸起（桩），< 0：A 这一侧是孔（调公差时判断哪件是桩）
            # 几何（mm，世界坐标）：桩位穿出 / 孔壁检查、倒扣修复保护桩位用
            axis=tuple(float(x) for x in axis), c_mm=tuple(float(x) for x in cen3),
            rmax=float(np.percentile(rr, 98)), z_plane=z_plane, zm=zm, z0=float(z0), z1=float(z1),
        )
        _judge_peg(r, s)
        regions.append(r)

    # ---- 其余区域 ----
    rest = near & ~used
    for comp in _components(A, rest):
        area = va[comp].sum()
        g = sd[comp]
        w = va[comp]
        bad_v = g < -s.interference_eps
        ia = float(w[bad_v].sum())
        interf = bad_v.any() and (ia >= s.min_interf_area or ia / max(area, 1e-12) >= s.min_interf_frac)
        if area < s.min_region_area and not interf:
            continue
        is_cap = cap[comp].mean() > 0.6
        r = Region(
            kind="贴合面" if is_cap else "其他接近区域", index=0,
            gap_min=(_wpercentile(g[bad_v], w[bad_v], 5) if interf else _wpercentile(g, w, 2)),
            gap_mean=_wmean(g, w), gap_max=_wpercentile(g, w, 98),
            area=float(area),
            center=tuple(np.average(P[comp], axis=0, weights=w) / s.unit_scale),
            vert_idx=comp,
        )
        if interf:
            d_p, a_p, ok_p = worst_patch(A, sd, np.isin(np.arange(len(sd)), comp[bad_v]), va,
                                         s.interference_eps)
            if ok_p:
                r.gap_min = -d_p
            d = abs(r.gap_min)
            if not ok_p:
                # 又深又窄：多半是网格不封闭导致的内外误判，无法确认
                r.verdict, r.level = _T('疑似穿插 {d:.3f}mm（网格不封闭，无法确认）').format(d=d), "warn"
            elif d < s.interference_eps:
                r.verdict, r.level = _T('贴合（无缝）'), "info"
            elif d >= s.tol_min:
                r.verdict, r.level = _T('干涉 {d:.3f}mm').format(d=d), "bad"
            else:
                r.verdict, r.level = _T('轻微穿插 {d:.3f}mm').format(d=d), "warn"
        else:
            r.verdict = _T('贴合（无缝）') if abs(r.gap_mean) < 0.01 else _T('缝隙约 {r_gap_mean:.3f}mm').format(r_gap_mean=r.gap_mean)
            r.level = "info"
        regions.append(r)

    # 编号：桩位在前
    regions.sort(key=lambda r: (r.kind != "桩位", r.kind, -r.area))
    cnt = {}
    for r in regions:
        cnt[r.kind] = cnt.get(r.kind, 0) + 1
        r.index = cnt[r.kind]
    return axis, regions, sd


def _prewarm(mesh):
    """多线程共用的网格先把缓存算好，避免几个线程同时去建缓存。"""
    _ = (mesh.triangles, mesh.vertex_normals, mesh.face_normals, mesh.bounds,
         mesh.edges_unique, mesh.area_faces, mesh.extents)
    _angle_vertex_normals(mesh)
    _edge_lookup(mesh)
    _boundary_vertices(mesh)
    _side(mesh)["watertight"] = bool(mesh.is_watertight)
    _mesh_lock(mesh)


def _winding_inside(dst_full, pts, depth, max_pairs=4_000_000):
    """局部广义绕数判内外：把点周围半径 R（远大于穿插深度）内 dst 三角形的立体角加起来。
    点在表面内侧附近 ≈ +0.5，外侧附近 ≈ −0.5，看正负即可。
    和“最近点伪法线”比，它是对一片面积积分，布尔切出的多棱面、尖角、小破洞都不会判反。
    （不用 libigl：在本机 Python 3.14 + numpy 下调用后会破坏内存导致崩溃。）"""
    from scipy.spatial import cKDTree
    tri = dst_full.triangles
    cen = tri.mean(axis=1)
    rad = np.linalg.norm(tri - cen[:, None, :], axis=2).max(axis=1)
    side = _side(dst_full)
    tree = side.get("cen_tree")
    if tree is None:
        tree = side["cen_tree"] = cKDTree(cen)
    R = 3.0 * np.abs(depth) + 0.4
    K = int(min(len(cen), 384))          # 每点取最近的 K 个三角形组成局部面片
    step = max(1, max_pairs // K)
    out = np.zeros(len(pts), bool)
    for i in range(0, len(pts), step):
        j = min(len(pts), i + step)
        # 全程 numpy 数组，不经 Python 列表（更快，也更稳）
        dd, fi = tree.query(pts[i:j], k=K)
        fi = fi.reshape(j - i, -1)
        dd = dd.reshape(j - i, -1)
        ok = dd <= (R[i:j, None] + rad[fi])
        pi = np.broadcast_to(np.arange(i, j)[:, None], fi.shape)[ok]
        fi = fi[ok]
        a = tri[fi, 0] - pts[pi]
        b = tri[fi, 1] - pts[pi]
        c = tri[fi, 2] - pts[pi]
        la, lb, lc = (np.linalg.norm(x, axis=1) for x in (a, b, c))
        num = np.einsum("ij,ij->i", a, np.cross(b, c))
        den = la * lb * lc + np.einsum("ij,ij->i", a, b) * lc + np.einsum("ij,ij->i", b, c) * la \
            + np.einsum("ij,ij->i", c, a) * lb
        omega = 2.0 * np.arctan2(num, den)   # 三角形对点的有向立体角（Van Oosterom 公式）
        w = np.bincount(pi - i, weights=omega, minlength=j - i) / (4 * np.pi)
        out[i:j] = w > 0
    return out


def _confirm_inside(sd, src_local, dst_full, eps):
    """确认“穿插点真的在对面零件里面”；没在里面的改回正值（消除伪法线在棱角处的符号误判）。
    用局部绕数判断，封闭/不封闭网格都适用。"""
    cand = np.nonzero(np.isfinite(sd) & (sd < -eps))[0]
    if len(cand) == 0:
        return sd
    inside = _winding_inside(dst_full, src_local.vertices[cand], sd[cand])
    sd = sd.copy()
    wrong = cand[~inside]
    sd[wrong] = np.abs(sd[wrong])
    return sd


def worst_patch(mesh, sd, mask, va, eps):
    """把穿插点按网格连通分成一块块，返回最严重且“成片”的那块 (深度, 面积, 是否可信)。
    零散的几个点（网格接缝、开放边界造成的误判）不会连成片。"""
    best = (0.0, 0.0, False)
    for comp in _components(mesh, mask):
        a = float(va[comp].sum())
        d = abs(_wpercentile(sd[comp], va[comp], 10))
        ok = plausible(d, a) and d >= eps
        cand = (d, a, ok)
        # 优先可信的成片穿插，其次更深的
        if (ok, d) > (best[2], best[0]):
            best = cand
    return best


def plausible(depth, area):
    """真实穿插深度 d 时，重叠区域面积至少约 π·d²/2；又深又窄的细条多半是网格不封闭造成的误判。"""
    return area >= 0.5 * math.pi * depth * depth


def _check_pair(a, b, s):
    """检测一对零件，返回 (PairResult 或 None, 日志列表)"""
    logs = []
    la = local_mesh(a.mesh, b.mesh, s)
    lb = local_mesh(b.mesh, a.mesh, s)
    if la is None or lb is None:
        logs.append(_T('   没有配合区域，跳过'))
        return None, logs
    sd_ab = signed_distance_near(la, lb, s.search, s.interference_eps)
    sd_ba = signed_distance_near(lb, la, s.search, s.interference_eps)
    sd_ab = _confirm_inside(sd_ab, la, b.mesh, s.interference_eps)
    sd_ba = _confirm_inside(sd_ba, lb, a.mesh, s.interference_eps)
    na, nb = np.isfinite(sd_ab).sum(), np.isfinite(sd_ba).sum()
    if na < 3 and nb < 3:
        logs.append(_T('   没有配合区域，跳过'))
        return None, logs
    # 用配合区域里顶点更多（更密）的一侧做主分析
    if nb > na:
        a, b, sd_ab, sd_ba, la, lb = b, a, sd_ba, sd_ab, lb, la
    res = analyze_pair(Part(a.name, la, a.source), b, s, sd=sd_ab)
    if res is None:
        return None, logs
    axis, regions, sd = res
    rev = sd_ba[np.isfinite(sd_ba)]
    rmin = float(rev.min()) if len(rev) else None
    rcount = int((rev < -s.interference_eps).sum()) if len(rev) else 0
    rsure = True
    if rcount:
        vb = _vertex_area(lb)
        fin = np.isfinite(sd_ba)
        rarea = float(vb[fin & (sd_ba < -s.interference_eps)].sum())
        if rcount < s.min_reverse_verts or rarea < s.min_interf_area:
            rcount = 0
        else:
            negm = fin & (sd_ba < -s.interference_eps)
            d, _pa, rsure = worst_patch(lb, sd_ba, negm, vb, s.interference_eps)
            rmin = -d
            if abs(rmin) < s.tol_min:
                rcount = 0   # 只是很浅的贴合误差，不单独报
    pr = PairResult(a, b, axis, regions, rmin, rcount, sd, la, lb)
    already = any(r.level == "bad" and (contains(r.verdict, "干涉") or contains(r.verdict, "零间隙")
                                        or contains(r.verdict, "穿插"))
                  for r in regions)
    if rcount and not already:
        if rsure:
            regions.append(Region(kind="反向干涉", index=1, gap_min=rmin, verdict=
                                  _T('{b_name} 有 {rcount} 个顶点插入 {a_name}，最深 {0:.3f}mm').format(abs(rmin), b_name=b.name, rcount=rcount, a_name=a.name), level="bad"))
        else:
            regions.append(Region(kind="反向干涉", index=1, gap_min=rmin, verdict=
                                  _T('疑似：{b_name} 有 {rcount} 个顶点在 {a_name} 内侧 {0:.3f}mm（网格不封闭，无法确认）').format(abs(rmin), b_name=b.name, rcount=rcount, a_name=a.name), level="warn"))
    logs.append(_T('   找到 {0} 个桩位，{1} 个其他区域').format(len(pr.pegs), len(regions) - len(pr.pegs)))
    if s.do_pegwall and pr.pegs:
        try:
            import pegcheck_pegwall as pegwall
            logs += pegwall.check_pair(pr, s, __import__(__name__))
        except Exception as e:      # 不影响其他检测结果
            logs.append(_T('   [提示] 桩位穿出/孔壁检查失败：{e}').format(e=e))
    if s.do_undercut:
        logs.append(_check_undercut(pr, s))
    return pr, logs


def _light_mesh(mesh):
    """倒扣检查用的挡面网格：封闭网格简化到误差 0.02mm（ZBrush 高模能快很多倍）；做不了就用原网格。"""
    side = _side(mesh)
    with _mesh_lock(mesh):
        light = side.get("light")
        if light is None:
            light = mesh
            try:
                import manifold3d as m3
                solid = m3.Manifold(m3.Mesh(np.ascontiguousarray(mesh.vertices, np.float32),
                                            np.ascontiguousarray(mesh.faces, np.uint32)))
                if solid.status() == m3.Error.NoError and not solid.is_empty():
                    out = solid.simplify(0.02).to_mesh()
                    light = trimesh.Trimesh(out.vert_properties[:, :3], out.tri_verts, process=False)
            except Exception:
                light = mesh
            _ = (light.triangles, light.face_normals)
            side["light"] = light
    return light


def _check_undercut(pr: PairResult, s: Settings):
    """能不能直线拔出；不能就往 pr.regions 里加一条“倒扣”。返回日志。"""
    la, lb = pr.a_mesh, pr.b_mesh
    axes = [pr.axis]
    vn = la.vertex_normals
    va = _vertex_area(la)
    for r in pr.pegs:                 # 每个桩自己的轴向（多根桩方向可能不同）
        axes.append(estimate_axis(vn[r.vert_idx], va[r.vert_idx]))
    res = undercut.check(la, lb, axes, lambda m, p: _closest_knn(m, p)[1],
                         s.undercut_allow, s.undercut_min_area,
                         solid_a=_light_mesh(pr.a.mesh), solid_b=_light_mesh(pr.b.mesh))
    if res["free"]:
        d = res["dir"]
        pr.pull = tuple(float(x) for x in d)
        return _T('   倒扣：无（{pr_a_name} 可沿 ({0:.2f}, {1:.2f}, {2:.2f}) 直线拔出）').format(d[0], d[1], d[2], pr_a_name=pr.a.name)
    depth = res["depth"]
    amount = _T('超过 {depth:.0f}mm').format(depth=depth) if depth >= 5 else _T('约 {depth:.2f}mm').format(depth=depth)
    sure = _side(pr.a.mesh).get("closed", True) and _side(pr.b.mesh).get("closed", True)
    if depth >= s.tol_min:
        verdict, level = _T('倒扣：直线装不进去，挡住量{amount}').format(amount=amount), "bad"
    else:
        verdict, level = _T('轻微倒扣：装的时候会卡一下，挡住量{amount}').format(amount=amount), "warn"
    if not sure:
        verdict, level = _T('疑似{verdict}（网格有开口，请核对）').format(verdict=verdict), "warn"
    d = res["dir"]
    pr.regions.append(Region(
        kind="倒扣", index=1, area=res["area"], verdict=verdict, level=level,
        center=tuple(res["center"] / s.unit_scale), vert_idx=res["a_idx"],
        feats=dict(depth=depth, mover=pr.a.name, insert=tuple(float(-x) + 0.0 for x in d))))
    return "   " + verdict


def check_all(parts, s, log=print, progress=None):
    """检查所有包围盒互相靠近的零件对；多对零件用多个线程同时检测。"""
    pairs = []
    n = len(parts)
    for i in range(n):
        for j in range(i + 1, n):
            bi, bj = parts[i].mesh.bounds, parts[j].mesh.bounds
            if np.all(bi[0] - s.search <= bj[1]) and np.all(bj[0] - s.search <= bi[1]):
                pairs.append((i, j))
    # 大的零件对先跑，避免最后只剩一个大任务拖时间
    pairs.sort(key=lambda ij: -(len(parts[ij[0]].mesh.faces) + len(parts[ij[1]].mesh.faces)))
    workers = resolve_workers(s, max(len(pairs), 1))
    threads, ram = hardware_info()
    log(_T('共 {0} 对零件需要检测；电脑 {threads} 线程 / {ram:.0f} GB 内存，同时检测 {workers} 对').format(len(pairs), threads=threads, ram=ram, workers=workers))
    for p in parts:
        _prewarm(p.mesh)
        _side(p.mesh)["closed"] = _side(p.mesh)["watertight"]
    out = [None] * len(pairs)
    if progress:
        progress(0, len(pairs), _T('开始'))
    if workers <= 1:
        for k, (i, j) in enumerate(pairs):
            if progress:
                progress(k, len(pairs), f"{parts[i].name} <-> {parts[j].name}")
            log(_T('检测 {0} <-> {1} ...').format(parts[i].name, parts[j].name))
            out[k], logs = _check_pair(parts[i], parts[j], s)
            for m in logs:
                log(m)
    else:
        import concurrent.futures as cf
        done = 0
        ex = cf.ThreadPoolExecutor(max_workers=workers)
        try:
            futs = {ex.submit(_check_pair, parts[i], parts[j], s): k for k, (i, j) in enumerate(pairs)}
            for f in cf.as_completed(futs):
                k = futs[f]
                i, j = pairs[k]
                out[k], logs = f.result()
                done += 1
                log(f"[{done}/{len(pairs)}] {parts[i].name} <-> {parts[j].name}")
                for m in logs:
                    log(m)
                if progress:
                    progress(done, len(pairs), f"{parts[i].name} <-> {parts[j].name}")
        finally:
            ex.shutdown(wait=False, cancel_futures=True)
    results = [r for r in out if r is not None]
    results.sort(key=lambda pr: pr.title)
    if getattr(s, "gpu_mode", "关") != "关":
        log(perf.gpu_status())
    if progress:
        progress(len(pairs), len(pairs), _T('完成'))
    return results


# --------------------------------------------------------------------------- #
# 导出
# --------------------------------------------------------------------------- #
def gap_colors(sd, s: Settings):
    """红=干涉 橙=过紧 绿=合适 蓝=过松 灰=不在配合区"""
    c = np.full((len(sd), 3), 200, np.uint8)
    f = np.isfinite(sd)
    c[f & (sd < -s.interference_eps)] = (230, 30, 30)
    c[f & (sd >= -s.interference_eps) & (sd < s.tol_min)] = (255, 150, 0)
    c[f & (sd >= s.tol_min) & (sd <= s.tol_max)] = (40, 200, 70)
    c[f & (sd > s.tol_max)] = (50, 120, 255)
    return c


def region_colors(pr: "PairResult", s: Settings):
    """3D / 导出用的颜色：只有桩位按公差着色；贴合面等只标出穿插（红），其余为中性色。"""
    sd = pr.a_sd
    c = np.full((len(sd), 3), (95, 102, 112), np.uint8)            # 不在配合区：深灰
    near = np.isfinite(sd)
    c[near] = (170, 176, 186)                                        # 贴合面 / 其他靠近：浅灰
    for r in pr.regions:
        if r.kind == "桩位" and r.vert_idx is not None:
            c[r.vert_idx] = gap_colors(sd[r.vert_idx], s)
    bad = near & (sd < -s.interference_eps)
    c[bad] = (230, 30, 30)
    for r in pr.regions:
        if r.vert_idx is None or not len(r.vert_idx):
            continue
        if r.kind == "倒扣":
            c[r.vert_idx] = (200, 60, 230)                           # 倒扣挡住的地方：紫色
        elif r.kind == "桩位穿出":
            c[r.vert_idx] = (255, 40, 200)                           # 桩穿出外表面：品红
        elif r.kind == "孔壁过薄":
            c[r.vert_idx] = (255, 210, 0) if r.level == "warn" else (255, 120, 0)   # 孔壁薄：黄 / 橙
    return c


def export_heatmap(pr: PairResult, s: Settings, folder):
    """导出带颜色的模型：OBJ(#MRGB，可在 ZBrush 里当 Polypaint 看) + PLY(通用)"""
    os.makedirs(folder, exist_ok=True)
    safe = "".join(ch if ch not in '\\/:*?"<>|' else "_" for ch in f"{pr.a.name}__vs__{pr.b.name}")
    col = region_colors(pr, s)
    m = pr.a_mesh
    verts = m.vertices / s.unit_scale  # 还原到 ZBrush 原单位，方便叠回去
    obj_path = os.path.join(folder, safe + _T('_间隙色图.obj'))
    with open(obj_path, "w", encoding="utf-8") as f:
        f.write("# PegCheck gap heatmap\n")
        f.write("\n".join(f"v {x:.6f} {y:.6f} {z:.6f}" for x, y, z in verts))
        f.write("\n")
        hexes = [f"ff{r:02x}{g:02x}{b:02x}" for r, g, b in col]
        for i in range(0, len(hexes), 64):
            f.write("#MRGB " + "".join(hexes[i:i + 64]) + "\n")
        f.write("g " + safe + "\n")
        f.write("\n".join(f"f {a + 1} {b + 1} {c + 1}" for a, b, c in m.faces))
        f.write("\n")
    ply_path = os.path.join(folder, safe + _T('_间隙色图.ply'))
    out = trimesh.Trimesh(verts, m.faces, process=False)
    out.visual.vertex_colors = np.hstack([col, np.full((len(col), 1), 255, np.uint8)])
    out.export(ply_path)
    return obj_path, ply_path


def _fmt(x, nd=3):
    if x is None:
        return "-"
    t = f"{x:.{nd}f}"
    return t[1:] if t.startswith("-") and float(t) == 0 else t


def rows_for(pr: PairResult):
    for r in pr.regions:
        yield [pr.title, f"{_T(r.kind)}{r.index}", _T(r.gender), _fmt(r.diameter, 2),
               _fmt(r.gap_min), _fmt(r.gap_mean), _fmt(r.gap_max), _fmt(r.ecc),
               _fmt(r.end_gap), r.verdict, r.level]


HEADERS = [_T('零件对'), _T('区域'), _T('凸/凹(A侧)'), _T('直径mm'), _T('最小间隙'), _T('平均间隙'), _T('最大间隙'),
           _T('偏心'), _T('端部间隙'), _T('结论'), _T('等级')]


def export_csv(results, path, healths=None):
    import csv
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(HEADERS)
        for pr in results:
            for row in rows_for(pr):
                w.writerow(row)
        if healths:
            w.writerow([])
            w.writerow([_T('零件'), _T('体积mm³'), _T('树脂g'), _T('壳'), _T('破洞'), _T('环'), _T('体积变化%'), _T('问题类型'), _T('说明'), _T('等级')])
            for h in healths:
                dv = f"{h.compare['dvol']:+.1f}" if h.compare else ""
                base = [h.name, f"{h.volume:.1f}", f"{h.resin_g:.1f}", h.shells, h.holes, h.genus, dv]
                if not h.issues:
                    w.writerow(base + ["", _T('正常'), "ok"])
                for i in h.issues:
                    w.writerow(base + [_T(i.kind), i.verdict, i.level])


def _health_html(healths, s, color):
    import html
    out = [_T("<h2>零件体检</h2><p class='muted'>最小壁厚 {s_min_wall:.2f} mm · 薄区至少 {s_thin_min_area:g} mm² 才列出 · 树脂用量按 1.12 g/cm³ 估算</p>").format(s_min_wall=s.min_wall, s_thin_min_area=s.thin_min_area)]
    has_cmp = any(h.compare for h in healths)
    out.append(_T('<table><tr><th>零件</th><th>体积 mm³</th><th>树脂 g</th><th>壳</th><th>破洞</th><th>环</th>')
               + (_T('<th>对比原件</th>') if has_cmp else "") + _T('<th>问题</th></tr>'))
    order = {"bad": 0, "warn": 1, "info": 2, "ok": 3}
    for h in sorted(healths, key=lambda h: (order.get(h.worst_level, 3), h.name)):
        cmp = ""
        if has_cmp:
            c = h.compare
            cmp = (_T('<td>体积 {0:+.1f}%<br>环 {1}→{2}</td>').format(c['dvol'], c['genus0'], c['genus1']) if c else "<td>-</td>")
        iss = "<br>".join(f"<span class='tag' style='background:{color[i.level]}'>{html.escape(_T(i.kind))}</span> "
                          f"{html.escape(i.verdict)}" for i in h.issues) or _T('正常')
        out.append(f"<tr><td>{html.escape(h.name)}</td><td>{h.volume:,.1f}</td><td>{h.resin_g:.1f}</td>"
                   f"<td>{h.shells}</td><td>{h.holes}</td><td>{h.genus}</td>{cmp}"
                   f"<td style='text-align:left'>{iss}</td></tr>")
    tot = sum(h.volume for h in healths)
    out.append(_T("</table><p class='muted'>合计体积 {tot:,.0f} mm³，树脂约 {0:.0f} g（不含支撑）。</p>").format(tot / 1000 * 1.12, tot=tot))
    return out


def export_html(results, s: Settings, path, parts=None, healths=None):
    import datetime
    import html
    color = {"bad": "#e5484d", "warn": "#f5a524", "ok": "#30a46c", "info": "#8b8d98"}
    out = []
    npeg = sum(len(p.pegs) for p in results)
    nbad = sum(1 for p in results for r in p.regions if r.level == "bad")
    nwarn = sum(1 for p in results for r in p.regions if r.level == "warn")
    title = _T('手办桩位公差检测报告')
    font = {"zh": '"Microsoft YaHei"', "en": '"Segoe UI"', "ja": '"Yu Gothic UI","Meiryo"'}[i18n.LANG]
    out.append(f"""<!doctype html><html lang="{i18n.html_lang()}"><head><meta charset="utf-8">
<title>{title}</title><meta name="viewport" content="width=device-width,initial-scale=1">
<style>
body{{font-family:{font},system-ui,sans-serif;margin:24px;color:#222;background:#fafafa}}
h1{{font-size:22px}} h2{{font-size:17px;margin-top:28px}}
table{{border-collapse:collapse;width:100%;background:#fff;font-size:13px}}
th,td{{border:1px solid #ddd;padding:6px 8px;text-align:center}} th{{background:#f0f0f3}}
.tag{{display:inline-block;padding:1px 8px;border-radius:10px;color:#fff;font-size:12px}}
.sum{{display:flex;gap:16px;flex-wrap:wrap}} .card{{background:#fff;border:1px solid #ddd;border-radius:8px;padding:10px 16px}}
.card b{{font-size:22px;display:block}} .muted{{color:#777;font-size:12px}}
</style></head><body>
<h1>{title}</h1>
<p class="muted">{datetime.datetime.now():%Y-%m-%d %H:%M} · {_T('目标单边间隙')} {s.tol_min:.2f}–{s.tol_max:.2f} mm ·
{_T('搜索半径')} {s.search:.2f} mm · {_T('1 模型单位 =')} {s.unit_scale:g} mm</p>
<div class="sum">
<div class="card"><b>{len(results)}</b>{_T('零件配合对')}</div>
<div class="card"><b>{npeg}</b>{_T('桩位')}</div>
<div class="card"><b style="color:{color['bad']}">{nbad}</b>{_T('不合格')}</div>
<div class="card"><b style="color:{color['warn']}">{nwarn}</b>{_T('需注意')}</div></div>""")
    if parts:
        out.append(_T('<h2>零件</h2><table><tr><th>名称</th><th>顶点数</th><th>尺寸 mm</th><th>封闭</th></tr>'))
        for p in parts:
            e = p.mesh.extents
            out.append(_T('<tr><td>{0}</td><td>{1:,}</td><td>{2:.1f} × {3:.1f} × {4:.1f}</td><td>{5}</td></tr>').format(html.escape(p.name), len(p.mesh.vertices), e[0], e[1], e[2], _T('是') if p.mesh.is_watertight else '<b style=color:#e5484d>' + _T('否') + '</b>'))
        out.append("</table>")
    for pr in results:
        ax = pr.axis
        out.append(_T("<h2>{0}</h2><p class='muted'>分析侧 A = {1}，插入方向 ≈ ({2:.2f}, {3:.2f}, {4:.2f})").format(html.escape(pr.title), html.escape(pr.a.name), ax[0], ax[1], ax[2])
                   + (_T(' · 无倒扣，A 拔出方向 ({0:.2f}, {1:.2f}, {2:.2f})').format(pr.pull[0], pr.pull[1], pr.pull[2]) if pr.pull else "")
                   + "</p>")
        out.append("<table><tr>" + "".join(f"<th>{h}</th>" for h in HEADERS[1:10]) + _T('<th>位置(原单位)</th></tr>'))
        for r, row in zip(pr.regions, rows_for(pr)):
            c = color[r.level]
            cells = "".join(f"<td>{html.escape(str(x))}</td>" for x in row[1:9])
            pos = ", ".join(f"{x:.2f}" for x in r.center)
            out.append(f"<tr>{cells}<td><span class='tag' style='background:{c}'>"
                       f"{html.escape(r.verdict)}</span></td><td>{pos}</td></tr>")
        out.append("</table>")
    if healths:
        out.extend(_health_html(healths, s, color))
    out.append(_T("<p class='muted'>间隙均为单边值（直径方向间隙 ≈ 2 × 单边）。负数 = 穿插干涉。偏心 = 桩与孔中心错开的距离。端部间隙 = 桩头到孔底。桩位穿出 = 装好位置下桩有一部分落在被装配件外面、从外面看得见（“最小间隙”列为负的伸出量）；孔壁过薄 = 孔周围剩余壁厚低于 {s_peg_min_wall:.1f} mm（“最小间隙”列为最薄壁厚），翻硅胶模易成破孔。</p></body></html>").format(s_peg_min_wall=s.peg_min_wall))
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(out))
