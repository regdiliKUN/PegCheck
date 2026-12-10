# -*- coding: utf-8 -*-
"""倒扣自动修复：按平面重新切分两个零件（不是普通布尔）

普通布尔 A − B 会把对方的弧面整个刻进 A，弧面切口很难装。这里改成：
1. 找两个零件接触 / 穿插的那一圈（接触区边界），拟合平面；再加上倒扣检测给出的装入方向、桩轴方向，
   组成候选切面法向 n。每个 n 在接触区深度范围内取几个切面位置 c。
2. 切分范围 Z = 接触区（两边贴近 / 穿插的点）在切面上的投影轮廓，外扩一点，沿 n 拉成柱形。
   Z 内两件的材料（并集）按切面重新分配：切面上方给 A、下方给 B；平面两侧各让出半个间隙，
   柱形侧壁也让出一个间隙。Z 外完全不动，所以整体外形不变，只是接缝变成了平面。
3. 已识别的桩位（除了倒扣本身卡在上面的那个）整根保护：从 Z 里挖掉，原样保留，不改桩结构。
4. 每个方案生成新网格后复验：直线装入（倒扣检测）、桩有没有穿出对方外表面 / 孔壁够不够厚、
   两边新出现的薄壁（默认 ≥ 1.5 mm）、碎块、新增环。不合格的照样列出来，并写明原因。
只用平面（低阶曲面没做）；只考虑这两个零件之间。
"""
from __future__ import annotations
from pegcheck_i18n import _T, contains

import math
import os
from dataclasses import dataclass, field

import numpy as np
import trimesh

import pegcheck_core as core
import pegcheck_health as health


class FixError(Exception):
    pass


@dataclass
class Plan:
    no: int
    normal: np.ndarray
    offset: float
    source: str                     # 法向来源：接缝拟合 / 装入方向 / 桩轴 ...
    tilt: float                     # 和接缝拟合平面的夹角（度）
    moved: float                    # 换边的材料体积 mm³（越小改动越少）
    plane_center: np.ndarray = None
    plane_size: float = 10.0
    a_new: trimesh.Trimesh = field(default=None, repr=False)
    b_new: trimesh.Trimesh = field(default=None, repr=False)
    checked: bool = False
    ok: bool = False
    problems: list = field(default_factory=list)
    notes: list = field(default_factory=list)
    undercut: str = "-"
    wall_a: float | None = None     # 切完新出现的最薄壁厚（None = 没有新薄区）
    wall_b: float | None = None
    vol_a: tuple = (0.0, 0.0)
    vol_b: tuple = (0.0, 0.0)
    pair: object = field(default=None, repr=False)   # 复验得到的 PairResult

    @property
    def status(self):
        if not self.checked:
            return _T('未复验')
        return _T('合格') if self.ok else _T('不合格')


@dataclass
class FixResult:
    a: object
    b: object
    plans: list
    gap: float
    min_wall: float
    log: list

    @property
    def best(self):
        good = [p for p in self.plans if p.ok]
        return good[0] if good else None


# --------------------------------------------------------------------------- #
# manifold 工具
# --------------------------------------------------------------------------- #
def _m3():
    import manifold3d as m3
    return m3


def to_solid(mesh, name):
    m3 = _m3()
    s = m3.Manifold(m3.Mesh(np.ascontiguousarray(mesh.vertices, np.float32),
                            np.ascontiguousarray(mesh.faces, np.uint32)))
    if s.status() != m3.Error.NoError or s.is_empty() or s.volume() <= 0:
        raise FixError(_T('{name} 不是封闭、朝外的实体网格（{0}），没法做实体切分。请先在 ZBrush 里 Close Holes / DynaMesh 后再导出。').format(s.status(), name=name))
    return s


def to_mesh(solid):
    m = solid.to_mesh()
    return trimesh.Trimesh(np.asarray(m.vert_properties[:, :3], float), np.asarray(m.tri_verts), process=False)


def _frame(n):
    t = np.array([1.0, 0, 0]) if abs(n[0]) < 0.9 else np.array([0, 1.0, 0])
    u = np.cross(n, t)
    u /= np.linalg.norm(u)
    return u, np.cross(n, u)


def _prism(pts2d, grow, n, z0, z1):
    """pts2d（切面坐标）的凸包外扩 grow，沿 n 从 z0 拉到 z1。"""
    m3 = _m3()
    cs = m3.CrossSection.hull_points([tuple(map(float, p)) for p in pts2d])
    if grow > 0:
        cs = cs.offset(grow, m3.JoinType.Round, 2.0, 48)
    pr = m3.Manifold.extrude(cs, float(z1 - z0))
    u, v = _frame(n)
    M = np.column_stack([u, v, n, n * z0])          # 局部 (x, y, z) → 世界
    return pr.transform(M)


def _cylinder(center, axis, r, length):
    m3 = _m3()
    c = m3.Manifold.cylinder(float(length), float(r), float(r), 48)
    u, v = _frame(axis)
    o = np.asarray(center, float) - axis * length / 2
    return c.transform(np.column_stack([u, v, axis, o]))


def _dilate(solid, d):
    """沿顶点法线把实体往外胀 d（只用在切分区里的小块上，d 很小，用来填两件之间的配合缝）。"""
    m3 = _m3()
    m = to_mesh(solid)
    if not len(m.faces):
        return solid
    vn = core._angle_vertex_normals(m)
    # 斜接外胀：尖棱处按相邻面夹角放大外胀量，保证每个相邻面都至少外移 d（不会在棱上“削角”留缝）
    fv = m.faces.ravel()
    dots = np.einsum("ij,ij->i", vn[fv], np.repeat(m.face_normals, 3, axis=0))
    order = np.argsort(fv, kind="stable")
    fs = fv[order]
    starts = np.r_[0, np.nonzero(np.diff(fs))[0] + 1]
    mind = np.ones(len(m.vertices))
    mind[fs[starts]] = np.minimum.reduceat(dots[order], starts)
    v = m.vertices + vn * (d / np.clip(mind, 0.33, 1.0))[:, None]
    out = m3.Manifold(m3.Mesh(np.ascontiguousarray(v, np.float32), np.ascontiguousarray(m.faces, np.uint32)))
    if out.status() != m3.Error.NoError:
        return solid
    return out + solid


def _below_top(solid, n, z0, z1, max_cells=360_000):
    """solid 在每一列（沿 n 看）最高点以下的区域：做一张高度图，拼成封闭的高度场实体。"""
    import pegcheck_undercut as uc
    m3 = _m3()
    m = to_mesh(solid)
    if not len(m.faces):
        return m3.Manifold()
    u, v = _frame(n)
    P2 = np.stack([m.vertices @ u, m.vertices @ v], 1)
    lo, hi = P2.min(0) - 0.3, P2.max(0) + 0.3
    step = max(0.12, float(np.sqrt(np.prod(hi - lo) / max_cells)))
    nx, ny = (np.ceil((hi - lo) / step).astype(int) + 1)
    gx, gy = np.meshgrid(lo[0] + np.arange(nx) * step, lo[1] + np.arange(ny) * step, indexing="ij")
    top = z1 + 1.0
    org = gx.ravel()[:, None] * u + gy.ravel()[:, None] * v + top * n
    t = uc._ray_t(org, -n, m.triangles, m.face_normals)
    bot = z0 - 1.0
    h = np.where(np.isfinite(t), top - t, bot + 0.05).reshape(nx, ny)
    # 顶面网格 + 底面 + 四周侧壁
    idx = np.arange(nx * ny).reshape(nx, ny)
    V_top = org - (top - h.ravel())[:, None] * n
    V_bot = gx.ravel()[:, None] * u + gy.ravel()[:, None] * v + bot * n
    V = np.vstack([V_top, V_bot])
    a_, b_, c_, d_ = idx[:-1, :-1].ravel(), idx[1:, :-1].ravel(), idx[1:, 1:].ravel(), idx[:-1, 1:].ravel()
    F = [np.stack([a_, b_, c_], 1), np.stack([a_, c_, d_], 1)]
    off = nx * ny
    F += [np.stack([a_, c_, b_], 1) + off, np.stack([a_, d_, c_], 1) + off]
    ring = np.concatenate([idx[:, 0], idx[-1, 1:], idx[-2::-1, -1], idx[0, -2:0:-1]])
    r2 = np.roll(ring, -1)
    F += [np.stack([ring, r2 + off, r2], 1), np.stack([ring, ring + off, r2 + off], 1)]
    F = np.vstack(F)
    mm = trimesh.Trimesh(V, F, process=False)
    if mm.volume < 0:
        F = F[:, ::-1]
    out = m3.Manifold(m3.Mesh(np.ascontiguousarray(V, np.float32), np.ascontiguousarray(F, np.uint32)))
    if out.status() != m3.Error.NoError:
        raise FixError(_T('高度场实体生成失败：{0}').format(out.status()))
    return out


def _upper(s, n, c):
    return s.trim_by_plane(tuple(map(float, n)), float(c))          # n·x ≥ c


def _lower(s, n, c):
    return s.trim_by_plane(tuple(map(float, -n)), float(-c))        # n·x ≤ c


# --------------------------------------------------------------------------- #
# 候选方案
# --------------------------------------------------------------------------- #
def _ring_points(mesh, near):
    """接触区边界：贴近对方的顶点里，和不贴近的顶点相邻的那一圈。按连通分组，返回最大的两组。"""
    e = mesh.edges_unique
    a, b = near[e[:, 0]], near[e[:, 1]]
    cut = a != b
    bd = np.zeros(len(near), bool)
    bd[e[cut, 0][a[cut]]] = True
    bd[e[cut, 1][b[cut]]] = True
    comps = sorted(core._components(mesh, bd), key=len, reverse=True)
    return [mesh.vertices[c] for c in comps[:2] if len(c) >= 12]


def _fit_plane(P):
    c = P.mean(0)
    w, V = np.linalg.eigh(np.cov((P - c).T))
    return V[:, 0], c, float(np.sqrt(max(w[0], 0)))      # 法向、中心、离平面的均方根（平不平）


def _angle(a, b):
    return math.degrees(math.acos(float(np.clip(abs(a @ b), -1, 1))))


def build_candidates(pr, s, gap, log):
    """返回 (候选 [(n, c, 来源, 夹角)], 上下文)。"""
    A, B = pr.a, pr.b
    la, lb = pr.a_mesh, pr.b_mesh
    lim = s.tol_max + 0.1
    sd_a = pr.a_sd
    near_a = np.isfinite(sd_a) & (sd_a <= lim)
    sd_b = core.signed_distance_near(lb, la, s.search, s.interference_eps)
    near_b = np.isfinite(sd_b) & (sd_b <= lim)
    if near_a.sum() < 10 and near_b.sum() < 10:
        raise FixError(_T('两个零件几乎没有接触，找不到接缝。'))
    uc_reg = next((r for r in pr.regions if r.kind == "倒扣"), None)
    blocked = np.zeros(len(la.vertices), bool)
    if uc_reg is not None and uc_reg.vert_idx is not None:
        blocked[uc_reg.vert_idx] = True
    pts = np.vstack([la.vertices[near_a], lb.vertices[near_b], la.vertices[blocked]])
    # 方向：A 应当在切面的 +n 一侧
    if uc_reg is not None:
        ref = -np.asarray(uc_reg.feats["insert"], float)
    else:
        ref = A.mesh.centroid - B.mesh.centroid
    ref = ref / max(np.linalg.norm(ref), 1e-12)

    normals = []

    def add(n, src):
        n = np.asarray(n, float)
        n = n / max(np.linalg.norm(n), 1e-12)
        if n @ ref < 0:
            n = -n
        if any(_angle(n, m) < 3.0 for m, _ in normals):
            return
        normals.append((n, src))

    rings = _ring_points(la, near_a) + _ring_points(lb, near_b)
    # 切分范围两种：整圈（所有接触点）和局部（只取倒扣卡住处附近的接触点）。
    # 两件接触成好几段时，整圈范围太大，会把对方细的地方整段划走、切成几块；局部范围只改卡住的那一块。
    scopes = {"整圈": (pts, rings)}
    if uc_reg is not None and blocked.any():
        from scipy.spatial import cKDTree
        bp = la.vertices[blocked]
        rho = 4.0 + 2.0 * float(uc_reg.feats.get("depth", 0.5))
        tree = cKDTree(bp)
        near_bp = lambda P: tree.query(P, k=1, distance_upper_bound=rho)[0] < np.inf
        lp = pts[near_bp(pts)]
        lr = [R[near_bp(R)] for R in rings]
        lr = [R for R in lr if len(R) >= 12]
        if len(lp) >= 20 and len(lp) < 0.9 * len(pts):
            scopes["局部"] = (lp, lr)
    ring_fit = None
    for k, R in enumerate(rings):
        n, cen, rms = _fit_plane(R)
        if ring_fit is None:
            ring_fit = (n if n @ ref >= 0 else -n, cen, rms)
        add(n, _T('接缝拟合') if k == 0 else _T('接缝拟合{0}').format(k + 1))
    if "局部" in scopes and scopes["局部"][1]:
        n, cen, rms = _fit_plane(np.vstack(scopes["局部"][1]))
        add(n, _T('卡住处接缝拟合'))
    if uc_reg is not None:
        add(ref, _T('最省削的装入方向'))
    # 受保护的桩：桩轴必须和装入方向一致，否则装不进去
    protect = []
    for r in pr.pegs:
        if r.gender == "套合" or "axis" not in r.feats:
            continue
        if uc_reg is not None and blocked[r.vert_idx].mean() > 0.05:
            continue                     # 倒扣就卡在这个“桩”上：它是要切的东西，不保护
        protect.append(r)
        add(r.feats["axis"], _T('桩轴'))
    add(pr.axis, _T('配合主轴'))
    if ring_fit is None:
        ring_fit = (normals[0][0], pts.mean(0), 0.0)
    if ring_fit[2] > 0:
        log(_T('接缝拟合平面：法向 ({0:.2f}, {1:.2f}, {2:.2f})，接缝离平面均方根 {3:.2f} mm；接缝 {4} 段').format(ring_fit[0][0], ring_fit[0][1], ring_fit[0][2], ring_fit[2], len(rings)))
    cands = []
    for scope, (sp, sr) in scopes.items():
        for n, src in normals:
            proj = sp @ n
            levels = [float(np.median(np.vstack(sr) @ n))] if sr else []
            levels += list(np.percentile(proj, [10, 30, 50, 70, 90]))
            uniq = []
            for c in levels:
                if all(abs(c - x) > 0.3 for x in uniq):
                    uniq.append(float(c))
            for c in uniq:
                cands.append((n, c, _T(scope) + "·" + src, _angle(n, ring_fit[0]), scope))
    # 填缝的外胀量：比两件之间实际的配合缝稍大（缝太大填不上时，复验会报“切穿”）
    g = np.concatenate([sd_a[near_a], sd_b[near_b]])
    g = g[g > 0]
    fill_d = float(np.clip(1.2 * np.percentile(g, 90), 0.1, s.search)) if len(g) else 0.1
    ctx = dict(scopes={k: v[0] for k, v in scopes.items()}, protect=protect, ring=ring_fit, fill_d=fill_d)
    return cands, ctx


# --------------------------------------------------------------------------- #
# 生成
# --------------------------------------------------------------------------- #
class _Zone:
    """一个法向对应的切分范围（和切面位置无关，同一个法向的方案共用）。"""

    def __init__(self, n, pts, SA, SB, protect, gap, s, fill_d):
        u, v = _frame(n)
        P2 = np.stack([pts @ u, pts @ v], 1)
        proj = pts @ n
        lo, hi = pts.min(0) - 2.0, pts.max(0) + 2.0         # 两件穿插的部分也要整个包进来（只看这一带）
        ov = (SA ^ SB) ^ _m3().Manifold.cube(tuple(map(float, hi - lo))).translate(tuple(map(float, lo)))
        z0, z1 = float(proj.min()), float(proj.max())
        if not ov.is_empty():
            ovm = to_mesh(ov)
            P2 = np.vstack([P2, np.stack([ovm.vertices @ u, ovm.vertices @ v], 1)])
            z0, z1 = min(z0, float((ovm.vertices @ n).min())), max(z1, float((ovm.vertices @ n).max()))
        z0, z1 = z0 - 0.6, z1 + 0.6
        self.n, self.z0, self.z1 = n, z0, z1
        self.zin = _prism(P2, 0.2, n, z0, z1)
        self.zout = _prism(P2, 0.2 + gap, n, z0, z1)
        L = (z1 - z0) + 40
        for r in protect:
            f = r.feats
            col = _cylinder(f["c_mm"], np.asarray(f["axis"], float), f["rmax"] + s.tol_max + 0.6, L)
            self.zin = self.zin - col
            self.zout = self.zout - col
        self.ua = SA ^ self.zout
        self.ub = SB ^ self.zout
        # 两件之间的配合缝 / 小空隙要填实，否则“合起来再按平面分”会切出两层互不相连的壳
        d = self.fill_d = fill_d
        fill = (_dilate(self.ua, d) ^ _dilate(self.ub, d)) ^ self.zout
        # 旧接缝在区内整圈填实：切完以后它两边归同一件，不再是分模线（否则会留下窄槽）
        u0 = self.ua + self.ub
        self.fill = fill - u0
        self.uz = u0 + fill
        self.a_rest = None
        self.b_rest = None
        c2 = P2.mean(0)
        self.center2 = c2
        self.size = float(np.ptp(P2, axis=0).max()) * 1.3 + 2
        self.u, self.v = u, v

    def moved(self, c, gap):
        n = self.n
        keep_a = _upper(self.ua ^ self.zin, n, c + gap / 2).volume()
        keep_b = _lower(self.ub, n, c - gap / 2).volume()
        return (self.ua.volume() - keep_a) + (self.ub.volume() - keep_b)

    def build(self, SA, SB, c, gap):
        n = self.n
        if self.a_rest is None:
            self.a_rest = SA - self.zout
            self.b_rest = SB - self.zout
        a = self.a_rest + _upper(self.uz ^ self.zin, n, c + gap / 2)
        b = self.b_rest + _lower(self.uz, n, c - gap / 2)
        return a.simplify(0.002), b.simplify(0.002)        # 清掉布尔留下的零体积碎面


def plan(pr, s, gap=None, min_wall=1.5, top=4, max_check=8, log=print, progress=None):
    """对一个有倒扣的零件对算候选方案并复验。返回 FixResult。"""
    gap = (s.tol_min + s.tol_max) / 2 if gap is None else gap
    msgs = []

    def say(m):
        msgs.append(m)
        log(m)
    A, B = pr.a, pr.b
    SA, SB = to_solid(A.mesh, A.name), to_solid(B.mesh, B.name)
    cands, ctx = build_candidates(pr, s, gap, say)
    say(_T('候选切面 {0} 个（{1} 个方向，切分范围 {2}），切面间隙 {gap:.2f} mm，最小壁厚要求 {min_wall:.1f} mm；保护桩位 {3} 个').format(len(cands), len({id(c[0]) for c in cands}), '/'.join(_T(k) for k in ctx['scopes']), len(ctx['protect']), gap=gap, min_wall=min_wall))
    zones = {}
    plans = []
    for k, (n, c, src, tilt, scope) in enumerate(cands):
        if progress:
            progress(k, len(cands), _T('估算切面'))
        z = zones.get((id(n), scope))
        if z is None:
            z = zones[(id(n), scope)] = _Zone(n, ctx["scopes"][scope], SA, SB, ctx["protect"], gap, s, ctx["fill_d"])
        p = Plan(no=0, normal=n, offset=c, source=src, tilt=tilt, moved=z.moved(c, gap))
        p.plane_center = z.u * z.center2[0] + z.v * z.center2[1] + n * c
        p.plane_size = z.size
        p._zone = z
        plans.append(p)
    # 换边体积小的先复验；同样小的更接近接缝平面的优先
    plans.sort(key=lambda p: (round(p.moved, 1), p.tilt))
    for i, p in enumerate(plans):
        p.no = i + 1
    base = _baseline(pr)
    checked = 0
    for p in plans:
        if checked >= max_check or (checked >= top and any(q.ok for q in plans)):
            break
        checked += 1
        if progress:
            progress(checked, min(max_check, len(plans)), _T('复验方案 {p_no}').format(p_no=p.no))
        say(_T('复验方案 {p_no}：{p_source}，法向 ({0:.2f}, {1:.2f}, {2:.2f})，位置 {p_offset:.2f}，换边体积 {p_moved:.1f} mm³').format(p.normal[0], p.normal[1], p.normal[2], p_no=p.no, p_source=p.source, p_offset=p.offset, p_moved=p.moved))
        try:
            _verify(p, pr, s, SA, SB, gap, min_wall, base, say)
        except Exception as e:      # 某个方案布尔失败不影响其他方案
            p.checked, p.ok = True, False
            p.problems.append(_T('生成失败：{e}').format(e=e))
            say(_T('   生成失败：{e}').format(e=e))
    if not any(p.ok for p in plans):
        _diagnose(pr, ctx, say, plans)
    order = {True: 0, False: 1}
    plans.sort(key=lambda p: (not p.checked, order[p.ok], round(p.moved, 1), p.tilt))
    for p in plans:
        p.__dict__.pop("_zone", None)
    return FixResult(A, B, plans, gap, min_wall, msgs)


def _diagnose(pr, ctx, say, plans=()):
    """全部方案都不合格时，看看是不是接触处本身太薄（薄片、发丝），平面切分怎么切都会切断。"""
    from scipy.spatial import cKDTree
    lost = [p for p in plans if any(contains(q, "切完没有了") for q in p.problems)]
    if lost and len(lost) >= len([p for p in plans if p.checked]) / 2:
        say(_T('诊断：倒扣卡在桩本身上（例如桩头比孔口大），平面切分要么把桩切掉、要么把桩并进对方，会改变桩结构，不适合自动修。建议改桩：削小桩头 / 扩大孔口，或换成直桩。'))
        return
    pts = ctx["scopes"]["整圈"]
    for part in (pr.a, pr.b):
        V = np.asarray(part.mesh.vertices)
        N = np.asarray(part.mesh.vertex_normals)
        tree = cKDTree(V)
        idx = np.unique(tree.query(pts, k=1)[1])
        h = float(np.median(part.mesh.edges_unique_length))
        t = health.thickness_at(V, N, V[idx], N[idx], 4.0, h, tree=tree)
        t = t[np.isfinite(t)]
        if len(t) and np.median(t) < 1.5:
            say(_T('诊断：{part_name} 在接触处本身只有约 {0:.2f} mm 厚（薄片 / 细条），任何平面切分都会把它切断，不适合自动修。建议手动处理：只削另一件一点点（挡住量很小时），或改分件位置。').format(np.median(t), part_name=part.name))
            return
    say(_T('诊断：所有候选切面都不合格（原因见表格）。可以调小最小壁厚 / 切面间隙后重新计算，或手动修。'))


def real_pegs(pr):
    """真正的桩（相对零件很小的凸起 / 孔），不包括“整个零件当成一个大桩”（球嵌在座里、手臂插进袖子）。"""
    out = []
    for r in pr.pegs:
        if r.gender == "套合" or "c_mm" not in r.feats:
            continue
        male = pr.a if r.gender == "凸桩" else pr.b
        if r.diameter < 0.6 * float(np.median(male.mesh.extents)):
            out.append(r)
    return out


def _baseline(pr):
    """原来就有的桩位穿出 / 孔壁过薄（不算到修复头上）。"""
    return {(r.kind, r.feats.get("peg")) for r in pr.regions if r.kind in ("桩位穿出", "孔壁过薄")}


def _verify(p, pr, s, SA, SB, gap, min_wall, base, say):
    A, B = pr.a, pr.b
    sa, sb = p._zone.build(SA, SB, p.offset, gap)
    p.a_new, p.b_new = to_mesh(sa), to_mesh(sb)
    p.vol_a, p.vol_b = (SA.volume(), sa.volume()), (SB.volume(), sb.volume())
    p.checked = True
    probs = p.problems
    # 碎块 / 切穿 / 新增环
    for name, s0, s1 in ((A.name, SA, sa), (B.name, SB, sb)):
        if s1.is_empty() or s1.volume() < 0.05 * s0.volume():
            probs.append(_T('{name} 几乎被切光').format(name=name))
            continue
        n0 = sum(x.volume() > 0.5 for x in s0.decompose())
        n1 = sum(x.volume() > 0.5 for x in s1.decompose())
        if n1 > n0:
            probs.append(_T('{name} 被切成 {n1} 块（原来 {n0} 块）：切穿了').format(name=name, n1=n1, n0=n0))
        if s1.genus() > s0.genus():
            probs.append(_T('{name} 新增 {0} 个环（切出了穿通的洞）').format(s1.genus() - s0.genus(), name=name))
    if probs:
        p.ok = False
        say("   " + _T('；').join(probs))
        return
    # 外形：两件合起来和原来比，多出 / 少了多少（不算切面和侧壁留的间隙）
    z = p._zone
    U0 = (SA + SB) ^ z.zout
    U1 = (sa + sb) ^ z.zout
    slab = _upper(_lower(z.zout, p.normal, p.offset + gap / 2 + 1e-3), p.normal, p.offset - gap / 2 - 1e-3)
    seam = (z.zout - z.zin) + slab
    p.extra = ((U1 - U0) - z.fill).volume()
    fv = z.fill.volume()
    if fv > 0.05:
        p.notes.append(_T('旧接缝的配合缝在切分区内已填实（约 {fv:.1f} mm³），旧接缝口可能留下不到 {z_fill_d:.2f} mm 的小台阶，打磨即可').format(fv=fv, z_fill_d=z.fill_d))
    p.lost = ((U0 - U1) - seam).volume()
    if p.extra > 0.5:
        p.notes.append(_T('接缝处外形多出约 {p_extra:.1f} mm³（填配合缝带出的小凸边，打磨即可）').format(p_extra=p.extra))
    if p.lost > 0.5:
        probs.append(_T('外形少了约 {p_lost:.1f} mm³（切出了新的开口/缺肉）').format(p_lost=p.lost))
    # 装配复验：倒扣 + 桩位穿出 / 孔壁
    na = core.Part(A.name, p.a_new, A.source)
    nb = core.Part(B.name, p.b_new, B.source)
    for q in (na, nb):
        core._prewarm(q.mesh)
        core._side(q.mesh)["closed"] = True
    s2 = core.Settings(**{**s.__dict__, "workers": 1, "do_undercut": True, "do_pegwall": True})
    res, _ = core._check_pair(na, nb, s2)
    p.pair = res
    if res is None:
        p.undercut = _T('分开了（无接触）')
    else:
        uc = [r for r in res.regions if r.kind == "倒扣"]
        if uc:
            p.undercut = _T('仍有倒扣 {0:.2f}mm').format(uc[0].feats['depth'])
            if uc[0].level == "bad":
                probs.append(_T('仍然直线装不进去（挡住约 {0:.2f} mm）').format(uc[0].feats['depth']))
            else:
                p.notes.append(_T('装的时候会轻微卡一下'))
        else:
            d = res.pull
            p.undercut = _T('可直线装入') + (_T('（{0:.2f}, {1:.2f}, {2:.2f}）').format(d[0], d[1], d[2]) if d else "")
        # 不改桩结构：原来的桩切完还得在（倒扣就卡在桩上时，切分可能把整根桩并进对方）
        newc = [np.asarray(q.feats["c_mm"]) for q in res.pegs if "c_mm" in q.feats]
        for r0 in real_pegs(pr):
            c0 = np.asarray(r0.feats["c_mm"])
            if not any(np.linalg.norm(c0 - c1) < max(1.0, 0.5 * r0.diameter) for c1 in newc):
                probs.append(_T('原来的{r0_kind}{r0_index}（直径 {r0_diameter:.1f} mm）切完没有了（被切掉或并进了对方），会改变桩结构').format(r0_kind=_T(r0.kind), r0_index=r0.index, r0_diameter=r0.diameter))
        for r in res.regions:
            if r.kind in ("桩位穿出", "孔壁过薄"):
                if (r.kind, r.feats.get("peg")) in base:
                    p.notes.append(_T('原来就有：{r_verdict}').format(r_verdict=r.verdict))
                elif r.kind == "桩位穿出" or r.level == "bad" or r.feats.get("wall", 9) < min_wall:
                    probs.append(r.verdict)
            elif r.level == "bad" and r.kind in ("其他接近区域", "反向干涉", "贴合面"):
                probs.append(_T('切完后有穿插：{r_verdict}').format(r_verdict=r.verdict))
    # 壁厚：只看切完以后新出现的薄区
    sw = core.Settings(**{**s.__dict__, "min_wall": min_wall, "thin_min_area": 0.5})
    for name, orig, newm, attr in ((A.name, A, p.a_new, "wall_a"), (B.name, B, p.b_new, "wall_b")):
        h = health.check_part(core.Part(name, newm, ""), sw, orig=orig, log=lambda m: None)
        thin = [i for i in h.issues if i.kind == "薄壁" and i.is_new]
        if thin:
            w = min(i.value for i in thin)
            setattr(p, attr, w)
            probs.append(_T('{name} 切完出现 {w:.2f} mm 的薄壁（要求 ≥ {min_wall:.1f}）').format(name=name, w=w, min_wall=min_wall))
    p.ok = not probs
    say("   " + (_T('合格：') + p.undercut if p.ok else _T('不合格：') + _T('；').join(probs)))


# --------------------------------------------------------------------------- #
# 导出
# --------------------------------------------------------------------------- #
def _safe(name):
    return "".join(ch if ch not in '\\/:*?"<>|' else "_" for ch in name)


def export(fix: FixResult, p: Plan, folder, s):
    """写出切好的两件（不覆盖原件）+ 方案对比表。返回写出的文件列表。"""
    os.makedirs(folder, exist_ok=True)
    out = []
    for part, mesh in ((fix.a, p.a_new), (fix.b, p.b_new)):
        ext = ".obj" if part.source.lower().endswith(".obj") else ".stl"
        path = os.path.join(folder, _T('{0}_切分修复_方案{p_no}{ext}').format(_safe(part.name), p_no=p.no, ext=ext))
        if os.path.abspath(path) == os.path.abspath(part.source or ""):
            raise FixError(_T('输出文件和原件同名，已停止（不覆盖原件）'))
        m = trimesh.Trimesh(mesh.vertices / s.unit_scale, mesh.faces, process=False)
        m.export(path)
        out.append(path)
    csv = os.path.join(folder, _T('切分方案对比.csv'))
    write_csv(fix, csv)
    out.append(csv)
    return out


PLAN_HEADERS = [_T('方案'), _T('结论'), _T('法向来源'), _T('法向'), _T('切面位置'), _T('与接缝夹角°'), _T('换边体积mm³'),
                _T('装配复验'), _T('A新薄壁mm'), _T('B新薄壁mm'), _T('问题'), _T('备注')]


def plan_row(p):
    n = p.normal
    return [p.no, p.status, p.source, f"({n[0]:.3f}, {n[1]:.3f}, {n[2]:.3f})", f"{p.offset:.3f}",
            f"{p.tilt:.1f}", f"{p.moved:.1f}", p.undercut,
            "-" if p.wall_a is None else f"{p.wall_a:.2f}", "-" if p.wall_b is None else f"{p.wall_b:.2f}",
            _T('；').join(p.problems), _T('；').join(p.notes)]


def write_csv(fix, path):
    import csv
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow([_T('A = {fix_a_name}（切面上方）').format(fix_a_name=fix.a.name), _T('B = {fix_b_name}（切面下方）').format(fix_b_name=fix.b.name),
                    _T('切面间隙 {fix_gap:.2f} mm').format(fix_gap=fix.gap), _T('最小壁厚 {fix_min_wall:.1f} mm').format(fix_min_wall=fix.min_wall)])
        w.writerow(PLAN_HEADERS)
        for p in fix.plans:
            w.writerow(plan_row(p))
