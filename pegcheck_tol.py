# -*- coding: utf-8 -*-
"""桩位公差调整：把选中桩位的单边间隙调到目标值（缩桩 / 扩孔），然后复验、导出。

做法（和以前手工修 a40chai 时 adjust.py 的思路一致）：
1. 用检测时找到的桩位顶点当“种子”，在要改的零件（桩件或孔件）上取出贴着对方的那圈面。
2. 侧壁：
   · 平整的侧面（方桩的四个面）各自算一个平面，分别量现在的间隙，各自平移到目标间隙——
     顺带把一边紧一边松的方桩摆正；
   · 弧面（圆桩）整圈统一沿法线平移同一个量（目标 − 现在的平均间隙），形状不变。
3. 端部：桩头到孔底的间隙小于“端部间隙”时，桩头缩短（或孔底挖深）补够；够了就不动，不会把桩加长。
4. 顶点位移 = 它周围几个平面平移后的交点（最小二乘）：方桩的棱角保持尖角；
   周围没改的面（桩根的贴合面、孔口外的面）当作“不动的平面”，顶点只沿它滑动，所以桩根、孔口外形不变。
5. 改完用同一套检测复验：新的间隙、端部、偏心，以及有没有新出现的穿插 / 桩位穿出 / 孔壁过薄 / 倒扣 / 翻面。
只动选中桩位附近的面，零件其他地方一个顶点都不动。
"""
from __future__ import annotations
from pegcheck_i18n import _T, startswith

import os
from dataclasses import dataclass, field

import numpy as np
import trimesh
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

import pegcheck_core as core


class TolError(Exception):
    pass


@dataclass
class Side:
    name: str          # “侧面1”“弧面”“桩头”
    area: float
    before: float      # 现在的单边间隙（平均）
    delta: float       # 这一面要让出的量（正 = 间隙变大）


@dataclass
class PegJob:
    region: object                  # 原来的 Region
    male: object                    # 桩所在零件 Part
    female: object                  # 孔所在零件 Part
    target: Part = None             # 要改的零件（male 或 female）
    other: object = None
    sides: list = field(default_factory=list)
    face_delta: dict = field(default_factory=dict, repr=False)   # 面索引 -> 让出量
    after: object = None            # 复验后对应的新 Region
    problems: list = field(default_factory=list)
    notes: list = field(default_factory=list)

    @property
    def label(self):
        r = self.region
        return _T('{r_kind}{r_index}（{r_gender} Ø{r_diameter:.1f}）').format(r_kind=_T(r.kind), r_index=r.index, r_gender=_T(r.gender), r_diameter=r.diameter)


Part = core.Part


@dataclass
class TolResult:
    pr: object
    target_gap: float
    end_gap: float
    mode: str                       # "缩桩" / "扩孔"
    jobs: list
    new_meshes: dict                # 零件名 -> 新网格
    max_move: float = 0.0
    flipped: int = 0
    pair: object = None             # 复验得到的 PairResult
    problems: list = field(default_factory=list)
    notes: list = field(default_factory=list)
    log: list = field(default_factory=list)

    @property
    def ok(self):
        return not self.problems and all(not j.problems for j in self.jobs)


# --------------------------------------------------------------------------- #
def _male_female(pr, r):
    out = r.feats.get("outward")
    if out is None:
        a_male = r.gender == "凸桩"
    else:
        a_male = out > 0
    return (pr.a, pr.b) if a_male else (pr.b, pr.a)


def _sd_faces(Y_local, pts, nrm, search):
    """pts 到 Y 表面的带符号距离（正 = 缝隙）和“是否面对面”"""
    if Y_local.edges_unique_length.max() <= 2.0:
        closest, dist, tri = core._closest_knn(Y_local, pts)
    else:
        closest, dist, tri = trimesh.proximity.closest_point(Y_local, pts)
    n, unrel = core._pseudo_normals(Y_local, tri, closest)
    side = np.einsum("ij,ij->i", pts - closest, n)
    s = np.where((side < 0) & ~unrel, -dist, dist)
    facing = np.einsum("ij,ij->i", nrm, n) < -0.3
    return s, facing & (np.abs(s) < search * 2)


def _planar_groups(faces, normals, cand_mask, n_vert):
    """cand 面里按“相邻且几乎同向”连通分组；返回每个面的组号（非 cand 为 -1）"""
    idx = np.nonzero(cand_mask)[0]
    F = faces[idx]
    e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    fid = np.tile(np.arange(len(idx)), 3)
    es = np.sort(e, 1)
    key = es[:, 0].astype(np.int64) * n_vert + es[:, 1]
    o = np.argsort(key, kind="stable")
    ks = key[o]
    same = np.nonzero(ks[1:] == ks[:-1])[0]
    f0, f1 = fid[o[same]], fid[o[same + 1]]
    nn = normals[idx]
    ok = np.einsum("ij,ij->i", nn[f0], nn[f1]) > 0.9998
    g = coo_matrix((np.ones(ok.sum()), (f0[ok], f1[ok])), shape=(len(idx), len(idx)))
    _, lab = connected_components(g, directed=False)
    out = np.full(len(faces), -1)
    out[idx] = lab
    return out


def _plan_peg(job: PegJob, pr, s, target, end_target, say):
    r = job.region
    X, Y = job.target.mesh, job.other.mesh
    f = r.feats
    axis = np.asarray(f["axis"], float)
    axis /= np.linalg.norm(axis)
    seed = pr.a_mesh.vertices[r.vert_idx]
    reach = max(r.gap_max or 0, r.end_gap or 0, 0) + 0.4
    reach = min(reach, s.search + 0.4)
    # 1. 候选面：离种子点 reach 以内（面中心或任一顶点）
    tri = X.triangles
    lo, hi = seed.min(0) - reach - 0.5, seed.max(0) + reach + 0.5
    box = np.nonzero(np.all(tri.max(1) >= lo, 1) & np.all(tri.min(1) <= hi, 1))[0]
    if not len(box):
        raise TolError(_T('{job_label}：在 {job_target_name} 上找不到对应的面').format(job_label=job.label, job_target_name=job.target.name))
    tree = cKDTree(seed)
    pts = np.concatenate([tri[box].mean(1), tri[box].reshape(-1, 3)])
    d, _ = tree.query(pts, distance_upper_bound=reach)
    d = np.vstack([d[:len(box)], d[len(box):].reshape(-1, 3).T])     # 4 × 面数：中心 + 3 个顶点
    near = box[np.isfinite(d).any(0)]
    if not len(near):
        raise TolError(_T('{job_label}：在 {job_target_name} 上找不到对应的面').format(job_label=job.label, job_target_name=job.target.name))
    sub = X.submesh([near], append=True, repair=False)
    Yl = core.local_mesh(Y, sub, s)
    if Yl is None:
        raise TolError(_T('{job_label}：{job_other_name} 在这里没有配合面').format(job_label=job.label, job_other_name=job.other.name))
    C = X.triangles_center[near]
    N = X.face_normals[near]
    A = X.area_faces[near]
    S, facing = _sd_faces(Yl, C, N, s.search)
    # 2. 分类：侧壁 / 桩头（孔底）
    wall = np.abs(N @ axis) < 0.6
    z = C @ axis
    zp, zm = f["z_plane"], f["zm"]
    sgn = np.sign(zm - zp) or 1.0
    c0 = np.asarray(f["c_mm"], float)
    rel = C - c0
    rho = np.linalg.norm(rel - np.outer(rel @ axis, axis), axis=1)
    tip = ~wall & ((z - zp) * sgn > abs(zm - zp)) & (rho < f["rmax"] * 1.05 + 0.3)
    band_hi = max(r.gap_max or 0, r.gap_mean or 0, 0) + 0.15
    band = wall & facing & (S > -s.search) & (S < band_hi)
    tip_sel = tip & facing & (S < s.search)
    if band.sum() < 3:
        raise TolError(_T('{job_label}：在 {job_target_name} 上没找到贴着对方的侧壁').format(job_label=job.label, job_target_name=job.target.name))
    # 只调“真正配合”的那圈面：和主间隙差太多的面（桩头倒角、孔口倒角等）不动
    g_main = core._wpercentile(S[band], A[band], 50)
    thr = max(0.08, 2.5 * (r.ecc or 0))
    band &= np.abs(S - g_main) < thr
    # 3. 平整侧面分组
    allmask = np.zeros(len(X.faces), bool)
    allmask[near[wall]] = True
    lab_all = _planar_groups(X.faces, X.face_normals, allmask, len(X.vertices))
    lab = lab_all[near]
    delta = np.full(len(near), np.nan)
    curved = band.copy()
    k = 0
    for g in np.unique(lab[band]):
        m = lab == g
        nm = (N[m] * A[m, None]).sum(0)
        nm /= max(np.linalg.norm(nm), 1e-12)
        area = A[m].sum()
        if area < 0.3 or (N[m] @ nm).min() < 0.999:
            continue                    # 不平：当弧面处理
        bm = m & band
        if A[bm].sum() < 0.5 * area:
            continue
        g0 = float(np.average(S[bm], weights=A[bm]))
        k += 1
        delta[m] = target - g0
        curved &= ~m
        job.sides.append(Side(_T('侧面{k}').format(k=k), float(area), g0, target - g0))
    if curved.any():
        g0 = float(np.average(S[curved], weights=A[curved]))
        delta[curved] = target - g0
        job.sides.append(Side(_T('弧面') if k == 0 else _T('其余侧壁'), float(A[curved].sum()), g0, target - g0))
    if tip_sel.any():
        e0 = core._wpercentile(S[tip_sel], A[tip_sel], 10)
        if e0 < end_target:
            delta[tip_sel] = end_target - e0
            job.sides.append(Side(_T('桩头') if job.target is job.male else _T('孔底'), float(A[tip_sel].sum()),
                                  float(e0), end_target - e0))
        else:
            job.notes.append(_T('端部间隙已有 {e0:.2f} mm，不动').format(e0=e0))
    sel = np.isfinite(delta)
    job.face_delta = dict(zip(near[sel].tolist(), delta[sel].tolist()))
    txt = side_summary(job.sides)
    say(_T('   {job_label}：改 {job_target_name}（{0} 个面）  {txt}').format(len(job.face_delta), job_label=job.label, job_target_name=job.target.name, txt=txt))


def side_summary(sides):
    """侧面多（低模圆柱每一条棱面都是平面）时合并成一句"""
    flat = [x for x in sides if startswith(x.name, '侧面')]
    rest = [x for x in sides if not startswith(x.name, '侧面')]
    out = []
    if len(flat) > 6:
        b = [x.before for x in flat]
        d = [x.delta for x in flat]
        out.append(_T('{0} 个平面侧面 原间隙 {1:.3f}~{2:.3f}，让出 {3:+.3f}~{4:+.3f}').format(len(flat), min(b), max(b), min(d), max(d)))
    else:
        out += [_T('{x_name} 原 {x_before:.3f} 让出 {x_delta:+.3f}').format(x_name=x.name, x_before=x.before, x_delta=x.delta) for x in flat]
    out += [_T('{x_name} 原 {x_before:.3f} 让出 {x_delta:+.3f}').format(x_name=x.name, x_before=x.before, x_delta=x.delta) for x in rest]
    return _T('，').join(out)


def _solve_vertices(mesh, face_delta):
    """face_delta: 面 -> 让出量（沿外法线往里收 delta）。返回顶点位移 (n,3) 和改动的面。"""
    V, F = mesh.vertices, mesh.faces
    FN, FA = mesh.face_normals, mesh.area_faces
    adj = np.fromiter(face_delta.keys(), np.int64)
    dv = np.fromiter(face_delta.values(), float)
    vmask = np.zeros(len(V), bool)
    vmask[F[adj].ravel()] = True
    inc = np.nonzero(vmask[F].any(1))[0]          # 所有和这些顶点相连的面（改的 + 不改的）
    b = np.zeros(len(F))
    b[adj] = -dv                                  # 约束：n·D = -delta
    pv = F[inc].ravel()
    pf = np.repeat(inc, 3)
    keep = vmask[pv]
    pv, pf = pv[keep], pf[keep]
    o = np.argsort(pv, kind="stable")
    pv, pf = pv[o], pf[o]
    cuts = np.nonzero(np.diff(pv))[0] + 1
    D = np.zeros_like(V)
    for vs, fs in zip(np.split(pv, cuts), np.split(pf, cuts)):
        v = vs[0]
        ns, bs, ws = FN[fs], b[fs], FA[fs] + 1e-12
        if not np.any(bs):
            continue
        # 同向的面合成一个平面（加权平均）
        groups = []
        for n, bb, w in zip(ns, bs, ws):
            for gr in groups:
                if gr[0] @ n / max(np.linalg.norm(gr[0]), 1e-12) > 0.97:
                    gr[0] += n * w
                    gr[1] += bb * w
                    gr[2] += w
                    break
            else:
                groups.append([n * w, bb * w, w])
        Nm = np.array([g[0] / np.linalg.norm(g[0]) for g in groups])
        bm = np.array([g[1] / g[2] for g in groups])
        M = Nm.T @ Nm                       # 每个平面同样分量（不按面积，免得大平面把小侧面压住）
        x = np.linalg.solve(M + 1e-3 * np.eye(3), Nm.T @ bm)
        lim = 1.5 * np.abs(bm).max()
        if np.linalg.norm(x) > lim:
            # 病态（改的面和不改的面几乎平行）：不求交点，只沿改的面的平均法线平移
            mv = bm != 0
            nn = (Nm[mv] * np.abs(bm[mv])[:, None]).sum(0)
            nn /= max(np.linalg.norm(nn), 1e-12)
            x = nn * float(np.average(bm[mv], weights=np.abs(bm[mv])))
        D[v] = x
    return D, inc


def _drag_ring(mesh, D, adj_faces):
    """被移动的面边上那一圈（桩根 / 孔口的布尔交线，常有 0.01 mm 级的碎三角面）：
    附近没改的顶点跟着滑一点——位移在网格上做调和插值（移动过的点固定、Rf 以外为 0、中间按相邻点平均），
    再投影到各自的切平面：碎面整体平滑地挪，不会被挤翻；外形基本不变。"""
    from scipy.sparse import csr_matrix, diags
    from scipy.sparse.linalg import spsolve
    V, F = mesh.vertices, mesh.faces
    inadj = np.zeros(len(V), bool)
    inadj[F[adj_faces].ravel()] = True
    mv = np.nonzero(np.linalg.norm(D, axis=1) > 1e-12)[0]
    if not len(mv):
        return D
    dmax = float(np.linalg.norm(D[mv], axis=1).max())
    Rf = max(0.3, 5 * dmax)
    lo, hi = V[mv].min(0) - Rf, V[mv].max(0) + Rf
    cand = np.nonzero(np.all((V >= lo) & (V <= hi), 1) & ~inadj)[0]
    if not len(cand):
        return D
    d, _ = cKDTree(V[mv]).query(V[cand], distance_upper_bound=Rf)
    free = cand[np.isfinite(d)]
    if not len(free):
        return D
    isfree = np.zeros(len(V), bool)
    isfree[free] = True
    E = mesh.edges_unique
    E = E[isfree[E[:, 0]] | isfree[E[:, 1]]]
    loc = -np.ones(len(V), np.int64)
    loc[free] = np.arange(len(free))
    # 拉普拉斯：对每个自由点  deg*x - sum(自由邻点 x) = sum(固定邻点 D)
    a, b = E[:, 0], E[:, 1]
    rows, cols = [], []
    rhs = np.zeros((len(free), 3))
    deg = np.zeros(len(free))
    for p, q in ((a, b), (b, a)):
        m = isfree[p]
        lp = loc[p[m]]
        np.add.at(deg, lp, 1)
        qf = isfree[q[m]]
        rows.append(lp[qf])
        cols.append(loc[q[m][qf]])
        np.add.at(rhs, lp[~qf], D[q[m][~qf]])
    rows, cols = np.concatenate(rows), np.concatenate(cols)
    n = len(free)
    L = diags(deg) - csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))
    L = L.tocsc()
    X = np.column_stack([spsolve(L, rhs[:, k]) for k in range(3)])
    X = np.nan_to_num(X)
    nrm = mesh.vertex_normals[free]
    X -= np.einsum("ij,ij->i", X, nrm)[:, None] * nrm
    D = D.copy()
    D[free] = X
    return D


def _collapse_folds(FN0, A0, V, F, zone_v, keep_pos, max_len=0.1, passes=30):
    """改完以后还翻着的细碎三角面（宽度比让出量还窄，ZBrush 布尔交线上常见）：把它最短的边塌成一个点。
    只塌短于 max_len 的边，并检查“连接条件”（两端点的公共邻点正好是两侧那两个点），不会弄出非流形。
    keep_pos：塌边时保留哪个端点的位置（移动量大的那个，保证配合面的位置不变）。返回 (F, 剩下翻着的面数)。"""
    alive = np.ones(len(F), bool)
    F = F.copy()
    zone = np.zeros(len(V), bool)
    zone[zone_v] = True
    fz = np.nonzero(zone[F].any(1))[0]
    left = 0
    for _ in range(passes):
        fz = fz[alive[fz]]
        T = V[F[fz]]
        n1 = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
        ln = np.linalg.norm(n1, axis=1)
        okf = A0[fz] > 1e-12
        bad = fz[okf & ((np.einsum("ij,ij->i", n1, FN0[fz]) < 0.2 * np.maximum(ln, 1e-15)) | (ln < 1e-12))]
        if not len(bad):
            return F[alive], 0, 0
        bv = np.unique(F[bad])
        # u、v 的全部相邻面（不能只看 zone 里的，否则边界点外侧的面改不到，会破洞）
        isb = np.zeros(len(V), bool)
        isb[bv] = True
        ring = np.unique(F[np.nonzero(alive & isb[F].any(1))[0]])
        isr = np.zeros(len(V), bool)
        isr[ring] = True
        vf = {}
        for f in np.nonzero(alive & isr[F].any(1))[0]:
            for v in F[f]:
                if isr[v]:
                    vf.setdefault(int(v), set()).add(int(f))
        touched = set()
        done = 0
        for f in bad:
            if not alive[f]:
                continue
            tri = F[f]
            if touched & set(tri.tolist()):
                continue
            e = [(tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])]
            e.sort(key=lambda uv: np.linalg.norm(V[uv[0]] - V[uv[1]]))
            for u, v in e:
                u, v = int(u), int(v)
                if np.linalg.norm(V[u] - V[v]) > max_len or u not in vf or v not in vf:
                    continue
                shared = vf[u] & vf[v]
                nu = {int(x) for g in vf[u] for x in F[g]} - {u}
                nv = {int(x) for g in vf[v] for x in F[g]} - {v}
                opp = {int(x) for g in shared for x in F[g]} - {u, v}
                if nu & nv != opp or len(shared) != 2:
                    continue          # 连接条件不满足，塌了会出非流形
                from collections import Counter
                ce = Counter(tuple(sorted((int(F[g][i]), int(F[g][(i + 1) % 3]))))
                             for g in vf[u] | vf[v] for i in range(3))
                if any(k != 2 for (p_, q_), k in ce.items() if p_ in (u, v) or q_ in (u, v)):
                    continue          # 端点在开口 / 非流形边上，不动
                if keep_pos[v] > keep_pos[u]:
                    u, v = v, u       # 保留移动量大的端点
                for g in shared:
                    alive[g] = False
                for g in vf[v] - shared:
                    F[g][F[g] == v] = u
                touched |= nu | nv | {u, v}
                done += 1
                break
        if not done:
            break
    T = V[F[fz[alive[fz]]]]
    n1 = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    ln = np.linalg.norm(n1, axis=1)
    f2 = fz[alive[fz]]
    fl = (A0[f2] > 1e-12) & (np.einsum("ij,ij->i", n1, FN0[f2]) < 0.2 * np.maximum(ln, 1e-15))
    # 宽度 = 2×面积 / 最长边；比 0.02 mm 还窄的细条打印体现不出来，只记备注
    T0 = V[F[f2]]
    longest = np.linalg.norm(T0[:, [1, 2, 0]] - T0, axis=2).max(1)
    width = 2 * np.minimum(A0[f2], 1e6) / np.maximum(longest, 1e-12)
    width = np.minimum(width, ln / np.maximum(longest, 1e-12))
    big = int((fl & (width > 0.02)).sum())
    return F[alive], big, int(fl.sum()) - big


def _loops(F_region):
    """一片面的边界环（按面的朝向首尾相接），返回 [顶点序列]"""
    e = np.concatenate([F_region[:, [0, 1]], F_region[:, [1, 2]], F_region[:, [2, 0]]])
    s = {(int(a), int(b)) for a, b in e}
    nxt = {}
    for a, b in s:
        if (b, a) not in s:
            if a in nxt:
                raise TolError(_T('边界有分叉'))
            nxt[a] = b
    loops = []
    while nxt:
        a0, b = nxt.popitem()
        loop = [a0]
        while b != a0:
            loop.append(b)
            b = nxt.pop(b)
        loops.append(loop)
    return loops


def _fix_folds(old: trimesh.Trimesh, V, F, inc, moved_faces):
    """顶点沿平面滑动后，平面上又细又长的三角形（ZBrush 布尔孔口常见的扇形面）可能被挤翻。
    把翻掉的面所在的那片“没改的共面区域”按新的边界重新三角化（约束 Delaunay）。
    返回新的面数组和仍然翻着的面数。"""
    import shapely
    from shapely.geometry import Polygon
    FN0 = old.face_normals

    A0 = old.area_faces

    def flipped(Fc, idx):
        t = V[Fc[idx]]
        n1 = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
        ln = np.linalg.norm(n1, axis=1)
        okf = A0[idx] > 1e-9 if len(idx) and idx.max() < len(A0) else np.ones(len(idx), bool)
        return okf & ((np.einsum("ij,ij->i", n1, FN0[idx]) < 0.2 * np.maximum(ln, 1e-15)) | (ln < 1e-12))

    bad = inc[flipped(F, inc)]
    if not len(bad):
        return F, 0, FN0.copy(), A0.copy()
    moved = np.zeros(len(F), bool)
    moved[moved_faces] = True
    # 全局边使用次数：区域里只要有边不是正好两个面共用（原件的重叠面 / 非流形），这片就不重三角化
    nv = len(V)
    es = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), 1)
    keys = es[:, 0].astype(np.int64) * nv + es[:, 1]
    ukeys, ucnt = np.unique(keys, return_counts=True)

    def manifold(faces):
        e = np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), 1)
        k = e[:, 0].astype(np.int64) * nv + e[:, 1]
        return bool(np.all(ucnt[np.searchsorted(ukeys, k)] == 2))
    keep = np.ones(len(F), bool)
    new_faces, new_n = [], []
    done = np.zeros(len(F), bool)
    adj = old.face_adjacency
    nb = [[] for _ in range(len(F))]
    for a, b in adj:
        nb[a].append(b)
        nb[b].append(a)
    left = 0
    for f0 in bad:
        if done[f0]:
            continue
        if moved[f0]:
            left += 1
            continue
        n = FN0[f0]
        d0 = float(old.vertices[F[f0][0]] @ n)
        # 共面、没改的相连面
        reg, stack = {int(f0)}, [int(f0)]
        while stack:
            f = stack.pop()
            for g in nb[f]:
                if g in reg or moved[g] or done[g] or FN0[g] @ n < 0.99999:
                    continue
                if abs(old.vertices[F[g]] @ n - d0).max() > 1e-4:
                    continue
                reg.add(g)
                stack.append(g)
        reg = np.fromiter(reg, np.int64)
        done[reg] = True
        try:
            if not manifold(F[reg]):
                raise TolError(_T('区域里有非流形边'))
            loops = _loops(F[reg])
            u = np.cross(n, [1.0, 0, 0] if abs(n[0]) < 0.9 else [0, 1.0, 0])
            u /= np.linalg.norm(u)
            w = np.cross(n, u)
            rings = [np.stack([V[lp] @ u, V[lp] @ w], 1) for lp in loops]
            area = [Polygon(r).area for r in rings]
            o = int(np.argmax(np.abs(area)))
            poly = Polygon(rings[o], [r for i, r in enumerate(rings) if i != o])
            if not poly.is_valid:
                raise TolError(_T('新边界自相交'))
            tris = shapely.constrained_delaunay_triangles(poly)
            lut = {}
            for lp, r in zip(loops, rings):
                for vi, (x, y) in zip(lp, r):
                    lut[(float(x), float(y))] = vi
            out = []
            for g in tris.geoms:
                cs = list(g.exterior.coords)[:3]
                t = [lut[(float(x), float(y))] for x, y in cs]
                p = V[t]
                if np.cross(p[1] - p[0], p[2] - p[0]) @ n < 0:
                    t = [t[0], t[2], t[1]]
                out.append(t)
            nbv = sum(len(lp) for lp in loops)
            if len(out) != nbv + 2 * (len(loops) - 1) - 2:
                raise TolError(_T('三角化数量不对'))
            if len({v for lp in loops for v in lp}) != nbv:
                raise TolError(_T('边界上有重复点'))
            # 新三角形的边界必须和原来那片的边界完全一样，内部边各用两次
            from collections import Counter
            ce = Counter(tuple(sorted((int(x[i]), int(x[(i + 1) % 3])))) for x in out for i in range(3))
            bnd = {tuple(sorted((lp[i], lp[(i + 1) % len(lp)]))) for lp in loops for i in range(len(lp))}
            if {e for e, k in ce.items() if k == 1} != bnd or any(k > 2 for k in ce.values()):
                raise TolError(_T('新三角面和原边界对不上'))
            # 边界边的方向也要和原来一致（否则新三角形落在边界另一侧、朝向反了，内外判断会错）
            dir_old = {(int(x[i]), int(x[(i + 1) % 3])) for x in F[reg] for i in range(3)}
            dir_new = {(int(x[i]), int(x[(i + 1) % 3])) for x in out for i in range(3)}
            if any((a_, b_) in dir_old and (a_, b_) not in dir_new for a_, b_ in
                   [(p_, q_) for p_, q_ in dir_old if tuple(sorted((p_, q_))) in bnd]):
                raise TolError(_T('新三角面朝向和原来不一致'))
            # 新连的内部边不能是网格里（区域外）已经有的边，否则那条边会被三个面共用
            inner_e = [e for e, k in ce.items() if k == 2]
            if inner_e:
                ie = np.array(inner_e, np.int64)
                k = ie[:, 0] * nv + ie[:, 1]
                pos = np.minimum(np.searchsorted(ukeys, k), len(ukeys) - 1)
                old_inner = {tuple(sorted((int(x[i]), int(x[(i + 1) % 3])))) for x in F[reg] for i in range(3)} - bnd
                if any(ukeys[p_] == kk and tuple(e) not in old_inner for p_, kk, e in zip(pos, k, inner_e)):
                    raise TolError(_T('新连的边和区域外已有的边重复'))
            # 区域内部的点（重三角化后会丢掉）不能还被区域外的面用着（原件的非流形点）
            inner = np.setdiff1d(np.unique(F[reg]), np.fromiter({v for lp in loops for v in lp}, np.int64))
            if len(inner):
                isin_reg = np.zeros(len(F), bool)
                isin_reg[reg] = True
                isi = np.zeros(len(V), bool)
                isi[inner] = True
                if (isi[F].any(1) & ~isin_reg).any():
                    raise TolError(_T('区域内部有点连着外面的面'))
        except (TolError, KeyError, ValueError, Exception):
            left += int(flipped(F, reg).sum())
            continue
        keep[reg] = False
        new_faces.append(np.asarray(out, np.int64))
        new_n.append(np.repeat(n[None], len(out), 0))
    FN, AR = FN0, A0
    if new_faces:
        F = np.vstack([F[keep]] + new_faces)
        FN = np.vstack([FN0[keep]] + new_n)
        AR = np.concatenate([A0[keep], np.ones(sum(len(x) for x in new_faces))])
    return F, left, FN, AR


def _close(c0, c1, tol):
    return c0 is not None and c1 is not None and np.linalg.norm(np.asarray(c0) - np.asarray(c1)) < tol


def adjust(pr, regions, s, target=None, end_target=None, mode="缩桩", log=print):
    """regions：要调的桩位（Region 列表，都属于 pr）。返回 TolResult（还没导出）。"""
    if target is None:
        target = (s.tol_min + s.tol_max) / 2
    if end_target is None:
        end_target = max(target, s.tol_max)
    res = TolResult(pr, target, end_target, mode, [], {})

    def say(m):
        res.log.append(m)
        log(m)
    if not regions:
        raise TolError(_T('没有选中要调整的桩位'))
    say(_T('目标单边间隙 {target:.3f} mm，端部间隙至少 {end_target:.3f} mm，做法：{mode}').format(target=target, end_target=end_target, mode=_T(mode)))
    for r in regions:
        if r.kind != "桩位" or "axis" not in r.feats:
            raise TolError(_T('{r_kind}{r_index} 不是桩位，不能调公差').format(r_kind=_T(r.kind), r_index=r.index))
        male, female = _male_female(pr, r)
        job = PegJob(r, male, female)
        job.target, job.other = (male, female) if mode == "缩桩" else (female, male)
        res.jobs.append(job)
        try:
            _plan_peg(job, pr, s, target, end_target, say)
        except TolError as e:
            job.problems.append(str(e))
            say("   " + str(e))
    # 每个零件合并所有桩位的位移
    by_part = {}
    for j in res.jobs:
        if j.face_delta:
            by_part.setdefault(id(j.target), [j.target, {}])[1].update(j.face_delta)
    if not by_part:
        raise TolError(_T('没有可以调整的面：') + _T('；').join(p for j in res.jobs for p in j.problems))
    new_parts = {}
    for part, fd in by_part.values():
        D, inc = _solve_vertices(part.mesh, fd)
        adj_faces = np.fromiter(fd.keys(), np.int64)
        if os.environ.get("PEGCHECK_TOL_DRAG", "0") == "1":
            D = _drag_ring(part.mesh, D, adj_faces)
        vm = np.linalg.norm(D, axis=1) > 1e-12
        inc = np.nonzero(vm[part.mesh.faces].any(1))[0]
        Vn = part.mesh.vertices + D
        F2, flip, FN2, A2 = _fix_folds(part.mesh, Vn, part.mesh.faces.copy(), inc, adj_faces)
        n_collapse = tiny = 0
        if flip:
            F3, flip, tiny = _collapse_folds(FN2, A2, Vn, F2, np.nonzero(vm)[0], np.linalg.norm(D, axis=1))
            n_collapse = len(F2) - len(F3)
            F2 = F3
        retri = len(F2) != len(part.mesh.faces) or not np.array_equal(F2, part.mesh.faces)
        newm = trimesh.Trimesh(Vn, F2, process=False)
        if retri:
            newm.remove_unreferenced_vertices()
        res.flipped += flip
        mv = float(np.linalg.norm(D, axis=1).max())
        res.max_move = max(res.max_move, mv)
        say(_T('   {part_name}：移动 {0} 个顶点，最大 {mv:.3f} mm').format(int((np.linalg.norm(D, axis=1) > 1e-9).sum()), part_name=part.name, mv=mv)
            + (_T('，孔口/桩根平面上的细长三角面已重新三角化') if retri else "")
            + (_T('，{flip} 个面翻转/挤扁').format(flip=flip) if flip else ""))
        def _bad_edges(faces):
            es = np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), 1)
            _, cnt = np.unique(es, axis=0, return_counts=True)
            return int((cnt != 2).sum())
        def _dup_dir(faces):
            e = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
            _, cnt = np.unique(e[:, 0].astype(np.int64) * len(Vn) + e[:, 1], return_counts=True)
            return int((cnt > 1).sum())
        e0, e1 = _bad_edges(part.mesh.faces), _bad_edges(F2)
        if e1 > e0:
            res.problems.append(_T('{part_name} 改完多了 {0} 条开口/非流形边（网格破了），请不要直接使用').format(e1 - e0, part_name=part.name))
        w0, w1 = _dup_dir(part.mesh.faces), _dup_dir(F2)
        if w1 > w0:
            res.problems.append(_T('{part_name} 改完有 {0} 处面朝向不一致，请不要直接使用').format(w1 - w0, part_name=part.name))
        if tiny:
            res.notes.append(_T('{part_name} 交线上还有 {tiny} 个宽度不到 0.02 mm 的细条三角面朝向反了，打印看不出来').format(part_name=part.name, tiny=tiny))
        if n_collapse:
            say(_T('   {part_name}：交线上 {n_collapse} 个比让出量还窄的碎三角面已塌掉（外形变化 < 0.1 mm）').format(part_name=part.name, n_collapse=n_collapse))
        if retri:
            res.notes.append(_T('{part_name} 孔口/桩根平面上的细长三角面被重新三角化（形状不变，面数有变化）').format(part_name=part.name))
        if flip:
            res.problems.append(_T('{part_name} 有 {flip} 个面被挤翻（桩太细或让出量太大），请检查').format(part_name=part.name, flip=flip))
        res.new_meshes[part.name] = newm
        new_parts[part.name] = core.Part(part.name, newm, part.source)
    _verify(res, s, new_parts, say)
    return res


def _verify(res, s, new_parts, say):
    pr = res.pr
    na = new_parts.get(pr.a.name, pr.a)
    nb = new_parts.get(pr.b.name, pr.b)
    for q in (na, nb):
        core._prewarm(q.mesh)
        core._side(q.mesh)["closed"] = core._side(pr.a.mesh if q.name == pr.a.name else pr.b.mesh).get("closed", True)
    s2 = core.Settings(**{**s.__dict__, "workers": 1})
    say(_T('复验中…'))
    new, logs = core._check_pair(na, nb, s2)
    res.pair = new
    if new is None:
        res.problems.append(_T('改完以后两件没有配合区域了（检测不到），请检查'))
        return
    for j in res.jobs:
        r = j.region
        tol = max(1.0, 0.5 * (r.diameter or 2))
        hit = [q for q in new.pegs if _close(q.feats.get("c_mm"), r.feats.get("c_mm"), tol)]
        if not hit:
            if not j.problems:
                j.problems.append(_T('复验时没认出这个桩位，请在主界面重新检测确认'))
            continue
        q = min(hit, key=lambda q: np.linalg.norm(np.asarray(q.feats["c_mm"]) - np.asarray(r.feats["c_mm"])))
        j.after = q
        if j.problems:
            continue
        if q.level == "bad":
            j.problems.append(_T('复验仍不合格：{q_verdict}').format(q_verdict=q.verdict))
        elif q.level == "warn":
            j.notes.append(_T('复验：{q_verdict}').format(q_verdict=q.verdict))
        say(_T('   {j_label}：单边 {0} → {1} mm（最小 {2} → {3}），端部 {4} → {5}，{q_verdict}').format(core._fmt(r.gap_mean), core._fmt(q.gap_mean), core._fmt(r.gap_min), core._fmt(q.gap_min), core._fmt(r.end_gap), core._fmt(q.end_gap), j_label=j.label, q_verdict=q.verdict))
    # 新出现的问题（原来就有的只记备注）
    old = [x for x in pr.regions if x.kind != "桩位" and x.level in ("bad", "warn")]
    for x in new.regions:
        if x.kind == "桩位" or x.level not in ("bad", "warn"):
            continue
        same = [o for o in old if o.kind == x.kind and (_close(o.center, x.center, 3.0) or x.kind == "倒扣")]
        if same:
            res.notes.append(_T('原来就有：{x_kind} {x_verdict}').format(x_kind=_T(x.kind), x_verdict=x.verdict))
        elif x.level == "bad" or x.kind in ("桩位穿出", "孔壁过薄"):
            res.problems.append(_T('新出现：{x_kind} {x_verdict}').format(x_kind=_T(x.kind), x_verdict=x.verdict))
        else:
            res.notes.append(_T('新出现（轻微）：{x_kind} {x_verdict}').format(x_kind=_T(x.kind), x_verdict=x.verdict))
    say(_T('复验：') + (_T('合格') if res.ok else _T('；').join(res.problems + [p for j in res.jobs for p in j.problems])))


# --------------------------------------------------------------------------- #
def _safe(name):
    return "".join(ch if ch not in '\\/:*?"<>|' else "_" for ch in name)


def export(res: TolResult, folder, s):
    """写出改过的零件（不覆盖原件）+ 修改说明。返回写出的文件列表。"""
    os.makedirs(folder, exist_ok=True)
    out = []
    parts = {res.pr.a.name: res.pr.a, res.pr.b.name: res.pr.b}
    for name, mesh in res.new_meshes.items():
        part = parts[name]
        ext = ".obj" if (part.source or "").lower().endswith(".obj") else ".stl"
        path = os.path.join(folder, _T('{0}_公差调整{ext}').format(_safe(name), ext=ext))
        if os.path.abspath(path) == os.path.abspath(part.source or ""):
            raise TolError(_T('输出文件和原件同名，已停止（不覆盖原件）'))
        trimesh.Trimesh(mesh.vertices / s.unit_scale, mesh.faces, process=False).export(path)
        out.append(path)
    txt = os.path.join(folder, _T('公差调整说明.txt'))
    with open(txt, "w", encoding="utf-8") as f:
        f.write(report_text(res))
    out.append(txt)
    return out


def report_text(res: TolResult):
    L = [_T('零件对：{res_pr_a_name} ↔ {res_pr_b_name}').format(res_pr_a_name=res.pr.a.name, res_pr_b_name=res.pr.b.name),
         _T('做法：{res_mode}；目标单边间隙 {res_target_gap:.3f} mm；端部间隙至少 {res_end_gap:.3f} mm').format(res_mode=_T(res.mode), res_target_gap=res.target_gap, res_end_gap=res.end_gap),
         _T('结论：{0}；最大顶点移动 {res_max_move:.3f} mm').format(_T('复验合格') if res.ok else _T('复验有问题'), res_max_move=res.max_move), ""]
    for j in res.jobs:
        r, q = j.region, j.after
        L.append(_T('{j_label}  改的零件：{0}').format(j.target.name if j.target else '-', j_label=j.label))
        if sum(startswith(x.name, '侧面') for x in j.sides) > 6:
            L.append("    " + side_summary(j.sides))
        else:
            for x in j.sides:
                L.append(_T('    {x_name}：原间隙 {x_before:.3f} mm，让出 {x_delta:+.3f} mm（面积 {x_area:.1f} mm²）').format(x_name=x.name, x_before=x.before, x_delta=x.delta, x_area=x.area))
        if q is not None:
            L.append(_T('    复验：单边 平均 {0} / 最小 {1} / 最大 {2}，端部 {3}，偏心 {4}，{q_verdict}').format(core._fmt(q.gap_mean), core._fmt(q.gap_min), core._fmt(q.gap_max), core._fmt(q.end_gap), core._fmt(q.ecc), q_verdict=q.verdict))
        for p in j.problems:
            L.append(_T('    问题：') + p)
        for p in j.notes:
            L.append(_T('    备注：') + p)
    if res.problems or res.notes:
        L.append("")
    L += [_T('问题：') + p for p in res.problems]
    L += [_T('备注：') + p for p in res.notes]
    L += ["", _T('只改了选中桩位附近的面，零件其他地方的顶点没有动；导出的是三角面，没有多边形组和颜色。')]
    return "\n".join(L) + "\n"
