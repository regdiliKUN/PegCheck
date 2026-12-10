# -*- coding: utf-8 -*-
"""桩位穿模 / 孔壁过薄检查（每个零件对、每个桩位都跑）

装配位置下：
- 桩（凸件）表面上，插进孔里那一段的每个点，沿自身外法线发射线：
  · 在“间隙 + 余量”以内碰到被装配件（孔壁） = 被包住，正常；
  · 碰不到 / 很远才碰到 = 这一块桩从被装配件外面看得见（弧面、斜面上桩头/桩角穿出）→ “桩位穿出”。
- 被包住的点，射线继续穿过孔壁到被装配件外表面，两次交点之差 = 孔壁厚度；
  低于阈值（默认 1.5 mm）→ “孔壁过薄”（翻硅胶模时容易变成破孔）。
全部按真实三角形求交（不看包围盒、不只看轴向），所以弧面、斜面都按实际表面算。
射线方向按点的法线归到 400 个均布方向里（误差 < 6°），每个方向一次批量求交。
"""
from __future__ import annotations
from pegcheck_i18n import _T

import numpy as np
import trimesh
from scipy.spatial import cKDTree

import pegcheck_undercut as uc

N_DIRS = 400
COVER = 2.0          # 沿法线多远以内碰到孔壁算“被包住”（mm）
SUB_EDGE = 0.25      # 桩表面采样密度（mm）


def _local_frame(axis):
    t = np.array([1.0, 0, 0]) if abs(axis[0]) < 0.9 else np.array([0, 1.0, 0])
    u = np.cross(axis, t)
    u /= np.linalg.norm(u)
    return u, np.cross(axis, u)


def _crop_dense(mesh, keep_fn, edge=SUB_EDGE, max_faces=600_000):
    """取 mesh 上满足 keep_fn(三角形顶点) 的面，加密到 edge mm（低模硬表面桩也采得到）。"""
    tri = mesh.triangles
    keep = np.nonzero(keep_fn(tri))[0]
    if not len(keep):
        return None
    sub = mesh.submesh([keep], append=True, repair=False)
    longest = np.linalg.norm(sub.triangles[:, [1, 2, 0]] - sub.triangles, axis=2).max(axis=1)
    while np.sum(np.maximum(1.0, np.ceil(longest / edge)) ** 2) > max_faces and edge < 2:
        edge *= 1.4
    try:
        v, f = trimesh.remesh.subdivide_to_size(sub.vertices, sub.faces, max_edge=edge, max_iter=14)
        return trimesh.Trimesh(v, f, process=True)
    except ValueError:
        return trimesh.Trimesh(sub.vertices, sub.faces, process=True)


def _cast(pts, dirs, tri, fn):
    """每个点沿自己的方向（已归到均布方向）求 第一次进入对方实体的距离 t_in、随后离开的距离 t_out。"""
    sph = uc._sphere(N_DIRS)
    k = np.argmax(dirs @ sph.T, axis=1)
    t_in = np.full(len(pts), np.inf)
    t_out = np.full(len(pts), np.inf)
    back = 0.3                                   # 起点往桩里退一点：零间隙、轻微穿插也能测到孔壁
    # GPU：所有点各自的方向一次算完（CPU 版要按 400 个方向分组，每组重新分格）
    o = pts - sph[k] * back
    ti = uc.gpu.ray_t(o, sph[k], tri, fn)
    if ti is not None:
        ok = np.isfinite(ti)
        to = np.full(len(pts), np.inf)
        if ok.any():
            r = uc.gpu.ray_t(o[ok], sph[k][ok], tri, fn, exits=True, after=ti[ok])
            if r is not None:
                to[ok] = r
            else:
                ti = None
        if ti is not None:
            return ti - back, to - back, sph[k]
    for g in np.unique(k):
        sel = np.nonzero(k == g)[0]
        d = sph[g]
        o = pts[sel] - d * back
        ti = uc._ray_t(o, d, tri, fn)
        ok = np.isfinite(ti)
        to = np.full(len(sel), np.inf)
        if ok.any():
            to[ok] = uc._ray_t(o[ok], d, tri, fn, exits=True, after=ti[ok])
        t_in[sel] = ti - back
        t_out[sel] = to - back
    return t_in, t_out, sph[k]


def _mouth_level(host_local, c3, axis, R, z_plane):
    """孔口所在的轴向位置：被装配件上、孔口一圈附近、法线大致沿轴向的面（贴合面）的中位高度。"""
    if host_local is None or not len(host_local.vertices):
        return z_plane
    P = host_local.vertices - c3
    z = P @ axis
    rad = np.linalg.norm(P - np.outer(z, axis), axis=1)
    cap = np.abs(host_local.vertex_normals @ axis) > 0.8
    m = cap & (rad > R) & (rad < R + 2.0)
    if m.sum() < 5:
        return z_plane
    return float(np.percentile(z[m], 90))       # 斜的 / 弯的贴合面取靠里的一侧，接缝附近不误报


def _clusters(P, radius):
    if not len(P):
        return np.zeros(0, int)
    from pegcheck_health import _clusters as cl
    return cl(P, radius)


def check_pair(pr, s, core):
    """对 pr 的每个桩位做穿出 / 孔壁厚度检查，往 pr.regions 里追加结果。返回日志行列表。"""
    logs = []
    new = []
    thr = s.peg_min_wall
    for r in list(pr.regions):
        if r.kind != "桩位" or r.gender not in ("凸桩", "孔") or "axis" not in r.feats:
            continue
        f = r.feats
        axis = np.asarray(f["axis"], float)
        c3 = np.asarray(f["c_mm"], float)
        R = float(f["rmax"]) + s.tol_max + 0.3
        a_is_male = r.gender == "凸桩"
        male, host = (pr.a, pr.b) if a_is_male else (pr.b, pr.a)
        if r.diameter >= 0.6 * float(np.median(male.mesh.extents)):
            continue        # 整个零件被当成一个大“桩”（球嵌在座里等），不是人工打的桩
        host_local = pr.b_mesh if a_is_male else pr.a_mesh
        # 轴向：往孔里（桩头方向）为正。桩从公件伸向被装配件：按两件重心的方向定；
        # 两件重心几乎在一条垂直于轴的线上时，退回用“侧壁中点在贴合面哪一侧”判断
        dc = float((host.mesh.centroid - male.mesh.centroid) @ axis)
        if abs(dc) > 0.5:
            sgn = 1.0 if dc > 0 else -1.0
        else:
            sgn = 1.0 if f["zm"] >= f["z_plane"] else -1.0
        ax = axis * sgn
        zp = (f["z_plane"] - float(c3 @ axis)) * sgn
        mouth = _mouth_level(host_local, c3, ax, R, zp)
        far = (max(f["z0"], f["z1"]) if sgn > 0 else -min(f["z0"], f["z1"])) - float(c3 @ axis) * sgn
        lo = mouth + max(0.3, 2 * s.tol_max)
        hi = far + float(f["rmax"]) + s.search + 1.0

        def keep(tri):
            P = tri - c3
            z = P @ ax
            rad = np.linalg.norm(P - z[..., None] * ax, axis=2)
            return ((rad.min(1) < R + 1.0) & (z.max(1) > lo - 1.0) & (z.min(1) < hi + 1.0))

        # 贯穿（手臂穿过袖子、脖子穿过领口）不是桩：桩在孔的另一头很快就到头了，
        # 而贯穿的身体在“孔底”再往外很远处仍然有东西。这种不做穿出 / 孔壁检查。
        w0 = far + max(3 * R, 8.0)
        Tm = male.mesh.triangles - c3
        zt = Tm @ ax
        rt = np.linalg.norm(Tm - zt[..., None] * ax, axis=2)
        if np.any((rt.min(1) < 0.8 * R) & (zt.max(1) > w0) & (zt.min(1) < w0 + 3.0)):
            logs.append(_T('   {r_kind}{r_index}：{male_name} 贯穿 {host_name}（不是桩），不做穿出/孔壁检查').format(r_kind=_T(r.kind), r_index=r.index, male_name=male.name, host_name=host.name))
            continue

        peg = _crop_dense(male.mesh, keep)
        if peg is None:
            continue
        P = peg.vertices - c3
        z = P @ ax
        rad = np.linalg.norm(P - np.outer(z, ax), axis=1)
        sel = np.nonzero((rad < R) & (z > lo) & (z < hi))[0]
        if len(sel) < 10:
            continue
        pts = peg.vertices[sel]
        nrm = peg.vertex_normals[sel]
        area = core._vertex_area(peg)[sel]
        why = _not_prismatic(pts, nrm, c3, ax, float(f["rmax"]))
        if why:
            logs.append(_T('   {r_kind}{r_index}：{male_name} 这一段{why}，不像人工打的桩，不做穿出/孔壁检查').format(r_kind=_T(r.kind), r_index=r.index, male_name=male.name, why=why))
            continue
        # 被装配件的三角形：只取这一段附近
        bmin, bmax = pts.min(0) - (COVER + thr + 3), pts.max(0) + (COVER + thr + 3)
        T = host.mesh.triangles
        tk = np.all(T.max(1) >= bmin, axis=1) & np.all(T.min(1) <= bmax, axis=1)
        if not tk.any():
            continue
        tri, fn = T[tk], host.mesh.face_normals[tk]
        t_in, t_out, dirs = _cast(pts, nrm, tri, fn)
        # 朝孔口方向的面（桩头台阶等）沿法线看出去是顺着缝看到孔口外面，不算穿出
        exposed = ~(t_in <= COVER) & (nrm @ ax > -0.3)
        # ---- 穿出
        name = f"{_T(r.kind)}{r.index}"
        if exposed.any() and area[exposed].sum() >= s.peg_expose_area:
            ep = pts[exposed]
            dist = core._closest_knn(host.mesh if len(host.mesh.faces) < 3_000_000 else core._light_mesh(host.mesh),
                                     ep)[1]
            lab = _clusters(ep, 1.0)
            big = np.bincount(lab, weights=area[exposed]).argmax()
            m = lab == big
            out = float(np.nanmax(dist[m])) if m.any() else 0.0
            ea = float(area[exposed][m].sum())
            cen = ep[m].mean(0)
            verdict = (_T('{male_name} 的桩从 {host_name} 外表面穿出：露出约 {ea:.1f} mm²，最远伸出表面约 {out:.2f} mm').format(male_name=male.name, host_name=host.name, ea=ea, out=out))
            level = "bad"
            # 被装配件在露出处再往外就没有了（袖口、领口这种开口的套筒），而且伸出很长：
            # 是身体从开口穿出来（手从袖口伸出等），不是打歪的桩。弧面上穿出的桩，被装配件在更深处还有材料。
            ze = float(np.min((ep[m] - c3) @ ax))
            Th = host.mesh.triangles - c3
            zh = Th @ ax
            rh = np.linalg.norm(Th - zh[..., None] * ax, axis=2)
            beyond = np.any((zh.max(1) > ze + 0.5) & (rh.min(1) < R + 4.0))
            if not beyond and out > max(1.5 * float(f["rmax"]), 3.0):
                level = "info"
                verdict = (_T('{male_name} 从 {host_name} 的开口另一头伸出约 {out:.1f} mm（{host_name} 在那边已经到头），像是身体穿过去（手从袖口伸出等），不按桩处理，仅供参考').format(male_name=male.name, host_name=host.name, out=out))
            new.append(core.Region(kind="桩位穿出", index=0, area=ea, gap_min=-out, verdict=verdict, level=level,
                                   center=tuple(cen / s.unit_scale),
                                   vert_idx=_near_idx(pr.a_mesh, ep[m]),
                                   feats=dict(peg=name, male=male.name, host=host.name, out=out,
                                              pts=ep[m], axis=tuple(ax), view=tuple(nrm[exposed][m].mean(0)))))
        # ---- 孔壁厚度：法线方向 + 周围一圈斜 35° 的方向取最薄（桩角、孔角处更接近真实最薄）。
        # 斜射线不往孔口方向走；出口紧贴公件（被盖住的贴合面，不是外表面）的不算。
        cov = np.isfinite(t_in) & ~exposed & np.isfinite(t_out)
        wall = np.full(len(pts), np.inf)
        idx = np.nonzero(cov)[0]
        cover = _CoverTest(male.mesh, pts, thr, s.tol_max + 0.3, core)
        if len(idx):
            n0 = nrm[idx]
            dlist = [n0]
            tu = np.cross(n0, np.where(np.abs(n0[:, :1]) < 0.9, [[1.0, 0, 0]], [[0, 1.0, 0]]))
            tu /= np.maximum(np.linalg.norm(tu, axis=1, keepdims=True), 1e-12)
            tv = np.cross(n0, tu)
            for a_ in np.radians(np.arange(0, 360, 60)):
                dlist.append(np.cos(np.radians(35)) * n0 + np.sin(np.radians(35)) * (np.cos(a_) * tu + np.sin(a_) * tv))
            for j, dd in enumerate(dlist):
                if j == 0:
                    ti2, to2, dq = t_in[idx], t_out[idx], dirs[idx]
                else:
                    ti2, to2, dq = _cast(pts[idx], dd, tri, fn)
                    ti2 = np.where(dd @ ax >= -0.05, ti2, np.inf)
                ok = np.isfinite(ti2) & np.isfinite(to2) & (ti2 <= COVER)
                w2 = np.full(len(idx), np.inf)
                w2[ok] = to2[ok] - ti2[ok]
                chk = np.nonzero(w2 < thr)[0]
                if len(chk):
                    covered = cover(pts[idx][chk] + dq[chk] * to2[chk, None])
                    w2[chk[covered]] = np.inf
                wall[idx] = np.minimum(wall[idx], w2)
        thin = cov & (wall < thr)
        if thin.any() and area[thin].sum() >= s.peg_thin_area:
            hp = pts[thin] + dirs[thin] * t_in[thin, None]          # 孔壁上的位置
            lab = _clusters(hp, 1.0)
            big = np.bincount(lab, weights=area[thin]).argmax()
            m = lab == big
            wmin = float(wall[thin][m].min())
            ta = float(area[thin][m].sum())
            k = np.argmin(wall[thin][m])
            worst = hp[m][k]
            level = "bad" if wmin < 0.6 * thr else "warn"
            verdict = (_T('{host_name} 的孔壁过薄：最薄约 {wmin:.2f} mm（要求 ≥ {thr:.1f}），薄区约 {ta:.1f} mm²').format(host_name=host.name, wmin=wmin, thr=thr, ta=ta))
            new.append(core.Region(kind="孔壁过薄", index=0, area=ta, gap_min=wmin, verdict=verdict, level=level,
                                   center=tuple(worst / s.unit_scale),
                                   vert_idx=_near_idx(pr.a_mesh, hp[m]),
                                   feats=dict(peg=name, male=male.name, host=host.name, wall=wmin,
                                              pts=hp[m], worst=worst, axis=tuple(ax),
                                              view=tuple(-dirs[thin][m][k]))))
        wfin = wall[np.isfinite(wall)]
        logs.append(_T('   {name}：桩表面 {0} 点，露出 {1:.2f} mm²，孔壁最薄 {2:.2f} mm').format(len(pts), area[exposed].sum(), wfin.min() if len(wfin) else float('nan'), name=name))
    # 同一根桩被识别成两个桩位时（桩颈 / 桩头），结果会重复：同类、位置相近的只留一个
    uniq = []
    for x in new:
        if any(y.kind == x.kind and np.linalg.norm(np.subtract(y.center, x.center)) * s.unit_scale < 1.0
               for y in uniq):
            continue
        uniq.append(x)
    new = uniq
    cnt = {}
    for x in new:
        cnt[x.kind] = cnt.get(x.kind, 0) + 1
        x.index = cnt[x.kind]
    pr.regions.extend(new)
    return logs


def _not_prismatic(pts, nrm, c3, ax, rmax):
    """人工打的桩（圆桩 / 方桩 / 扁方桩）沿轴向截面不变；头顶被头发包住、手从袖口伸出这类“身体”不是。
    侧面点按轴向分几段，比较每段到轴的距离（中位数 / 90% 分位）；变化大就不是桩。返回原因或空串。"""
    P = pts - c3
    z = P @ ax
    rad = np.linalg.norm(P - np.outer(z, ax), axis=1)
    side = np.abs(nrm @ ax) < 0.35
    if side.sum() < 30:
        return _T('几乎没有侧壁')
    zs, rs = z[side], rad[side]
    if np.ptp(zs) < 1.0:
        return ""
    edges = np.quantile(zs, np.linspace(0, 1, 5))
    med, p90 = [], []
    for a, b in zip(edges[:-1], edges[1:]):
        m = (zs >= a) & (zs <= b)
        if m.sum() >= 10:
            med.append(np.median(rs[m]))
            p90.append(np.percentile(rs[m], 90))
    if len(med) < 2:
        return ""
    tol = max(0.18 * rmax, 0.35)
    if np.ptp(med) > tol or np.ptp(p90) > tol:
        return _T('沿轴向粗细变化 {0:.1f} mm').format(max(np.ptp(med), np.ptp(p90)))
    return ""


class _CoverTest:
    """出口点离公件表面很近 = 被公件盖住（贴合面），不是外表面。"""

    def __init__(self, male_mesh, pts, thr, tol, core):
        lo, hi = pts.min(0) - (thr + COVER + 1.5), pts.max(0) + (thr + COVER + 1.5)
        self.m = _crop_dense(male_mesh, lambda t: np.all(t.max(1) >= lo, axis=1) & np.all(t.min(1) <= hi, axis=1),
                             edge=0.3)
        self.tol, self.core = tol, core

    def __call__(self, q):
        if self.m is None or not len(q):
            return np.zeros(len(q), bool)
        return self.core._closest_knn(self.m, q)[1] < self.tol


def _near_idx(mesh, pts, radius=0.8):
    """把问题点映射到 3D 里显示的那个局部网格的顶点上（着色用）。"""
    if mesh is None or not len(pts):
        return np.zeros(0, np.int64)
    tree = cKDTree(pts)
    d, _ = tree.query(mesh.vertices, k=1, distance_upper_bound=radius)
    return np.nonzero(np.isfinite(d))[0]
