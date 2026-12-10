# -*- coding: utf-8 -*-
"""
零件体检（单个零件自身的问题，和配合无关）
------------------------------------------
- 薄壁 / 薄边：沿内法线量到对面表面的距离 = 局部壁厚，小于“最小壁厚”的连成片报告
- 网格结构：破洞（开放边界）、非流形边、碎块（很小的独立壳）、内部空腔/法线反向的壳、环（穿通的洞）
- 体积、表面积、树脂用量估算
- 对比原件（可选）：体积变化、改动面积、新增的环、改动后新出现的薄壁

只用 numpy / scipy / trimesh，不依赖 igl、manifold3d（在部分环境里导入它们会出问题）。
"""
from __future__ import annotations
from pegcheck_i18n import _T

import math
from dataclasses import dataclass, field

import pegcheck_perf as perf
perf.early_env()

import numpy as np
import trimesh
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

RESIN_DENSITY = 1.12  # g/cm³，常见光敏树脂


@dataclass
class Issue:
    kind: str                 # 薄壁 / 破洞 / 非流形边 / 碎块 / 内部空腔 / 新增环 / 体积变化
    level: str                # bad / warn / info
    verdict: str
    value: float | None = None    # 薄壁：最薄 mm；碎块/空腔：体积 mm³
    area: float = 0.0
    center: tuple = (0.0, 0.0, 0.0)
    vert_idx: np.ndarray | None = field(default=None, repr=False)
    is_new: bool | None = None    # 对比模式：改动后才出现


@dataclass
class PartHealth:
    part: object
    volume: float
    area: float
    shells: int
    holes: int
    nonmanifold: int
    genus: int
    watertight: bool
    thickness: np.ndarray = field(repr=False)        # 每个顶点的壁厚（inf = 没量到/很厚）
    issues: list = field(default_factory=list)
    compare: dict | None = None
    changed: np.ndarray | None = field(default=None, repr=False)   # 对比模式：改动过的顶点

    @property
    def name(self):
        return self.part.name

    @property
    def worst_level(self):
        order = {"bad": 0, "warn": 1, "info": 2, "ok": 3}
        lv = [i.level for i in self.issues]
        return min(lv, key=lambda x: order[x]) if lv else "ok"

    @property
    def resin_g(self):
        return abs(self.volume) / 1000.0 * RESIN_DENSITY


# --------------------------------------------------------------------------- #
# 壁厚
# --------------------------------------------------------------------------- #
def thickness_at(V, N, P, PN, rmax, h, tree=None, chunk=20000):
    """P 点（外法线 PN）沿 -PN 方向到对面表面的距离。只在 rmax 以内找，找不到为 inf。
    V/N：网格全部顶点和顶点法线；h：典型边长（决定横向容差和邻居数）。"""
    tree = tree or cKDTree(V)
    k = int(np.clip(math.pi * (rmax / max(h, 1e-6)) ** 2 * 1.6, 48, 400))
    k = min(k, len(V))
    lat0 = max(1.5 * h, 0.08)
    out = np.full(len(P), np.inf)
    for i in range(0, len(P), chunk):
        p, pn = P[i:i + chunk], PN[i:i + chunk]
        dd, ii = tree.query(p, k=k, distance_upper_bound=rmax, workers=perf.kd_workers())
        valid = ii < len(V)
        ii = np.where(valid, ii, 0)
        d = V[ii] - p[:, None, :]
        along = -np.einsum("nkj,nj->nk", d, pn)
        side = np.linalg.norm(d + along[..., None] * pn[:, None, :], axis=2)
        opp = np.einsum("nkj,nj->nk", N[ii], pn)
        ok = valid & (along > 0.01) & (side < lat0 + 0.3 * along) & (opp < -0.2)
        t = np.where(ok, along, np.inf).min(axis=1)
        out[i:i + chunk] = t
    return out


def _clusters(P, radius):
    """空间上相连的点分组（radius 内算相连）。返回标签数组。"""
    if len(P) == 0:
        return np.zeros(0, int)
    pairs = cKDTree(P).query_pairs(radius, output_type="ndarray")
    n = len(P)
    if len(pairs) == 0:
        return np.arange(n)
    g = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n))
    return connected_components(g, directed=False)[1]


# --------------------------------------------------------------------------- #
# 网格结构
# --------------------------------------------------------------------------- #
def _structure(m: trimesh.Trimesh):
    F = m.faces
    nf = len(F)
    # 边使用次数
    e = np.sort(m.edges, axis=1)
    key = e[:, 0].astype(np.int64) * len(m.vertices) + e[:, 1]
    uk, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
    bmask = cnt[inv] == 1
    boundary_e = e[bmask]
    nonmanifold = int((cnt > 2).sum())
    # 破洞 = 边界边组成的环
    holes = 0
    hole_loops = []
    if len(boundary_e):
        vs, loc = np.unique(boundary_e, return_inverse=True)
        loc = loc.reshape(-1, 2)
        g = coo_matrix((np.ones(len(loc)), (loc[:, 0], loc[:, 1])), shape=(len(vs), len(vs)))
        holes, lab = connected_components(g, directed=False)
        for h_ in range(holes):
            hole_loops.append(vs[lab == h_])
    # 壳（按面相邻连通）
    adj = m.face_adjacency
    if len(adj):
        g = coo_matrix((np.ones(len(adj)), (adj[:, 0], adj[:, 1])), shape=(nf, nf))
        nshell, flab = connected_components(g, directed=False)
    else:
        nshell, flab = nf, np.arange(nf)
    # 每个壳：带符号体积、是否封闭、欧拉数
    tri = m.triangles
    vol_f = np.einsum("ij,ij->i", tri[:, 0], np.cross(tri[:, 1], tri[:, 2])) / 6.0
    vol = np.bincount(flab, weights=vol_f, minlength=nshell)
    area = np.bincount(flab, weights=m.area_faces, minlength=nshell)
    nfs = np.bincount(flab, minlength=nshell)
    face_of_edge = np.repeat(np.arange(nf), 3)
    ecomp = flab[face_of_edge]
    open_shell = np.zeros(nshell, bool)
    open_shell[np.unique(ecomp[bmask])] = True
    # 欧拉数按“把只在一点/一条线上贴住的地方拆开”来数（读入时合并重复顶点会把贴住处变成非流形）
    first = np.unique(inv, return_index=True)[1]
    ew = np.where(cnt > 2, cnt / 2.0, 1.0)                     # 非流形边算成 cnt/2 条
    ne = np.bincount(ecomp[first], weights=ew, minlength=nshell)
    nv = _vertex_fans(F, e, inv, cnt, flab, nshell)
    chi = nv - ne + nfs
    genus = np.where(open_shell, 0, np.maximum(np.round((2 - chi) / 2), 0)).astype(int)
    return dict(nshell=nshell, flab=flab, vol=vol, area=area, nfs=nfs, open=open_shell,
                genus=genus, holes=holes, hole_loops=hole_loops, nonmanifold=nonmanifold)


def _vertex_fans(F, e, inv, cnt, flab, nshell):
    """每个壳的“有效顶点数”：一个顶点周围的面如果分成几扇互不相连（两个表面在这一点贴住），算几个顶点。
    只通过流形边（正好两个面共用）连接扇区。"""
    nf = len(F)
    nE = len(e)
    # 每条面边 (face f, 本地边 j) 的两个端点在 F 中的位置
    loc_a = np.arange(nE)                       # e[i] 来自 m.edges：面 i//3 的第 i%3 条边 (v_j, v_{j+1})
    fa = loc_a // 3
    j = loc_a % 3
    ia = fa * 3 + j                             # 端点 1 的 incidence 下标
    ib = fa * 3 + (j + 1) % 3                   # 端点 2
    manifold = cnt[inv] == 2
    # 同一条流形边的两个面边配对
    order = np.argsort(inv, kind="stable")
    inv_s = inv[order]
    same = np.nonzero((inv_s[1:] == inv_s[:-1]) & manifold[order[1:]])[0]
    p, q = order[same], order[same + 1]
    Fr = F.ravel()
    # p 面边的端点 ia[p] 对应 q 面边里同一个顶点的 incidence
    qa = np.where(Fr[ia[q]] == Fr[ia[p]], ia[q], ib[q])
    qb = np.where(Fr[ia[q]] == Fr[ia[p]], ib[q], ia[q])
    rows = np.concatenate([ia[p], ib[p]])
    cols = np.concatenate([qa, qb])
    n3 = nf * 3
    g = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(n3, n3))
    ncomp, lab = connected_components(g, directed=False)
    # 每个分量属于哪个壳
    comp_shell = np.zeros(ncomp, int)
    comp_shell[lab] = np.repeat(flab, 3)
    return np.bincount(comp_shell, minlength=nshell)


# --------------------------------------------------------------------------- #
# 体检
# --------------------------------------------------------------------------- #
def check_part(part, s, orig=None, log=print, max_samples=150_000):
    """单个零件体检。orig：同名原件（可选），用于对比。"""
    m = part.mesh
    V = np.asarray(m.vertices)
    N = np.asarray(m.vertex_normals)
    st = _structure(m)
    big = int(np.argmax(np.abs(st["vol"]))) if st["nshell"] else 0
    vol_total = float(st["vol"].sum())
    issues = []

    # ---------- 结构
    if st["holes"]:
        loops = sorted(st["hole_loops"], key=len, reverse=True)
        big_l = [l for l in loops if len(l) > 8]
        tiny = [l for l in loops if len(l) <= 8]
        for loop in big_l[:8]:
            p = V[loop]
            issues.append(Issue("破洞", "warn", _T('开放边界（破洞），{0} 个顶点').format(len(loop)), value=None,
                                center=tuple(p.mean(0) / s.unit_scale), vert_idx=loop))
        if len(big_l) > 8:
            issues.append(Issue("破洞", "warn", _T('另外还有 {0} 处较大的破洞').format(len(big_l) - 8)))
        if tiny:
            vi = np.concatenate(tiny)
            issues.append(Issue("破洞", "info", _T('{0} 处针眼小洞（≤8 个顶点），切片软件一般会自动补上').format(len(tiny)),
                                center=tuple(V[tiny[0]].mean(0) / s.unit_scale), vert_idx=vi))
    slivers, frags = [], []
    for k in range(st["nshell"]):
        if k == big:
            continue
        sv, sa = st["vol"][k], st["area"][k]
        if abs(sv) < 1e-3 and st["nfs"][k] <= 8:
            slivers.append(k)   # 两个表面在一点/一条线上恰好贴住，读入合并顶点后变成的零体积小片
            continue
        fi = np.nonzero(st["flab"] == k)[0]
        vi = np.unique(m.faces[fi])
        cen = tuple(V[vi].mean(0) / s.unit_scale)
        if not st["open"][k] and sv < -0.001:
            inside = _inside_big(m, st, big, V[vi].mean(0))
            what = _T('内部空腔（封闭气泡）') if inside else _T('法线反向的壳')
            issues.append(Issue("内部空腔" if inside else "反向壳", "warn" if not inside or -sv > 1 else "info",
                                _T('{what}，约 {0:.2f} mm³').format(-sv, what=what), value=float(-sv), area=float(sa), center=cen, vert_idx=vi))
        elif abs(sv) < s.min_shell_vol or (st["open"][k] and st["nfs"][k] < 200):
            frags.append((float(abs(sv)), int(st["nfs"][k]), float(sa), cen, vi))
    if frags:
        frags.sort(key=lambda x: -x[0])
        allv = np.concatenate([f[4] for f in frags])
        tot = sum(f[0] for f in frags)
        issues.append(Issue("碎块", "warn",
                            _T('{0} 个和主体不相连的小碎块，合计约 {tot:.2f} mm³（最大 {1:.2f} mm³）。如果是故意分开的小饰件（宝石等）可忽略，否则打印时会掉落').format(len(frags), frags[0][0], tot=tot),
                            value=tot, area=sum(f[2] for f in frags), center=frags[0][3], vert_idx=allv))
    if st["nonmanifold"] or slivers:
        vi = np.unique(m.faces[np.isin(st["flab"], slivers)]) if slivers else None
        issues.append(Issue("零厚度接触", "info",
                            _T('{0} 条非流形边、{1} 个零体积小片：两处表面恰好在点/线上贴住。一般能打印，个别切片软件会报错，可在 ZBrush 里稍微分开或合并').format(st['nonmanifold'], len(slivers)),
                            center=tuple(V[vi].mean(0) / s.unit_scale) if vi is not None and len(vi) else (0, 0, 0),
                            vert_idx=vi))
    genus = int(st["genus"].sum())

    # ---------- 壁厚
    h = float(np.median(m.edges_unique_length)) if len(m.edges_unique) else 0.1
    rmax = s.min_wall + 0.3
    n = len(V)
    rng = np.random.default_rng(0)
    samp = np.arange(n) if n <= max_samples else rng.choice(n, max_samples, replace=False)
    tree = cKDTree(V)
    t_s = thickness_at(V, N, V[samp], N[samp], rmax, h, tree=tree)
    thick = np.full(n, np.inf)
    if len(samp) < n:
        _, nn = cKDTree(V[samp]).query(V, workers=perf.kd_workers())
        thick = t_s[nn]
    else:
        thick = t_s

    # ---------- 对比原件
    changed = None
    cmp = None
    if orig is not None:
        mo = orig.mesh
        otree = cKDTree(np.asarray(mo.vertices))
        No = np.asarray(mo.vertex_normals)
        ho = float(np.median(mo.edges_unique_length)) if len(mo.edges_unique) else h
        dist, _ = otree.query(V, workers=perf.kd_workers())
        changed = dist > 0.05
        sto = _structure(mo)
        vol0 = float(sto["vol"].sum())
        va = np.zeros(n)
        np.add.at(va, m.faces.ravel(), np.repeat(m.area_faces / 3.0, 3))
        g0 = int(sto["genus"].sum())
        cmp = dict(orig=orig.name, vol0=vol0, vol1=vol_total,
                   dvol=(vol_total - vol0) / vol0 * 100 if vol0 else 0.0,
                   genus0=g0, genus1=genus, changed_area=float(va[changed].sum()),
                   max_move=float(dist.max()) if len(dist) else 0.0)
        if abs(cmp["dvol"]) >= s.vol_change_warn:
            issues.append(Issue("体积变化", "warn",
                                _T('体积 {vol0:.1f} → {vol_total:.1f} mm³（{0:+.1f}%），改动较大，建议目视检查').format(cmp['dvol'], vol0=vol0, vol_total=vol_total),
                                value=cmp["dvol"]))
        if genus > g0:
            # 新增的环：位置取改动区域里的点
            cen = tuple(V[changed].mean(0) / s.unit_scale) if changed.any() else (0, 0, 0)
            issues.append(Issue("新增环", "warn",
                                _T('环（穿通的洞）{g0} → {genus}：改动后出现了新的洞或圈，翻模/打印前确认是否需要').format(g0=g0, genus=genus),
                                value=float(genus - g0), center=cen,
                                vert_idx=np.nonzero(changed)[0] if changed.any() else None, is_new=True))

    # ---------- 薄壁成片
    thin_s = np.nonzero(t_s < s.min_wall)[0]
    if len(thin_s):
        spacing = h * math.sqrt(n / max(len(samp), 1))
        lab = _clusters(V[samp][thin_s], max(2.5 * spacing, 0.3))
        a_per = float(m.area) / max(len(samp), 1)
        found = []
        for g_ in np.unique(lab):
            mem = thin_s[lab == g_]
            area = len(mem) * a_per
            if area < s.thin_min_area:
                continue
            vid = samp[mem]
            is_new = None
            if changed is not None:
                # 改动过、且原件同一位置原本不薄，才算“改动后新出现”
                is_new = bool(changed[vid].mean() > 0.3)
                if is_new:
                    Vo = np.asarray(orig.mesh.vertices)
                    _, on = otree.query(V[vid], workers=perf.kd_workers())
                    t0 = thickness_at(Vo, No, Vo[on], No[on], rmax, ho, tree=otree)
                    is_new = bool(np.median(np.minimum(t0, rmax)) >= s.min_wall)
            tmin = float(t_s[mem].min())
            found.append((area, tmin, vid, is_new))
        found.sort(key=lambda x: -x[0])
        for area, tmin, vid, is_new in found[:12]:
            if is_new is False:
                lv = "info"                     # 原件就有：只提示
            elif is_new:
                lv = "warn"                     # 改动后新出现：都要注意
            else:
                lv = "warn" if area >= s.thin_warn_area else "info"
            tag = _T('（改动后新出现）') if is_new else (_T('（原件就有）') if is_new is False else "")
            issues.append(Issue("薄壁", lv, _T('壁厚不足 {s_min_wall:.2f} mm，最薄约 {tmin:.2f} mm，面积约 {area:.1f} mm²{tag}').format(s_min_wall=s.min_wall, tmin=tmin, area=area, tag=tag),
                                value=tmin, area=area, center=tuple(V[vid].mean(0) / s.unit_scale),
                                vert_idx=vid, is_new=is_new))
        if len(found) > 12:
            issues.append(Issue("薄壁", "info", _T('另外还有 {0} 处较小的薄区').format(len(found) - 12)))

    order = {"bad": 0, "warn": 1, "info": 2}
    issues.sort(key=lambda i: (order[i.level], -(i.area or 0)))
    return PartHealth(part=part, volume=vol_total, area=float(m.area), shells=int(st["nshell"]),
                      holes=int(st["holes"]), nonmanifold=int(st["nonmanifold"]), genus=genus,
                      watertight=bool(st["holes"] == 0 and st["nonmanifold"] == 0),
                      thickness=thick, issues=issues, compare=cmp, changed=changed)


def _inside_big(m, st, big, p):
    """点 p 是否在最大壳里面（局部绕数近似：用最大壳的面算立体角）。"""
    fi = np.nonzero(st["flab"] == big)[0]
    tri = m.triangles[fi] - p
    a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
    la, lb, lc = (np.linalg.norm(x, axis=1) for x in (a, b, c))
    num = np.einsum("ij,ij->i", a, np.cross(b, c))
    den = la * lb * lc + np.einsum("ij,ij->i", a, b) * lc + np.einsum("ij,ij->i", b, c) * la + np.einsum("ij,ij->i", c, a) * lb
    w = 2 * np.arctan2(num, den).sum() / (4 * math.pi)
    return abs(w) > 0.5


def match_originals(parts, orig_parts):
    """按名字配对改动件和原件。"""
    by = {p.name: p for p in orig_parts}
    return {p.name: by.get(p.name) for p in parts}


def check_parts(parts, s, originals=None, log=print, progress=None):
    """全部零件体检。originals：{零件名: 原件 Part}。多线程（KD 树查询本身也多线程）。"""
    out = []
    n = len(parts)
    import concurrent.futures as cf
    workers = max(1, min(4, n, perf.budget() // 4))
    if progress:
        progress(0, n, _T('零件体检'))
    with cf.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(check_part, p, s, (originals or {}).get(p.name)): k for k, p in enumerate(parts)}
        res = [None] * n
        done = 0
        for f in cf.as_completed(futs):
            k = futs[f]
            res[k] = f.result()
            done += 1
            h = res[k]
            nw = sum(i.level in ("bad", "warn") for i in h.issues)
            log(_T('[体检 {done}/{n}] {h_name}: 体积 {h_volume:.1f} mm³，{h_shells} 个壳，{h_holes} 处破洞，{h_genus} 个环，{nw} 项需注意').format(done=done, n=n, h_name=h.name, h_volume=h.volume, h_shells=h.shells, h_holes=h.holes, h_genus=h.genus, nw=nw))
            if progress:
                progress(done, n, _T('体检 {h_name}').format(h_name=h.name))
    return res


def export_thickness(h: PartHealth, s, folder):
    """壁厚色图：OBJ 带 #MRGB（ZBrush 导入后当 Polypaint 显示）。红 = 很薄，橙 = 偏薄。"""
    import os
    os.makedirs(folder, exist_ok=True)
    safe = "".join(ch if ch not in '\\/:*?"<>|' else "_" for ch in h.name)
    col = thickness_colors(h, s)
    m = h.part.mesh
    verts = m.vertices / s.unit_scale
    path = os.path.join(folder, safe + _T('_壁厚色图.obj'))
    with open(path, "w", encoding="utf-8") as f:
        f.write("# PegCheck thickness map\n")
        f.write("\n".join(f"v {x:.6f} {y:.6f} {z:.6f}" for x, y, z in verts))
        f.write("\n")
        hexes = [f"ff{r:02x}{g:02x}{b:02x}" for r, g, b in col]
        for i in range(0, len(hexes), 64):
            f.write("#MRGB " + "".join(hexes[i:i + 64]) + "\n")
        f.write("g " + safe + "\n")
        f.write("\n".join(f"f {a + 1} {b + 1} {c + 1}" for a, b, c in m.faces))
        f.write("\n")
    return path


def thickness_colors(h: PartHealth, s):
    """红 = 薄于最小壁厚的一半，橙 = 薄于最小壁厚，灰 = 正常；对比模式下改动区域偏蓝灰。"""
    t = h.thickness
    c = np.full((len(t), 3), (170, 176, 186), np.uint8)
    if h.changed is not None:
        c[h.changed] = (150, 165, 205)
    c[t < s.min_wall] = (255, 150, 0)
    c[t < s.min_wall * 0.5] = (230, 40, 40)
    return c
