"""布料 / 薄片背面增厚（原型）。

思路（对应 ZBrush 里"NanoMesh 小球量厚度 → 遮住正面、只推背面"的手工做法）：
1. 量每个顶点沿内法线到对面表面的厚度（pegcheck_health.thickness_at）。
2. 分正反面：薄区里每一对"这一面 / 对面"，比较两边从各个方向看过去能被看到的程度
   （把本件和相邻零件一起当遮挡物，点云 z-buffer），看得少的一面是背面。
   也可以由用户指定正面所在的多边形组 / 顶点。
3. 只推背面：背面顶点沿自己的法线向外推 (目标厚度 − 现有厚度)，正面顶点一个都不动。
   靠近布料边缘（背面绕到正面的那一圈）按距离渐变到 0，边缘允许保持原来的薄度。
4. 防出错：分几步推，每步检查翻面（面法线反转）并回退；
   推完后检查有没有顶进相邻零件（留出单边间隙）或顶进本件别处（布料折叠处），顶到的地方退回。
5. 复查：pegcheck_health.check_part（对比原件）+ pegcheck_core._check_pair（和每个相邻件）。

只移动顶点，不增删点和面：导出的 OBJ 顶点顺序和原文件一致，可以在 ZBrush 里按同拓扑导回。
"""
from __future__ import annotations
from pegcheck_i18n import _T

import math
import time
from dataclasses import dataclass, field

import numpy as np
import trimesh
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

import pegcheck_core as core
import pegcheck_health as health


@dataclass
class ThickenSettings:
    target: float = 1.5          # 目标厚度 (mm)
    edge_width: float = 1.0      # 布料边缘渐变宽度 (mm)：离边缘这么近的地方少推，边缘本身不推
    min_gap: float | None = None  # 和相邻零件至少留多少单边间隙 (mm)，None = 用检测设置里的 tol_min
    max_push: float = 1.5        # 单点最多推多少 (mm)
    front_fill: float = 0.7      # 背面推不够时，正面往外补差额的比例（0 = 正面绝不动）
    unsure_both: bool = True     # 分不清正反面的地方两面各推一半
    slope: float = 0.7           # 位移沿表面的最大坡度（推不动的地方平缓过渡下去，不留陡坑）
    steps: int = 4               # 分几步推（每步检查翻面）
    n_views: int = 64            # 判断正反面用的观察方向数
    vis_margin: float = 0.12     # 两面可见度差小于这个算"分不清正反"，不动
    front_vertices: np.ndarray | None = field(default=None, repr=False)  # 用户指定的正面顶点（bool 数组）
    view_front: tuple | None = None  # 手办正前方（观众所在方向），如 (0,0,1)；None = 各方向一样看
    view_up: tuple | None = None     # 手办朝上方向，如 (0,1,0)


@dataclass
class ThickenResult:
    part: core.Part                     # 原件
    new_mesh: trimesh.Trimesh           # 增厚后的网格（同拓扑）
    disp: np.ndarray                    # 每个顶点的位移量 (mm)
    thick0: np.ndarray                  # 原厚度（inf = 范围内没量到对面）
    thick1: np.ndarray                  # 新厚度
    role: np.ndarray                    # 0 不在薄区 / 1 正面 / 2 背面 / 3 分不清
    limited: np.ndarray                 # 被相邻零件 / 本件折叠 / 翻面限制而没推够的顶点
    vis: np.ndarray                     # 可见度 0~1
    stats: dict = field(default_factory=dict)
    front_pushed: np.ndarray | None = None   # 第二轮正面被往外推的点
    health: object = None
    problems: list = field(default_factory=list)
    notes: list = field(default_factory=list)


# --------------------------------------------------------------------------- #
# 基础工具
# --------------------------------------------------------------------------- #
def _fib_dirs(n):
    i = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * i / n)
    th = math.pi * (1 + 5 ** 0.5) * i
    return np.stack([np.cos(th) * np.sin(phi), np.sin(th) * np.sin(phi), np.cos(phi)], 1)


def _basis(d):
    a = np.array([1.0, 0, 0]) if abs(d[0]) < 0.9 else np.array([0, 1.0, 0])
    u = np.cross(d, a)
    u /= np.linalg.norm(u)
    return u, np.cross(d, u)


def _adjacency(mesh, weights=True):
    e = np.asarray(mesh.edges_unique)
    n = len(mesh.vertices)
    w = np.asarray(mesh.edges_unique_length) if weights else np.ones(len(e))
    A = coo_matrix((np.r_[w, w], (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(n, n)).tocsr()
    return A


def _smooth(vals, A1, mask, iters):
    """在 mask 内做 iters 次邻居平均（A1：0/1 邻接矩阵）。"""
    deg = np.asarray(A1.sum(1)).ravel()
    deg[deg == 0] = 1
    v = vals.copy()
    for _ in range(iters):
        avg = (A1 @ v) / deg
        v = np.where(mask, avg, v)
    return v


def _occluder_points(mesh, spacing, cap=1_500_000):
    """遮挡用的点云：顶点 + 按面积在面上补点（粗网格也不漏光）。"""
    V = np.asarray(mesh.vertices)
    n_extra = int(min(cap, mesh.area / max(spacing, 1e-3) ** 2))
    if n_extra > len(V) * 0.5:
        pts, _ = trimesh.sample.sample_surface(mesh, n_extra, seed=0)
        return np.vstack([V, pts])
    return V


def view_weights(dirs, front=None, up=None):
    """观看方向权重：观众多在正前方、平视或略俯视；背后和底下很少看。"""
    w = np.ones(len(dirs))
    if front is not None:
        f = np.asarray(front, float); f /= np.linalg.norm(f)
        w *= 0.15 + 0.85 * np.clip(dirs @ f, 0, 1) ** 0.7
    if up is not None:
        u = np.asarray(up, float); u /= np.linalg.norm(u)
        w *= np.where(dirs @ u < -0.35, 0.2, 1.0)
    return w


def visibility(target_pts, target_nrm, occluders, n_views, px, weights=None):
    """每个目标点从 n_views 个方向看过去能被看到的比例（0~1，按 weights 加权）。
    occluders：遮挡点云（含目标件本身）。px：像素大小 (mm)。点云 z-buffer，纯 numpy。"""
    dirs = _fib_dirs(n_views)
    wts = np.ones(len(dirs)) if weights is None else weights(dirs)
    allp = np.vstack(occluders)
    vis = np.zeros(len(target_pts))
    cnt = np.zeros(len(target_pts))
    eps = 2.5 * px
    for d, wt in zip(dirs, wts):
        if wt <= 0:
            continue
        u, w = _basis(d)
        pu, pw, pz = allp @ u, allp @ w, allp @ d
        u0, w0 = pu.min(), pw.min()
        nu = int((pu.max() - u0) / px) + 2
        nw = int((pw.max() - w0) / px) + 2
        iu = ((pu - u0) / px).astype(np.int64)
        iw = ((pw - w0) / px).astype(np.int64)
        zb = np.full(nu * nw, -np.inf)
        np.maximum.at(zb, iu * nw + iw, pz)
        # 点云有缝：取 3×3 邻域最大值当遮挡深度
        Z = zb.reshape(nu, nw)
        Zp = np.pad(Z, 1, constant_values=-np.inf)
        Zm = np.max(np.stack([Zp[a:a + nu, b:b + nw] for a in range(3) for b in range(3)]), 0)
        tu = ((target_pts @ u - u0) / px).astype(np.int64)
        tw = ((target_pts @ w - w0) / px).astype(np.int64)
        tz = target_pts @ d
        facing = (target_nrm @ d) > 0.05          # 背对相机的点本来就看不到
        seen = facing & (tz >= Zm[tu, tw] - eps)
        vis += wt * seen
        cnt += wt
    return vis / cnt


def _sheets(mesh, N, mask, min_dot=0.5):
    """mask 内的点按网格相连分片；相邻两点法线夹角太大（布边绕过去）就断开。返回 (标签, 片数)，mask 外为 -1。"""
    from scipy.sparse.csgraph import connected_components
    e = np.asarray(mesh.edges_unique)
    keep = mask[e[:, 0]] & mask[e[:, 1]] & (np.einsum("ij,ij->i", N[e[:, 0]], N[e[:, 1]]) > min_dot)
    e = e[keep]
    n = len(mesh.vertices)
    G = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n))
    _, lab = connected_components(G, directed=False)
    lab = np.where(mask, lab, -1)
    u, inv = np.unique(lab[mask], return_inverse=True)
    out = np.full(n, -1)
    out[mask] = inv
    return out, len(u)


def _slope_limit(d, mesh, slope, iters=60):
    """让位移在表面上变化不陡于 slope（mm/mm）：d_i ≤ d_j + slope·边长。只往下收，不会把哪里推得更多。"""
    e = np.asarray(mesh.edges_unique)
    L = np.asarray(mesh.edges_unique_length) * slope
    d = d.copy()
    for _ in range(iters):
        old = d
        cand = np.minimum(d[e[:, 1]] + L, np.inf)
        new = d.copy()
        np.minimum.at(new, e[:, 0], cand)
        np.minimum.at(new, e[:, 1], d[e[:, 0]] + L)
        d = new
        if np.array_equal(old, d):
            break
    return d


def _facing_neighbors(V, N, mask, neighbors, reach):
    """mask 里的点：沿法线方向 reach 以内有没有相邻零件（法线朝着别的零件 = 贴身那一侧）。"""
    out = np.zeros(len(V), bool)
    idx = np.nonzero(mask)[0]
    if len(idx) == 0 or not neighbors:
        return out
    P, PN = V[idx], N[idx]
    for nb in neighbors:
        W = np.asarray(nb.mesh.vertices)
        lo, hi = P.min(0) - reach, P.max(0) + reach
        W = W[np.all((W >= lo) & (W <= hi), 1)]
        if len(W) == 0:
            continue
        tr = cKDTree(W)
        # 沿法线 reach/3、2reach/3、reach 三个位置附近找对方的点
        for f in (0.33, 0.66, 1.0):
            q = P + PN * (reach * f)
            dd, _ = tr.query(q, distance_upper_bound=reach * 0.45)
            out[idx[np.isfinite(dd)]] = True
    return out


# --------------------------------------------------------------------------- #
# 主流程
# --------------------------------------------------------------------------- #
def thicken(part: core.Part, neighbors: list, s: core.Settings, ts: ThickenSettings, log=print):
    us = s.unit_scale                         # load_parts 已乘过 unit_scale，网格单位就是 mm
    m = part.mesh
    V0 = np.asarray(m.vertices, float).copy()
    n = len(V0)
    N0 = np.asarray(core._angle_vertex_normals(m)) if hasattr(core, "_angle_vertex_normals") else np.asarray(m.vertex_normals)
    h = float(np.median(m.edges_unique_length))
    T = ts.target
    gap = s.tol_min if ts.min_gap is None else ts.min_gap
    tree = cKDTree(V0)

    _t = [time.time()]
    def lap(msg):
        now = time.time(); log(f"   [{now - _t[0]:.1f}s] {msg}"); _t[0] = now
    # 1. 厚度
    log(_T('量厚度…'))
    t0 = health.thickness_at(V0, N0, V0, N0, T * 1.6, h, tree=tree)
    thin = np.isfinite(t0) & (t0 < T)
    lap(_T('薄于 {T} mm 的顶点 {0:,} / {n:,}').format(thin.sum(), T=T, n=n))

    # 2. 正反面
    va = np.zeros(n)
    np.add.at(va, m.faces.ravel(), np.repeat(m.area_faces / 3.0, 3))
    opp = np.full(n, -1)
    ti = np.nonzero(thin)[0]
    if len(ti):
        q = V0[ti] - t0[ti, None] * N0[ti]
        _, opp[ti] = tree.query(q)
    role = np.zeros(n, np.int8)
    vis = np.zeros(n)
    if ts.front_vertices is not None:
        fr = np.asarray(ts.front_vertices, bool)
        role[thin & fr] = 1
        role[thin & ~fr] = 2
    else:
        log(_T('判断正反面（{ts_n_views} 个方向的可见度，含 {0} 个相邻零件做遮挡）…').format(len(neighbors), ts_n_views=ts.n_views))
        px = max(2.0 * h, 0.08)
        occ = [_occluder_points(m, px * 0.7)] + [_occluder_points(nb.mesh, px * 0.7) for nb in neighbors]
        vis_raw = visibility(V0, N0, occ, ts.n_views, px,
                             weights=lambda dd: view_weights(dd, ts.view_front, ts.view_up))
        A1 = _adjacency(m, weights=False)
        vis = _smooth(vis_raw, A1, np.ones(n, bool), 8)
        vo = np.where(opp >= 0, vis[np.maximum(opp, 0)], 0)
        diff = vis - vo
        face_nb = _facing_neighbors(V0, N0, thin, neighbors, reach=max(3.0, 2 * T))
        fo = np.where(opp >= 0, face_nb[np.maximum(opp, 0)], False)
        nbcue = face_nb.astype(float) - fo.astype(float)      # +1 = 这面朝着相邻零件（像背面）
        # 按"片"判：薄区里法线连贯的点连成一片（布边急转弯处断开），整片统一判定
        lab, nlab = _sheets(m, N0, thin)
        role[:] = 0
        decided = 0
        for k in range(nlab):
            idx = np.nonzero(lab == k)[0]
            w = va[idx]
            sd_ = float((diff[idx] * w).sum() / w.sum())
            cue = float((nbcue[idx] * w).sum() / w.sum())
            if sd_ > ts.vis_margin * 0.5 or (abs(sd_) <= ts.vis_margin * 0.5 and cue < -0.3):
                role[idx] = 1
            elif sd_ < -ts.vis_margin * 0.5 or (abs(sd_) <= ts.vis_margin * 0.5 and cue > 0.3):
                role[idx] = 2
            else:
                role[idx] = 3
            decided += 1
        # 一对面不能两边同判：同为背面或同为正面的对点改成分不清
        pair = thin & (opp >= 0)
        ro = np.where(pair, role[np.maximum(opp, 0)], 0)
        clash = pair & (role == ro) & (role != 3)
        role[clash] = 3
        lap(_T('薄区分成 {nlab} 片判定；对点冲突 {0:,} 个改为分不清').format(clash.sum(), nlab=nlab))
    back = role == 2
    front = role == 1
    lap(_T('正面 {0:,}，背面 {1:,}，分不清 {2:,}').format(front.sum(), back.sum(), (role == 3).sum())
        + (_T('（分不清的两面各推一半）') if ts.unsure_both else _T('（分不清的不动）')))

    # 3. 第一轮：背面补足差额；分不清正反面的两面各补一半
    unsure = role == 3
    wantA = np.zeros(n)
    wantA[back] = np.clip(T - t0[back], 0, ts.max_push)
    if ts.unsure_both:
        wantA[unsure] = np.clip((T - t0[unsure]) / 2, 0, ts.max_push)
    movA = back | (unsure & ts.unsure_both)
    log(_T('第一轮：推背面{0}…').format(_T('，分不清的两面各推一半') if ts.unsure_both else ''))
    VA, dA, limA = _push(m, V0, N0, wantA, movA, neighbors, ts, gap, h, log)
    mA = trimesh.Trimesh(VA, m.faces, process=False)
    NA = np.asarray(core._angle_vertex_normals(mA))
    tA = health.thickness_at(VA, NA, VA, NA, T * 1.6, h)
    lap(_T('第一轮完：推动 {0:,} 个点，最多 {1:.2f} mm').format((dA > 1e-4).sum(), dA.max()))

    # 4. 第二轮：背面推不够的地方，正面往外补差额的 front_fill（默认 70%）
    V1, d_tot, limited = VA, dA.copy(), limA.copy()
    front_pushed = np.zeros(n, bool)
    if ts.front_fill > 0:
        defi = np.where(np.isfinite(tA), T - tA, 0.0)
        # 只在"对面那一点第一轮因为顶到东西 / 翻面而没推够"的地方补；布边渐变区是故意留薄的，不补
        opp_lim = np.where(opp >= 0, limA[np.maximum(opp, 0)], False)
        candB = (front | unsure) & thin & (defi > 0.1) & opp_lim
        wantB = np.zeros(n)
        wantB[candB & front] = np.clip(defi[candB & front] * ts.front_fill, 0, ts.max_push)
        wantB[candB & unsure] = np.clip(defi[candB & unsure] * ts.front_fill / 2, 0, ts.max_push)
        if candB.any():
            log(_T('第二轮：{0:,} 个点背面推不够，正面往外补 {ts_front_fill:.0%}…').format(candB.sum(), ts_front_fill=ts.front_fill))
            VB, dB, limB = _push(mA, VA, NA, wantB, candB, neighbors, ts, gap, h, log, dilate=False)
            V1 = VB
            d_tot = d_tot + dB
            limited |= limB
            front_pushed = dB > 1e-4
            lap(_T('第二轮完：正面推动 {0:,} 个点，最多 {1:.2f} mm').format(front_pushed.sum(), dB.max()))
        else:
            log(_T('第二轮：背面都推够了，正面不动'))

    new = trimesh.Trimesh(V1, m.faces, process=False)
    N1 = np.asarray(core._angle_vertex_normals(new))
    t1 = health.thickness_at(V1, N1, V1, N1, T * 1.6, h)
    short = thin & (role != 0) & np.isfinite(t1) & (t1 < T - 0.05)
    res = ThickenResult(part, new, d_tot, t0, t1, role, limited, vis)
    res.front_pushed = front_pushed
    mv = np.linalg.norm(V1 - V0, axis=1)
    res.stats = dict(
        verts=n, thin_before=float(va[thin].sum()),
        thin_after=float(va[np.isfinite(t1) & (t1 < T)].sum()),
        back_area=float(va[back].sum()), front_area=float(va[front].sum()),
        unsure_area=float(va[unsure].sum()),
        moved_verts=int((mv > 1e-4).sum()), max_push=float(mv.max()) if n else 0.0,
        front_moved_area=float(va[front & (mv > 1e-3)].sum()),
        front_moved_max=float(mv[front].max()) if front.any() else 0.0,
        short_area=float(va[short].sum()), limited_area=float(va[limited].sum()),
    )
    return res


def _push(m, Vb, Nb, want, movable, neighbors, ts, gap, h, log, dilate=True):
    """把 movable 里的顶点沿法线 Nb 往外推 want（mm），带边缘渐变、平滑、翻面清零、坡度限制、
    防顶到相邻零件 / 本件别处、推完反而变薄退回。m：当前网格（顶点 = Vb）。
    返回 (新顶点, 实际位移, 被限制的点)。"""
    n = len(Vb)
    F = np.asarray(m.faces)
    T = ts.target
    A = _adjacency(m)
    A1 = _adjacency(m, weights=False)
    # 边缘渐变：离"不动的点"沿表面多远（布边绕过去 / 薄区外）
    src = np.nonzero(~movable)[0]
    geo = np.full(n, np.inf)
    if len(src) and movable.any():
        geo = np.asarray(dijkstra(A, directed=False, indices=src, min_only=True, limit=ts.edge_width * 3))
    x = np.clip(geo / ts.edge_width, 0, 1)
    feather = x * x * (3 - 2 * x)
    feather[~np.isfinite(geo)] = 1.0
    # 外围一圈只带上法线和附近要推的点同向的点
    grow = movable | (_smooth(movable.astype(float), A1, np.ones(n, bool), 3) > 0)
    bn = np.where(movable[:, None], Nb, 0.0)
    for _ in range(3):
        bn = np.where(movable[:, None], bn, (A1 @ bn) / np.maximum(np.asarray(A1.sum(1)), 1))
    bl = np.linalg.norm(bn, axis=1)
    same = np.einsum("ij,ij->i", Nb, bn / np.maximum(bl, 1e-12)[:, None]) > 0.85
    grow &= movable | same
    # 外围圈原本不该动的点（另一面）绝不带上：它们的法线和要推的面相反，same 已排除
    d = want * feather
    if dilate:                                   # 背面：平滑但不削峰（宁可多推一点也要够厚）
        for _ in range(6):
            d = np.maximum(d, _smooth(d, A1, grow, 4) * 0.98)
    d[~grow] = 0.0
    d = _smooth(d, A1, grow, 6)
    d = d * feather
    d[~grow] = 0.0
    want_f = d.copy()

    tri0 = Vb[F]
    fn0 = np.cross(tri0[:, 1] - tri0[:, 0], tri0[:, 2] - tri0[:, 0])
    ln0 = np.linalg.norm(fn0, axis=1)
    good0 = ln0 > 1e-9 * max(1.0, float(np.median(ln0)) * 1e3)
    FN0 = np.where(good0[:, None], fn0 / np.maximum(ln0, 1e-30)[:, None], 0.0)
    limited = np.zeros(n, bool)

    def apply(dd):
        return Vb + dd[:, None] * Nb

    # 翻面
    for it in range(8):
        bad_any = False
        for k in range(1, ts.steps + 1):
            tri = apply(d * k / ts.steps)[F]
            fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
            ln = np.linalg.norm(fn, axis=1)
            ok = ln > 1e-12
            fn[ok] /= ln[ok, None]
            flip = (d[F] > 1e-6).any(1) & good0 & ((np.einsum("ij,ij->i", fn, FN0) < 0.0) | ~ok)
            if flip.any():
                vv = np.unique(F[flip])
                d[vv] = 0.0
                limited[vv] = True
                grow[vv] = False
                d = np.minimum(d, _smooth(d, A1, grow, 2))
                d[~grow] = 0
                bad_any = True
                break
        if not bad_any:
            break
    d = _slope_limit(d, m, ts.slope)

    # 顶到相邻零件 / 本件别处
    def collide(dd):
        Vn = apply(dd)
        moved = np.nonzero(dd > 1e-4)[0]
        need = np.zeros(n)
        if len(moved) == 0:
            return need
        fm = np.nonzero(np.isin(F, moved).any(1))[0]
        used, inv = np.unique(F[fm].ravel(), return_inverse=True)
        sub = trimesh.Trimesh(Vn[used], inv.reshape(-1, 3), process=False)
        is_moved = np.isin(used, moved)
        for nb in neighbors:
            sd = core.signed_distance_near(sub, nb.mesh, search=max(T, 1.0))
            k = is_moved & np.isfinite(sd) & (sd < gap)
            if k.any():
                gi = used[k]
                need[gi] = np.maximum(need[gi], gap - sd[k] + 0.02)
        pts = Vn[moved]
        far = np.linalg.norm(pts - Vb[moved], axis=1)
        inside = core._winding_inside(m, pts, np.maximum(far, h))
        sel = inside & (far > 0.05)
        need[moved[sel]] = np.maximum(need[moved[sel]], far[sel] * 0.5 + 0.05)
        return need

    for it in range(6):
        need = collide(d)
        hit = need > 0
        if not hit.any():
            break
        d[hit] = np.maximum(0.0, d[hit] - need[hit])
        limited[hit] = True
        d = _slope_limit(d, m, ts.slope)
        log(_T('   碰撞第 {0} 轮：{1:,} 个点退回').format(it + 1, hit.sum()))

    # 推完反而变薄的退回
    Nn = np.asarray(m.vertex_normals)
    tb = health.thickness_at(Vb, Nn, Vb, Nn, T * 1.6, h)
    for it in range(4):
        V1 = apply(d)
        mn = trimesh.Trimesh(V1, F, process=False)
        N1 = np.asarray(mn.vertex_normals)
        t1 = health.thickness_at(V1, N1, V1, N1, T * 1.6, h)
        a0 = np.where(np.isfinite(tb), tb, 9.0)
        a1 = np.where(np.isfinite(t1), t1, 9.0)
        worse = (d > 1e-4) & (a1 < a0 - 0.05) & (a1 < T)
        if not worse.any():
            break
        ring = _smooth(worse.astype(float), A1, np.ones(n, bool), 2) > 0
        d[ring] = 0.0
        limited[ring] = True
        d = _slope_limit(d, m, ts.slope)
        log(_T('   {0:,} 个点推完反而变薄，连同周围退回').format(worse.sum()))
    return apply(d), d, limited & (d < want_f - 0.05)


# --------------------------------------------------------------------------- #
# 复查
# --------------------------------------------------------------------------- #
def _bad_regions(pr):
    if pr is None:
        return []
    return [x for x in pr.regions if x.level == "bad"]


def _new_bads(before, after, us):
    """after 里新出现的不合格项（before 里同类、中心 3mm 以内的算原来就有）。"""
    old = _bad_regions(before)
    out = []
    for x in _bad_regions(after):
        c = np.asarray(x.center) * us
        same = [o for o in old if o.kind == x.kind and np.linalg.norm(np.asarray(o.center) * us - c) < 3.0]
        if not same:
            out.append(x)
    return out


def verify(res: ThickenResult, neighbors, s: core.Settings, log=print, before_cache=None):
    """复查：体检（对比原件）+ 和每个相邻零件的装配 / 公差。返回新出现的不合格项 [(相邻件, Region)]。"""
    res.problems.clear()
    res.notes.clear()
    p0 = res.part
    p1 = core.Part(p0.name, res.new_mesh, p0.source)
    h1 = health.check_part(p1, s, orig=p0, log=lambda *_: None)
    for i in h1.issues:
        if i.is_new or i.kind in ("新增环", "体积变化"):
            res.problems.append(_T('体检：{i_kind} {i_verdict}').format(i_kind=_T(i.kind), i_verdict=i.verdict))
    if h1.compare:
        c = h1.compare
        res.notes.append(_T('体积 {0:.1f} → {1:.1f} mm³（{2:+.2f}%），改动面积 {3:.1f} mm²，最大位移 {4:.2f} mm，环 {5} → {6}').format(c['vol0'], c['vol1'], c['dvol'], c['changed_area'], c['max_move'], c['genus0'], c['genus1']))
    s2 = core.Settings(**{**s.__dict__, "workers": 1})
    before_cache = {} if before_cache is None else before_cache
    found = []
    for nb in neighbors:
        if nb.name not in before_cache:
            before_cache[nb.name] = core._check_pair(p0, nb, s2)[0]
        before = before_cache[nb.name]
        after, _ = core._check_pair(p1, nb, s2)
        nb_new = _new_bads(before, after, s.unit_scale)
        b0, b1 = len(_bad_regions(before)), len(_bad_regions(after))
        if nb_new:
            res.problems.append(_T('和 {nb_name}：新增不合格 {0} 项：').format(len(nb_new), nb_name=nb.name) +
                                _T('；').join(f"{_T(x.kind)} {x.verdict}" for x in nb_new[:3]))
        else:
            res.notes.append(_T('和 {nb_name}：没有新增不合格项（改前 {b0} 项 / 改后 {b1} 项）').format(nb_name=nb.name, b0=b0, b1=b1))
        log(_T('   复查 {nb_name}：不合格 {b0} → {b1}，新增 {0}').format(len(nb_new), nb_name=nb.name, b0=b0, b1=b1))
        found += [(nb, x) for x in nb_new]
    res.health = h1
    return found


def thicken_checked(part, neighbors, s, ts, log=print, rounds=3):
    """增厚 → 复查装配和公差 → 新出现不合格的地方把位移收回 → 再复查，直到没有新问题或到轮数上限。"""
    res = thicken(part, neighbors, s, ts, log=log)
    V0 = np.asarray(part.mesh.vertices, float)
    cache = {}
    for r in range(rounds + 1):
        log(_T('复查第 {0} 次…').format(r + 1))
        bad = verify(res, neighbors, s, log=log, before_cache=cache)
        if not bad or r == rounds:
            if bad:
                res.problems.append(_T('自动修改 {rounds} 轮后仍有 {0} 项新增不合格，请人工处理').format(len(bad), rounds=rounds))
            break
        # 在每个新问题中心附近把位移按距离渐变收回（R 内全收回，2R 外不动）
        V1 = np.asarray(res.new_mesh.vertices, float)
        D = V1 - V0
        C = np.array([np.asarray(x.center) * s.unit_scale for _, x in bad])
        R = 1.5 * (r + 1)
        dist, _ = cKDTree(C).query(V0)
        x = np.clip((dist - R) / R, 0, 1)
        f = x * x * (3 - 2 * x)
        res.new_mesh = trimesh.Trimesh(V0 + D * f[:, None], part.mesh.faces, process=False)
        res.limited |= (f < 1) & (np.linalg.norm(D, axis=1) > 1e-4)
        log(_T('   {0} 处新问题，周围 {R:.1f} mm 内收回位移后再查').format(len(bad), R=R))
    V1 = np.asarray(res.new_mesh.vertices)
    N1 = np.asarray(core._angle_vertex_normals(res.new_mesh))
    h = float(np.median(part.mesh.edges_unique_length))
    res.thick1 = t1 = health.thickness_at(V1, N1, V1, N1, ts.target * 1.6, h)
    res.disp = mv = np.linalg.norm(V1 - V0, axis=1)
    m = part.mesh
    va = np.zeros(len(V0))
    np.add.at(va, m.faces.ravel(), np.repeat(m.area_faces / 3.0, 3))
    T = ts.target
    front = res.role == 1
    res.stats.update(
        thin_after=float(va[np.isfinite(t1) & (t1 < T)].sum()),
        short_area=float(va[(res.role != 0) & np.isfinite(t1) & (t1 < T - 0.05)].sum()),
        moved_verts=int((mv > 1e-4).sum()), max_push=float(mv.max()) if len(mv) else 0.0,
        front_moved_area=float(va[front & (mv > 1e-3)].sum()),
        front_moved_max=float(mv[front].max()) if front.any() else 0.0)
    return res


def find_neighbors(part, parts, reach=2.0):
    """和 part 距离 reach 以内的其他零件。"""
    m = part.mesh
    lo, hi = m.bounds[0] - reach, m.bounds[1] + reach
    tree = cKDTree(np.asarray(m.vertices))
    out = []
    for p in parts:
        if p is part:
            continue
        v = np.asarray(p.mesh.vertices)
        sel = v[np.all((v >= lo) & (v <= hi), 1)]
        if len(sel) == 0:
            continue
        if len(sel) > 200_000:
            sel = sel[np.random.default_rng(0).choice(len(sel), 200_000, replace=False)]
        dd, _ = tree.query(sel, distance_upper_bound=reach)
        if np.isfinite(dd).any():
            out.append(p)
    return out


def write_obj_same_order(src_obj, mesh_vertices, out_path, unit_scale=1.0):
    """按原 OBJ 的顶点顺序写回新坐标（面、组、UV 等其余行原样保留）。
    要求零件是整个文件（顶点数一致），否则返回 False。"""
    with open(src_obj, "rb") as f:
        lines = f.read().split(b"\n")
    vi = [i for i, l in enumerate(lines) if l[:2] == b"v "]
    if len(vi) != len(mesh_vertices):
        return False
    V = np.asarray(mesh_vertices) / unit_scale
    for k, i in enumerate(vi):
        rest = lines[i].split()[4:]       # 顶点色（#MRGB 之外的 v x y z r g b）原样保留
        lines[i] = b"v %.6f %.6f %.6f" % tuple(V[k]) + (b" " + b" ".join(rest) if rest else b"")
    with open(out_path, "wb") as f:
        f.write(b"\n".join(lines))
    return True


# --------------------------------------------------------------------------- #
# 界面 / 报告 / 导出
# --------------------------------------------------------------------------- #
def summary_lines(res: ThickenResult):
    st = res.stats
    ln = [_T('目标厚度以下的面积 {0:.1f} → {1:.1f} mm²；正面 {2:.1f}、背面 {3:.1f}、分不清 {4:.1f} mm²').format(st['thin_before'], st['thin_after'], st['front_area'], st['back_area'], st['unsure_area']),
          _T('推动 {0:,} 个顶点，最多 {1:.2f} mm；正面往外补了 {2:.1f} mm²（最多 {3:.2f} mm）').format(st['moved_verts'], st['max_push'], st['front_moved_area'], st['front_moved_max']),
          _T('推完仍不够厚 {0:.1f} mm²（顶到相邻零件 / 翻面 / 布边渐变区）').format(st['short_area'])]
    return ln


def summary_html(res: ThickenResult, C):
    txt = "<br>".join(summary_lines(res))
    if res.problems:
        txt += _T("<br><span style='color:{0}'>问题：</span>").format(C['bad']) + _T('；').join(res.problems)
    if res.notes:
        txt += _T('<br>备注：') + _T('；').join(res.notes)
    return txt


def report_text(res: ThickenResult):
    out = [f"THICKEN\t{res.part.name}"] + ["  " + l for l in summary_lines(res)]
    out += ["PROBLEM\t" + p for p in res.problems] + ["NOTE\t" + n for n in res.notes]
    return "\n".join(out)


def export(res: ThickenResult, folder, s: core.Settings):
    """导出增厚后的零件。原件是整份 OBJ 时按原顶点顺序只改 v 行（ZBrush 可同拓扑导回）；否则另存 OBJ。"""
    import os
    os.makedirs(folder, exist_ok=True)
    base = res.part.name.replace("/", "_").replace("#", "_")
    out = os.path.join(folder, _T('{base}_增厚.obj').format(base=base))
    src = res.part.source or ""
    if src.lower().endswith(".obj") and os.path.exists(src) and \
            write_obj_same_order(src, res.new_mesh.vertices, out, s.unit_scale):
        return [out]
    m = res.new_mesh.copy()
    m.apply_scale(1.0 / s.unit_scale)
    m.export(out)
    return [out]
