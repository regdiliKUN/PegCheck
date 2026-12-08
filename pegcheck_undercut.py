"""倒扣检测：两个装好位置的零件，能不能沿某一个直线方向分开（= 反过来能不能直线装进去）。

判定方法：A 沿方向 d 移动时，A 表面的点沿 d 发射线撞到 B 的迎面（或反过来 B 的点沿 -d 撞到 A）
就算被挡住。点先沿自身法线向内收 allow，所以贴合面、零间隙的滑动面不会误报，
只有“挡住的深度超过 allow”才算。搜索很多方向，一个都走不通 = 倒扣。

局限：只考虑直线平移（不考虑旋转着装、软胶掰一下装），只看这两个零件之间。
"""
import numpy as np
from scipy.spatial import cKDTree
import pegcheck_gpu as gpu

SCREEN_POINTS = 2500      # 粗筛时每一侧抽多少个点
CHECK_POINTS = 30000      # 复核时每一侧最多用多少个点


class _Side:
    """一个零件：配合区附近网格上的采样点（点要密），加上用来挡射线的三角形（可以用简化网格）。"""

    def __init__(self, mesh, rng, obstacle=None):
        v = np.asarray(mesh.vertices, float)
        area = np.bincount(mesh.faces.ravel(), np.repeat(mesh.area_faces / 3.0, 3), len(v))
        idx = np.nonzero(area > 0)[0]
        if len(idx) > CHECK_POINTS:
            total = area.sum()
            idx = np.sort(rng.choice(idx, CHECK_POINTS, replace=False))
            area = area * (total / max(area[idx].sum(), 1e-12))
        self.ids = idx                                  # 在局部网格里的顶点号
        self.v = v[idx]
        self.n = np.asarray(mesh.vertex_normals, float)[idx]
        self.area = area[idx]
        obstacle = mesh if obstacle is None else obstacle
        self.tri = np.asarray(obstacle.triangles, float)
        self.fn = np.asarray(obstacle.face_normals, float)
        m = min(SCREEN_POINTS, len(idx))
        self.sub = rng.choice(len(idx), m, replace=False) if m < len(idx) else np.arange(len(idx))
        self.sub_scale = self.area.sum() / max(self.area[self.sub].sum(), 1e-12)


def _basis(d):
    t = np.array([1.0, 0, 0]) if abs(d[0]) < 0.9 else np.array([0, 1.0, 0])
    u = np.cross(d, t)
    u /= np.linalg.norm(u)
    return u, np.cross(d, u)


def _ray_t(pts, d, tri, fn, exits=False, after=None, chunk=2_000_000):
    """每个点沿 d 前进碰到的第一个迎面（exits=True 时为背面）三角形的距离，碰不到为 inf。
    after：只算距离大于它的交点。在垂直于 d 的平面上用网格查找。
    GPU 加速打开且可用时在显卡上算（同一个 tri 数组只建一次 BVH），否则走下面的 CPU 版。"""
    g = gpu.ray_t(pts, d, tri, fn, exits=exits, after=after)
    if g is not None:
        return g
    hit = np.full(len(pts), np.inf)
    front = (fn @ d > 0.02) if exits else (fn @ d < -0.02)   # 迎面：从外面进入对方实体
    if not front.any() or not len(pts):
        return hit
    u, v = _basis(d)
    basis = np.stack([u, v, d])
    P = pts @ basis.T
    T = tri[front] @ basis.T
    lo, hi = T[:, :, :2].min(1), T[:, :, :2].max(1)
    top = T[:, :, 2].max(1)
    plo, phi = P[:, :2].min(0), P[:, :2].max(0)
    keep = np.all((hi >= plo) & (lo <= phi), axis=1) & (top > P[:, 2].min())
    if not keep.any():
        return hit
    T, lo, hi, top = T[keep], lo[keep], hi[keep], top[keep]
    origin = plo
    cell = max(float(np.median((hi - lo).max(1))) * 1.5, float((phi - plo).max()) / 600, 1e-3)
    ncell = np.floor((phi - origin) / cell).astype(np.int64) + 1
    c0 = np.clip(np.floor((lo - origin) / cell).astype(np.int64), 0, ncell - 1)
    c1 = np.clip(np.floor((hi - origin) / cell).astype(np.int64), 0, ncell - 1)
    wh = c1 - c0 + 1
    cnt = wh[:, 0] * wh[:, 1]
    ti = np.repeat(np.arange(len(T)), cnt)
    off = np.arange(cnt.sum()) - np.repeat(np.cumsum(cnt) - cnt, cnt)
    cid = (c0[ti, 0] + off // wh[ti, 1]) * ncell[1] + c0[ti, 1] + off % wh[ti, 1]
    order = np.argsort(cid, kind="stable")
    cid, ti = cid[order], ti[order]
    start = np.searchsorted(cid, np.arange(ncell[0] * ncell[1] + 1))

    pc = np.floor((P[:, :2] - origin) / cell).astype(np.int64)
    pk = pc[:, 0] * ncell[1] + pc[:, 1]
    n = start[pk + 1] - start[pk]
    cum = np.concatenate([[0], np.cumsum(n)])
    i = 0
    while i < len(P):
        j = max(i + 1, int(np.searchsorted(cum, cum[i] + chunk, side="right")) - 1)
        j = min(j, len(P))
        m = n[i:j]
        total = int(m.sum())
        if total:
            pi = np.repeat(np.arange(i, j), m)
            k = np.arange(total) - np.repeat(np.cumsum(m) - m, m) + np.repeat(start[pk[i:j]], m)
            t = ti[k]
            ok = top[t] > P[pi, 2]
            pi, t = pi[ok], t[ok]
            a, b, c = T[t, 0], T[t, 1], T[t, 2]
            p = P[pi]
            e1, e2, w = b[:, :2] - a[:, :2], c[:, :2] - a[:, :2], p[:, :2] - a[:, :2]
            den = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
            den = np.where(np.abs(den) < 1e-14, np.inf, den)
            s = (w[:, 0] * e2[:, 1] - w[:, 1] * e2[:, 0]) / den
            r = (e1[:, 0] * w[:, 1] - e1[:, 1] * w[:, 0]) / den
            inside = (s >= -1e-9) & (r >= -1e-9) & (s + r <= 1 + 1e-9) & np.isfinite(den)
            z = a[:, 2] + s * (b[:, 2] - a[:, 2]) + r * (c[:, 2] - a[:, 2])
            t = z - p[:, 2]
            ok = inside & (t > (1e-6 if after is None else after[pi]))
            np.minimum.at(hit, pi[ok], t[ok])
        i = j
    return hit


def _blocked(A, B, d, allow, sub=False):
    """返回 (挡住面积 mm², A 上被挡的点号, B 上被挡的点号)。sub=True 只用抽样点（粗筛）。
    只看朝着移动方向（或与之平行）的面：背向移动方向的点前面是自己的实体，不可能先碰到对方，
    挡住的话会在它前面那层朝前的面上被测到。"""
    out, area = [], 0.0
    for me, other, dd in ((A, B, d), (B, A, -d)):
        idx = me.sub if sub else np.arange(len(me.v))
        idx = idx[me.n[idx] @ dd > -0.02]
        pts = me.v[idx] - me.n[idx] * allow
        h = idx[np.isfinite(_ray_t(pts, dd, other.tri, other.fn))]
        area += float(me.area[h].sum()) * (me.sub_scale if sub else 1.0)
        out.append(h)
    return area, out[0], out[1]


def _sphere(n):
    i = np.arange(n) + 0.5
    z = 1 - 2 * i / n
    r = np.sqrt(1 - z * z)
    t = np.pi * (1 + 5 ** 0.5) * i
    return np.stack([r * np.cos(t), r * np.sin(t), z], axis=1)


def _around(d, deg, n=8):
    u, v = _basis(d)
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    out = d + np.tan(np.radians(deg)) * (np.cos(a)[:, None] * u + np.sin(a)[:, None] * v)
    return out / np.linalg.norm(out, axis=1, keepdims=True)


def find_pull(A, B, axes, allow, min_area):
    """找 A 能拔出的方向。返回 (找到的方向或 None, 最好的方向, 该方向挡住面积)。"""
    seeds = []
    for a in list(axes) + list(np.eye(3)):
        a = np.asarray(a, float)
        n = np.linalg.norm(a)
        if n > 0:
            seeds += [a / n, -a / n]
    scored = []

    def full(d):
        area = _blocked(A, B, d, allow)[0]
        scored.append((area, d))
        return area < min_area

    # 1) 桩轴 / 世界轴：绝大多数正常零件在这一步就通过
    quick = sorted(((_blocked(A, B, d, allow, sub=True)[0], k) for k, d in enumerate(seeds)))
    for area, k in quick[:4]:
        if full(seeds[k]):
            return seeds[k], seeds[k], scored[-1][0]
    # 2) 全方向粗筛
    cand = np.vstack([seeds, _sphere(240)])
    rough = np.array([_blocked(A, B, d, allow, sub=True)[0] for d in cand])
    for k in np.argsort(rough)[:6]:
        if full(cand[k]):
            return cand[k], cand[k], scored[-1][0]
    # 3) 在最好的几个方向附近细找（长桩配小间隙时，可行角度只有 1° 左右）
    starts = [d for _, d in sorted(scored, key=lambda t: t[0])[:2]]
    for d0 in starts:
        best = _blocked(A, B, d0, allow)[0]
        for deg in (5.0, 2.0, 0.8, 0.3):
            ring = _around(d0, deg)
            sc = [_blocked(A, B, d, allow, sub=True)[0] for d in ring]
            for k in np.argsort(sc)[:3]:
                area = _blocked(A, B, ring[k], allow)[0]
                scored.append((area, ring[k]))
                if area < min_area:
                    return ring[k], ring[k], area
                if area < best:
                    best, d0 = area, ring[k]
    # 候选：挡住面积最小的几个方向 + 桩轴/世界轴（多数倒扣沿桩轴装最省事），后面按要削的量挑
    cands = [d for _, d in sorted(scored, key=lambda t: t[0])[:3]] + seeds[:2 * max(1, len(axes))]
    area, d = min(scored, key=lambda t: t[0])
    return None, cands, area


def hook_depth(A, B, d, ia, ib, allow, distance, max_pts=800, steps=48):
    """沿 d 强行移动时，被挡住的点插进对方实体最深多少 mm（≈ 要削掉的量）。
    distance(side, pts) 返回点到该零件表面的距离。"""
    best = allow
    rng = np.random.default_rng(1)
    for me, other, dd, idx in ((A, B, d, ia), (B, A, -d, ib)):
        if not len(idx):
            continue
        if len(idx) > max_pts:
            idx = rng.choice(idx, max_pts, replace=False)
        pts = me.v[idx] - me.n[idx] * allow
        t0 = _ray_t(pts, dd, other.tri, other.fn)
        ok = np.isfinite(t0)
        pts, t0 = pts[ok], t0[ok]
        if not len(pts):
            continue
        t1 = _ray_t(pts, dd, other.tri, other.fn, exits=True, after=t0)
        t1 = np.where(np.isfinite(t1), np.minimum(t1, t0 + 10.0), t0 + 0.5)
        f = (np.arange(steps) + 0.5) / steps
        samples = pts[:, None, :] + dd * (t0[:, None] + (t1 - t0)[:, None] * f)[:, :, None]
        dist = distance(other, samples.reshape(-1, 3))
        deep = np.where(np.isfinite(dist), dist, 0.0).reshape(len(pts), steps).max(1)   # 退化三角形会给 NaN
        best = max(best, float(np.percentile(deep, 98)) + allow)
    return best


def check(mesh_a, mesh_b, axes, closest, allow=0.05, min_area=0.1, solid_a=None, solid_b=None):
    """mesh_a / mesh_b：两个零件配合区附近的网格（mm）。
    closest(mesh, pts) 返回各点到网格表面的距离。solid_a / solid_b：完整零件（可简化），用来挡射线。
    返回 dict(free=bool, dir=A 拔出方向, depth=倒扣量, area=挡住面积, a_idx=A 上要标记的顶点, center=位置)。"""
    rng = np.random.default_rng(0)
    A, B = _Side(mesh_a, rng, solid_a), _Side(mesh_b, rng, solid_b)
    free, d, area = find_pull(A, B, axes, allow, min_area)
    if free is not None:
        return dict(free=True, dir=free, depth=0.0, area=area)
    def distance(side, pts):
        return closest(mesh_a if side is A else mesh_b, pts)
    best = None
    for c in d:                                   # 选沿它装入要削得最少的方向
        area_c, ia_c, ib_c = _blocked(A, B, c, allow)
        if area_c < min_area:
            continue
        depth_c = hook_depth(A, B, c, ia_c, ib_c, allow, distance)
        if best is None or depth_c < best[0] - 1e-3:
            best = (depth_c, c, area_c, ia_c, ib_c)
    depth, d, area, ia, ib = best
    pts = np.vstack([A.v[ia], B.v[ib]])
    w = np.concatenate([A.area[ia], B.area[ib]])
    tree = cKDTree(A.v)
    if len(ib):                                   # B 侧被挡的点也映射到 A 上，3D 里能看到位置
        near = tree.query(B.v[ib], k=1)[1]
        ia = np.union1d(ia, near)
    # 计算只用了抽样点；显示时把网格每个顶点按最近的抽样点标记，连成完整的一片
    mark = np.zeros(len(A.v), bool)
    mark[ia] = True
    allv = np.asarray(mesh_a.vertices, float)
    alln = np.asarray(mesh_a.vertex_normals, float)
    spacing = 2.5 * np.sqrt(A.area.sum() / max(len(A.v), 1))
    dist, nn = tree.query(allv, k=1, distance_upper_bound=max(spacing, 1e-6))
    ok = np.isfinite(dist)
    sel = np.zeros(len(allv), bool)
    sel[ok] = mark[nn[ok]]
    ia = np.nonzero(sel & (alln @ d > -0.02))[0]
    center = np.average(pts, axis=0, weights=np.maximum(w, 1e-12))
    return dict(free=False, dir=d, depth=float(depth), area=float(area), a_idx=ia, center=center)
