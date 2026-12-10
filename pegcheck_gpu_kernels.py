# -*- coding: utf-8 -*-
"""GPU 子进程里用的算法（只在 pegcheck_gpu 的子进程里 import）。

射线求交：
  CPU 版（pegcheck_undercut._ray_t）每换一个方向都要把全部三角形投影、重新分格排序；
  倒扣搜索要试几百个方向，桩位穿出要按 400 个方向分组，大部分时间花在这一步。
  GPU 版对每个挡面网格只建一次 BVH（和方向无关，按莫顿码排序 + 隐式完全二叉树，numpy 几十毫秒），
  之后任意方向、每个点自己的方向都在一次派发里算完。
判定规则和 CPU 版一致：只算迎面三角形（法线·方向 < -0.02；exits 时为背面 > 0.02），
交点距离 > after（默认 1e-6）取最近，碰不到为 inf。
"""
from pegcheck_i18n import _T
import numpy as np

LEAF = 4
INF = 3.0e38

RAY_SRC = """#version 430
layout(local_size_x=64) in;
layout(std430, binding=0) readonly buffer Nodes { vec4 nodes[]; };     // 每个节点 2 个：min, max
layout(std430, binding=1) readonly buffer Tris  { vec4 tris[]; };      // 每个三角形 4 个：a, b, c, 法线
layout(std430, binding=2) readonly buffer Org   { vec4 org[]; };       // xyz = 起点, w = after
layout(std430, binding=3) readonly buffer Dir   { vec4 dirs[]; };      // xyz = 方向
layout(std430, binding=4) writeonly buffer Out  { float hit[]; };
uniform int u_base;
uniform int u_n;
uniform int u_leaf0;       // 第一个叶子节点的编号
uniform int u_onedir;      // 1 = 所有点同一个方向（dirs[0]）
uniform float u_sign;      // 迎面 -1（法线·方向 < -0.02），出面 +1
const int LEAF = 4;

void main() {
    int i = int(gl_GlobalInvocationID.x) + u_base;
    if (i >= u_n) return;
    vec3 o = org[i].xyz;
    float after = org[i].w;
    vec3 d = (u_onedir == 1) ? dirs[0].xyz : dirs[i].xyz;
    vec3 inv = 1.0 / d;                  // 分量为 0 时得到 inf，slab 测试仍然正确
    float best = 3.0e38;
    int stack[64];
    int sp = 0;
    stack[sp++] = 0;
    while (sp > 0) {
        int n = stack[--sp];
        vec3 lo = nodes[2 * n].xyz, hi = nodes[2 * n + 1].xyz;
        if (lo.x > hi.x) continue;                       // 空节点（补齐用）
        vec3 t0 = (lo - o) * inv, t1 = (hi - o) * inv;
        vec3 tmn = min(t0, t1), tmx = max(t0, t1);
        float a = max(max(tmn.x, tmn.y), max(tmn.z, after - 1e-4));
        float b = min(min(tmx.x, tmx.y), min(tmx.z, best));
        if (a > b + 1e-5) continue;
        if (n >= u_leaf0) {
            int base = (n - u_leaf0) * LEAF;
            for (int k = 0; k < LEAF; k++) {
                int t = (base + k) * 4;
                vec3 nn = tris[t + 3].xyz;
                if (u_sign * dot(nn, d) <= 0.02) continue;
                vec3 p0 = tris[t].xyz, e1 = tris[t + 1].xyz - p0, e2 = tris[t + 2].xyz - p0;
                vec3 pv = cross(d, e2);
                float det = dot(e1, pv);
                if (abs(det) < 1e-20) continue;
                float id = 1.0 / det;
                vec3 tv = o - p0;
                float u = dot(tv, pv) * id;
                if (u < -1e-6 || u > 1.0 + 1e-6) continue;
                vec3 qv = cross(tv, e1);
                float v = dot(d, qv) * id;
                if (v < -1e-6 || u + v > 1.0 + 1e-6) continue;
                float tt = dot(e2, qv) * id;
                if (tt > after && tt < best) best = tt;
            }
        } else {
            stack[sp++] = 2 * n + 1;
            stack[sp++] = 2 * n + 2;
        }
    }
    hit[i] = best;
}
"""


def _morton(c):
    """c: (n,3) in [0,1] -> 30 位莫顿码"""
    q = np.clip((c * 1023).astype(np.int64), 0, 1023)

    def spread(x):
        x = (x | (x << 16)) & 0x030000FF
        x = (x | (x << 8)) & 0x0300F00F
        x = (x | (x << 4)) & 0x030C30C3
        x = (x | (x << 2)) & 0x09249249
        return x
    return (spread(q[:, 0]) << 2) | (spread(q[:, 1]) << 1) | spread(q[:, 2])


def build_bvh(tri, fn, shift):
    """tri (T,3,3) float64，fn (T,3)。返回 (nodes float32 (2*nnode,4), tris float32 (4*nleafslots,4), leaf0)。
    坐标减去 shift 后转 float32（零件坐标几百 mm，float32 精度约 3e-5mm，足够）。"""
    tri = np.asarray(tri, np.float64) - shift
    fn = np.asarray(fn, np.float64)
    T = len(tri)
    cen = tri.mean(axis=1)
    lo, hi = cen.min(0), cen.max(0)
    order = np.argsort(_morton((cen - lo) / np.maximum(hi - lo, 1e-9)), kind="stable")
    nleaf = max(1, -(-T // LEAF))
    L = 1
    while L < nleaf:
        L *= 2
    slots = L * LEAF
    tris = np.zeros((slots, 4, 4), np.float32)
    tris[:T, :3, :3] = tri[order]
    tris[:T, 3, :3] = fn[order]                        # 补齐的三角形法线为 0，永远不算迎面
    tmin = np.full((slots, 3), np.inf)
    tmax = np.full((slots, 3), -np.inf)
    tmin[:T] = tri[order].min(axis=1)
    tmax[:T] = tri[order].max(axis=1)
    bmin = tmin.reshape(L, LEAF, 3).min(axis=1)
    bmax = tmax.reshape(L, LEAF, 3).max(axis=1)
    levels = [(bmin, bmax)]
    while len(levels[-1][0]) > 1:
        a, b = levels[-1]
        levels.append((np.minimum(a[0::2], a[1::2]), np.maximum(b[0::2], b[1::2])))
    nmin = np.vstack([l[0] for l in reversed(levels)])      # 堆序：根在 0，节点 n 的孩子是 2n+1, 2n+2
    nmax = np.vstack([l[1] for l in reversed(levels)])
    pad = 1e-4                                              # 包围盒略放大，抵消 float32 舍入
    nodes = np.zeros((len(nmin), 2, 4), np.float32)
    empty = ~np.isfinite(nmin[:, 0])
    nodes[:, 0, :3] = np.where(empty[:, None], 1.0, nmin - pad)
    nodes[:, 1, :3] = np.where(empty[:, None], -1.0, nmax + pad)
    return nodes.reshape(-1, 4), tris.reshape(-1, 4), L - 1


class _MeshCache:
    def __init__(self, gl, limit_bytes=1_500_000_000):
        self.gl, self.limit, self.items = gl, limit_bytes, {}

    def get(self, key):
        it = self.items.pop(key, None)
        if it is not None:
            self.items[key] = it          # 最近用过的放到最后
        return it

    def put(self, key, tri, fn):
        GL = self.gl.GL
        shift = (np.asarray(tri).reshape(-1, 3).min(0) + np.asarray(tri).reshape(-1, 3).max(0)) / 2
        nodes, tris, leaf0 = build_bvh(tri, fn, shift)
        import ctypes
        bufs = []
        for arr in (nodes, tris):
            b = GL.glGenBuffers(1)
            GL.glBindBuffer(GL.GL_SHADER_STORAGE_BUFFER, b)
            GL.glBufferData(GL.GL_SHADER_STORAGE_BUFFER, arr.nbytes, ctypes.c_void_p(arr.ctypes.data), GL.GL_STATIC_DRAW)
            bufs.append(b)
        it = dict(bufs=bufs, leaf0=leaf0, shift=shift, nbytes=nodes.nbytes + tris.nbytes)
        self.items[key] = it
        while sum(v["nbytes"] for v in self.items.values()) > self.limit and len(self.items) > 1:
            k0 = next(iter(self.items))
            old = self.items.pop(k0)
            GL.glDeleteBuffers(2, np.array(old["bufs"], np.uint32))
        return it


def op_ray(gl, params, tri, fn, pts, dirs, after):
    """params: key（网格缓存号）, exits。tri/fn 为 None 表示子进程已有这个网格。
    pts (n,3)；dirs (3,) 或 (n,3)；after (n,) 或 None。返回 (hit float64,)。"""
    cache = gl.__dict__.setdefault("mesh_cache", _MeshCache(gl))
    it = cache.get(params["key"])
    if it is None:
        if tri is None:
            raise KeyError("mesh-missing")
        it = cache.put(params["key"], tri, fn)
    GL = gl.GL
    n = len(pts)
    if n == 0:
        return (np.zeros(0),)
    org = np.empty((n, 4), np.float32)
    org[:, :3] = np.asarray(pts, np.float64) - it["shift"]
    org[:, 3] = 1e-6 if after is None else np.asarray(after, np.float64)
    dirs = np.asarray(dirs, np.float64)
    one = dirs.ndim == 1
    d4 = np.zeros((1 if one else n, 4), np.float32)
    d4[:, :3] = dirs.reshape(-1, 3)
    GL.glBindBufferBase(GL.GL_SHADER_STORAGE_BUFFER, 0, it["bufs"][0])
    GL.glBindBufferBase(GL.GL_SHADER_STORAGE_BUFFER, 1, it["bufs"][1])
    gl.ssbo(2, org)
    gl.ssbo(3, d4)
    out = np.empty(n, np.float32)
    ob = gl.ssbo(4, out)
    prog = gl.program("ray", RAY_SRC)
    gl.run(prog, n, {"u_leaf0": ("i", it["leaf0"]), "u_onedir": ("i", 1 if one else 0),
                     "u_sign": ("f", 1.0 if params.get("exits") else -1.0)},
           cost_per_item=400.0)
    gl.read(ob, out)
    hit = out.astype(np.float64)
    hit[hit > 1e37] = np.inf
    return (hit,)


OPS = {"ray": op_ray}


def ray_reference(pts, dirs, tri, fn, exits=False, after=None):
    """CPU 暴力版（只给自检用，点和三角形都要少）。"""
    pts = np.asarray(pts, float)
    dirs = np.broadcast_to(np.asarray(dirs, float), pts.shape)
    out = np.full(len(pts), np.inf)
    a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
    e1, e2 = b - a, c - a
    for i in range(len(pts)):
        d = dirs[i]
        face = (fn @ d > 0.02) if exits else (fn @ d < -0.02)
        pv = np.cross(d, e2)
        det = np.einsum("ij,ij->i", e1, pv)
        with np.errstate(divide="ignore", invalid="ignore"):
            idet = 1.0 / det
            tv = pts[i] - a
            u = np.einsum("ij,ij->i", tv, pv) * idet
            qv = np.cross(tv, e1)
            v = (qv @ d) * idet
            t = np.einsum("ij,ij->i", e2, qv) * idet
        thr = 1e-6 if after is None else after[i]
        ok = face & (np.abs(det) > 1e-20) & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > thr)
        if ok.any():
            out[i] = t[ok].min()
    return out


def selftest(gl):
    """小例子和 CPU 对拍：编译、BVH、派发、读回全链路都走一遍。不一致就抛异常（主进程会改用 CPU）。"""
    import trimesh
    m = trimesh.creation.icosphere(subdivisions=3, radius=5.0)
    m.apply_translation([120.0, -40.0, 75.0])
    tri, fn = m.triangles, m.face_normals
    rng = np.random.default_rng(7)
    pts = m.vertices.mean(0) + rng.normal(size=(500, 3)) * 8
    dirs = rng.normal(size=(500, 3))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    for exits in (False, True):
        ref = ray_reference(pts, dirs, tri, fn, exits)
        got = op_ray(gl, {"key": -1, "exits": exits}, tri, fn, pts, dirs, None)[0]
        gl.free()
        fin = np.isfinite(ref)
        bad = (np.isfinite(got) != fin).sum()
        err = np.abs(got[fin & np.isfinite(got)] - ref[fin & np.isfinite(got)]).max(initial=0)
        if bad > 2 or err > 1e-3:
            raise RuntimeError(_T('GPU 自检结果和 CPU 不一致（{bad} 个命中不同，最大误差 {err:.2g}mm）').format(bad=bad, err=err))
    gl.mesh_cache.items.pop(-1, None)
