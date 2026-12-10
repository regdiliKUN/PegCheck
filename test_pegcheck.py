# -*- coding: utf-8 -*-
"""回归测试：python test_pegcheck.py
1. 测试零件（make_samples.py 生成，间隙已知）必须测得准
2. 合成的“干扰”几何不能被当成桩/干涉：两片波浪面靠在一起、开放网格的薄边
3. 可选：Lan 手办人工复查过的结论（有 D:\\pegcheck_test\\export 时才跑）
"""
import os
import sys

os.environ.setdefault("PEGCHECK_LANG", "zh")   # 用例按中文结论文字判断

import numpy as np
import trimesh

import pegcheck_core as c
from pegcheck_i18n import zh

HERE = os.path.dirname(os.path.abspath(__file__))
FAILS = []


def check(cond, msg):
    print(("  OK   " if cond else "  FAIL ") + msg)
    if not cond:
        FAILS.append(msg)


def regions(results):
    return {(pr.a.name, pr.b.name, f"{r.kind}{r.index}"): r for pr in results for r in pr.regions}


def test_samples():
    print("[1] 测试零件")
    if not os.path.exists(os.path.join(HERE, "samples", "身体.stl")):
        import runpy
        runpy.run_path(os.path.join(HERE, "make_samples.py"))
    s = c.Settings(workers=1)
    parts = c.load_parts([os.path.join(HERE, "samples", "身体.stl"), os.path.join(HERE, "samples", "头部.stl")],
                         s, log=lambda m: None)
    res = c.check_all(parts, s, log=lambda m: None)
    pegs = sorted(res[0].pegs, key=lambda r: r.center[0])
    check(len(pegs) == 3, f"找到 3 个桩位（实际 {len(pegs)}）")
    by_gap = sorted(pegs, key=lambda r: r.gap_mean)
    ok, tight, loose = by_gap[1], by_gap[0], by_gap[2]
    check(abs(ok.gap_mean - 0.15) < 0.01 and ok.level == "ok", f"Ø4 桩单边 0.15 判合适（{ok.gap_mean:.3f} {ok.verdict}）")
    check("干涉" in zh(tight.verdict) and abs(tight.ecc - 0.10) < 0.02, f"偏心孔判干涉+偏心 0.10（{tight.verdict}）")
    check(abs(loose.gap_mean - 0.30) < 0.01 and "过松" in zh(loose.verdict), f"方桩 0.30 判过松（{loose.verdict}）")
    check(all(r.end_gap is not None and abs(r.end_gap - 0.6) < 0.02 for r in pegs), "端部间隙都是 0.6")
    flat = [r for r in res[0].regions if r.kind == "贴合面" and r.level == "bad"]
    check(not flat, "平整贴合面不报不合格")


def test_wavy_surfaces_not_peg():
    print("[2] 两片波浪面靠在一起 —— 不应当成桩位或干涉")
    n = 120
    x, y = np.meshgrid(np.linspace(-6, 6, n), np.linspace(-6, 6, n))
    z = 0.8 * np.sin(x * 1.3) * np.cos(y * 1.1)

    def sheet(zz, thick, flip):
        top = np.stack([x.ravel(), y.ravel(), zz.ravel()], 1)
        bot = top.copy()
        bot[:, 2] -= thick
        v = np.vstack([top, bot])
        f = []
        for i in range(n - 1):
            for j in range(n - 1):
                a, b, c_, d = i * n + j, i * n + j + 1, (i + 1) * n + j, (i + 1) * n + j + 1
                f += [[a, b, d], [a, d, c_]]
        f = np.array(f)
        faces = np.vstack([f, f[:, ::-1] + n * n])
        m = trimesh.Trimesh(v, faces[:, ::-1] if flip else faces)
        m.fix_normals()
        return m
    upper = sheet(z + 3.15, 3.0, False)      # 下表面在 z+0.15
    lower = sheet(z, 3.0, False)             # 上表面在 z
    s = c.Settings(workers=1)
    pu, pl = c.Part("上片", upper, ""), c.Part("下片", lower, "")
    res = c.check_all([pu, pl], s, log=lambda m: None)
    pegs = [r for pr in res for r in pr.pegs]
    bad = [r for pr in res for r in pr.regions if r.level == "bad"]
    check(not pegs, f"不出现桩位（实际 {len(pegs)}）")
    check(not bad, f"不出现不合格（实际 {[r.verdict for r in bad]}）")


def test_health():
    print("[4] 零件体检：薄壁 / 碎块 / 空腔 / 环 / 对比原件")
    import pegcheck_health as H
    s = c.Settings(workers=1)

    def P(name, m):
        return c.Part(name, trimesh.Trimesh(m.vertices, m.faces, process=True), "")
    plate = trimesh.creation.box((20, 20, 0.3)).subdivide_to_size(0.3)
    h = H.check_part(P("薄板", plate), s)
    th = [i for i in h.issues if i.kind == "薄壁"]
    check(th and abs(th[0].value - 0.3) < 0.05, f"0.3mm 薄板报薄壁、最薄约 0.3（{th and th[0].value}）")
    h = H.check_part(P("厚板", trimesh.creation.box((20, 20, 3)).subdivide_to_size(0.3)), s)
    check(not [i for i in h.issues if i.kind == "薄壁"], "3mm 厚板不报薄壁")
    tor = trimesh.creation.torus(10, 3, 64, 32)
    check(H.check_part(P("圆环", tor), s).genus == 1, "圆环数出 1 个环")
    box = trimesh.creation.box((10, 10, 10)).subdivide_to_size(0.5)
    frag = trimesh.creation.icosphere(2, 0.3).apply_translation([20, 0, 0])
    cav = trimesh.creation.icosphere(2, 1.5)
    cav.invert()
    h = H.check_part(P("组合", trimesh.util.concatenate([box, frag, cav])), s)
    kinds = {i.kind for i in h.issues}
    check("碎块" in kinds and "内部空腔" in kinds, f"找到碎块和内部空腔（{sorted(kinds)}）")
    # 对比：原件是实心圆盘，改动后变成圆环（中间被切穿）→ 新增环、体积减少
    disk = trimesh.creation.cylinder(13, 6, sections=64)
    h = H.check_part(P("圆盘", tor), s, orig=P("圆盘", disk))
    check(h.compare and h.compare["genus0"] == 0 and h.compare["genus1"] == 1 and h.compare["dvol"] < -10 and
          any(i.kind == "新增环" for i in h.issues), f"对比原件：新增环、体积减少（{h.compare and round(h.compare['dvol'])}）")
    # 自写 OBJ 读取：多边形组 + 四边面 + 负下标
    import tempfile
    p = os.path.join(tempfile.mkdtemp(), "q.obj")
    with open(p, "w") as f:
        f.write("v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nv 0 0 1\ng Group1\nf 1/1 2/2 3/3 4/4\ng Group2\nf -5 -4 -1\n")
    parts = c.load_parts([p], s, log=lambda m: None)
    check(len(parts) == 1 and len(parts[0].mesh.faces) == 3, f"OBJ：多边形组合并、四边面三角化、负下标（{[len(x.mesh.faces) for x in parts]}）")


def test_undercut():
    print("[5] 倒扣")
    import manifold3d as m3

    def cyl(r, z0, z1):
        return m3.Manifold.cylinder(z1 - z0, r, r, 96).translate((0, 0, z0))

    def tm(x):
        m = x.to_mesh()
        return trimesh.Trimesh(m.vert_properties[:, :3], m.tri_verts)

    def run(head, gap=0.15):
        # 桩颈半径 2，桩头半径 head；孔处处留 gap
        peg = m3.Manifold.cube((16, 16, 5)).translate((-8, -8, gap)) + cyl(2, -4, gap + 1) + cyl(head, -6, -3.9)
        hole = cyl(2 + gap, -4 + gap, 1) + cyl(head + gap, -6 - gap, -3.9 + gap)
        base = m3.Manifold.cube((20, 20, 10)).translate((-10, -10, -10)) - hole
        res = c.check_all([c.Part("桩", tm(peg), ""), c.Part("座", tm(base), "")], c.Settings(workers=1),
                          log=lambda m: None)
        return res[0], [r for r in res[0].regions if r.kind == "倒扣"]

    pr, uc = run(2.0)
    check(not uc and pr.pull and abs(abs(pr.pull[2]) - 1) < 0.01, f"直桩不报倒扣，拔出方向沿桩轴（{pr.pull}）")
    pr, uc = run(2.0, gap=0.0)
    check(not uc, "零间隙直桩不报倒扣")
    pr, uc = run(2.5)
    depth = uc[0].feats["depth"] if uc else 0
    check(uc and uc[0].level == "bad" and abs(depth - 0.35) < 0.08, f"头比孔口大 0.35 判倒扣（{depth:.2f}）")


def _tm(x):
    m = x.to_mesh()
    return trimesh.Trimesh(m.vert_properties[:, :3], m.tri_verts)


def _peg_in_dome(px, tip, gap=0.15, endgap=0.6):
    """方桩（3×3）从平面 z=4 插进球面零件（半径 8 的球切掉 z>4）。px：桩离球心的偏移，tip：桩头高度。"""
    import manifold3d as m3
    host = m3.Manifold.sphere(8, 128) - m3.Manifold.cube((40, 40, 20)).translate((-20, -20, 4))
    male = m3.Manifold.cylinder(4, 6.8, 6.8, 128).translate((0, 0, 4))
    peg = m3.Manifold.cube((3, 3, 4 - tip)).translate((px - 1.5, -1.5, tip))
    hole = m3.Manifold.cube((3 + 2 * gap, 3 + 2 * gap, 4 - tip + endgap + 1)).translate(
        (px - 1.5 - gap, -1.5 - gap, tip - endgap))
    return [c.Part("公件", _tm(male + peg), ""), c.Part("母件", _tm(host - hole), "")]


def test_pegwall():
    print("[6] 桩位穿出 / 孔壁过薄")
    def run(px, tip):
        res = c.check_all(_peg_in_dome(px, tip), c.Settings(workers=1), log=lambda m: None)
        regs = [r for pr in res for r in pr.regions]
        return ([r for r in regs if r.kind == "桩位穿出"], [r for r in regs if r.kind == "孔壁过薄"],
                [r for r in regs if r.kind == "桩位"])
    out, thin, pegs = run(0, 0)
    check(pegs and not out and not thin, f"球心处短方桩：不报穿出、不报孔壁薄（{[r.verdict for r in out + thin]}）")
    out, thin, _ = run(4, -4)
    w = thin[0].feats["wall"] if thin else None
    check(not out and thin and 0.4 < w < 0.8, f"靠边长桩：孔壁过薄，最薄约 0.53（{w}）")
    out, thin, _ = run(4, -6.5)
    o = out[0].feats["out"] if out else None
    check(out and out[0].level == "bad" and 0.8 < o < 1.8, f"桩头从球面穿出，伸出约 1.2（{o}）")
    # 原有样例不能误报
    import glob
    for fs in ([os.path.join(HERE, "samples", "身体.stl"), os.path.join(HERE, "samples", "头部.stl")],
               sorted(glob.glob(os.path.join(HERE, "samples", "倒扣示例", "*.stl")))):
        s = c.Settings(workers=1)
        res = c.check_all(c.load_parts(fs, s, log=lambda m: None), s, log=lambda m: None)
        bad = [r.verdict for pr in res for r in pr.regions if r.kind in ("桩位穿出", "孔壁过薄")]
        check(not bad, f"样例 {os.path.basename(os.path.dirname(fs[0])) if '倒扣' in fs[0] else '身体/头部'} 不误报（{bad}）")


def test_fix():
    print("[7] 倒扣自动切分修复（球嵌进方块，孔按球挖、留 0.15 间隙）")
    import manifold3d as m3
    import pegcheck_fix as fx
    import pegcheck_undercut  # noqa: F401
    ball = m3.Manifold.sphere(5, 96)
    box = m3.Manifold.cube((16, 16, 12)).translate((-8, -8, -10)) - m3.Manifold.sphere(5.15, 96)
    s = c.Settings(workers=1)
    res = c.check_all([c.Part("球", _tm(ball), "ball.stl"), c.Part("方块", _tm(box), "box.stl")], s,
                      log=lambda m: None)
    pr = res[0]
    check(any(r.kind == "倒扣" for r in pr.regions), "修复前判倒扣")
    fix = fx.plan(pr, s, log=lambda m: None)
    best = fix.best
    check(best is not None, f"找到合格方案（{[p.status for p in fix.plans]}）")
    if best is None:
        return
    n = best.normal
    check(abs(abs(n[2]) - 1) < 0.02, f"切面水平（法向 {np.round(n, 3)}）")
    check("可直线装入" in zh(best.undercut), f"复验：可直线装入（{best.undercut}）")
    check(best.wall_a is None and best.wall_b is None, "复验：没有新出现的薄壁")
    va0, va1 = best.vol_a
    vb0, vb1 = best.vol_b
    check(abs((va1 + vb1) - (va0 + vb0)) < 0.05 * (va0 + vb0), f"总体积基本不变（{va0 + vb0:.0f} → {va1 + vb1:.0f}）")
    bad = [p for p in fix.plans if p.checked and not p.ok]
    check(all(p.problems for p in bad), "不合格方案都写明了原因")
    # 输出不覆盖原件
    import tempfile
    d = tempfile.mkdtemp()
    files = fx.export(fix, best, d, s)
    check(len(files) == 3 and all(os.path.exists(f) for f in files), f"导出两件 + 对比表（{[os.path.basename(f) for f in files]}）")
    a2 = trimesh.load(files[0])
    check(a2.is_watertight, "导出的网格是封闭的")
    check(not [r for r in pr.regions if r.kind in ("桩位穿出", "孔壁过薄")], "球不是桩：不报桩位穿出 / 孔壁过薄")
    # 倒扣卡在桩本身上（桩头比孔口大）：平面切分会把桩并掉，不能给“合格”
    import glob
    fs = sorted(glob.glob(os.path.join(HERE, "samples", "倒扣示例", "*.stl")))
    res = c.check_all(c.load_parts(fs, s, log=lambda m: None), s, log=lambda m: None)
    msgs = []
    fix = fx.plan(res[0], s, log=msgs.append)
    check(fix.best is None and any("卡在桩本身" in zh(m) for m in msgs),
          f"带头的桩：不给合格方案，诊断为倒扣卡在桩上（{[p.status for p in fix.plans if p.checked]}）")


def test_gpu():
    """GPU 射线（OpenGL compute）和 CPU 对拍；模拟驱动崩溃 / 卡死时自动回落 CPU、主程序不受影响。"""
    print("[8] GPU 加速")
    import pegcheck_gpu as g
    import pegcheck_undercut as uc
    m = trimesh.creation.icosphere(subdivisions=5, radius=6.0)
    m.vertices += np.random.default_rng(2).normal(size=m.vertices.shape) * 0.02
    m.apply_translation([130.0, -20.0, 60.0])
    tri, fn = m.triangles, m.face_normals
    rng = np.random.default_rng(5)
    pts = m.centroid + rng.normal(size=(4000, 3)) * 5
    d = np.array([0.2, -0.4, 0.9]); d /= np.linalg.norm(d)

    def cpu(*a, **k):
        g.set_mode("关")
        try:
            return uc._ray_t(*a, **k)
        finally:
            g.set_mode("自动")
    g.reset()
    g.set_mode("自动")
    ref = cpu(pts, d, tri, fn)
    got = g.ray_t(pts, d, tri, fn)
    if got is None:
        print(f"  跳过对拍（{g.status()}）")
        check(np.array_equal(uc._ray_t(pts, d, tri, fn), ref), "GPU 不可用时 _ray_t 自动用 CPU 算")
    else:
        fin = np.isfinite(ref) & np.isfinite(got)
        err = float(np.abs(ref[fin] - got[fin]).max(initial=0))
        check((np.isfinite(ref) != np.isfinite(got)).sum() == 0 and err < 0.005,
              f"GPU 射线和 CPU 一致（最大误差 {err:.1e}mm，{g.status()}）")
        ref2 = cpu(pts, d, tri, fn, exits=True, after=np.where(np.isfinite(ref), ref, 0.0))
        got2 = g.ray_t(pts, d, tri, fn, exits=True, after=np.where(np.isfinite(ref), ref, 0.0))
        fin = np.isfinite(ref2) & np.isfinite(got2)
        check((np.isfinite(ref2) != np.isfinite(got2)).sum() == 0
              and float(np.abs(ref2[fin] - got2[fin]).max(initial=0)) < 0.005, "GPU 出面射线（exits/after）和 CPU 一致")
        # 整条流程：样例零件 GPU 自动 vs 关，所有区域数值一致
        fs = [os.path.join(HERE, "samples", f) for f in ("身体.stl", "头部.stl")]
        out = {}
        for mode in ("自动", "关"):
            s = c.Settings(gpu_mode=mode)
            res = c.check_all(c.load_parts(fs, s, log=lambda m: None), s, log=lambda m: None)
            out[mode] = [(pr.title, r.kind, r.index, r.level, r.gap_min, r.gap_mean, r.end_gap, r.feats.get("depth"))
                         for pr in res for r in pr.regions]
        same = len(out["自动"]) == len(out["关"]) and all(
            x[:4] == y[:4] and all((p is None and q is None) or (p is not None and q is not None and abs(p - q) < 0.005)
                                   for p, q in zip(x[4:], y[4:])) for x, y in zip(out["自动"], out["关"]))
        check(same, "样例零件：GPU 自动 / 关 结论和数值一致")
    for how in ("crash", "hang"):
        g.reset()
        g.set_mode("自动")
        old = g.TIMEOUT
        os.environ["PEGCHECK_GPU_CRASHTEST"] = how
        g.TIMEOUT = 8.0
        try:
            r = g.ray_t(pts, d, tri, fn)
            after = uc._ray_t(pts, d, tri, fn)
        finally:
            os.environ.pop("PEGCHECK_GPU_CRASHTEST", None)
            g.TIMEOUT = old
        why = g.status()
        check(r is None and np.array_equal(after, ref) and not g.enabled() and g.mode() == "自动" and "未使用" in zh(why),
              f"模拟显卡{'崩溃' if how == 'crash' else '卡死'}：主程序没事，改用 CPU（{why}）")
    g.reset()


def test_lan_review():
    exp = r"D:\pegcheck_test\export"
    if not os.path.isdir(exp):
        print("[3] 跳过 Lan 手办（没有导出文件）")
        return
    print("[3] Lan 手办人工复查结论")
    import glob
    s = c.Settings()
    parts = c.load_parts(sorted(glob.glob(os.path.join(exp, "*.obj"))), s, log=lambda m: None)
    res = c.check_all(parts, s, log=lambda m: None)
    R = regions(res)

    def find(a, b, reg):
        return R.get((a, b, reg)) or R.get((b, a, reg))
    for a, b in [("S22", "S21"), ("S20", "S22")]:
        zs = [r for pr in res if {pr.a.name, pr.b.name} == {a, b} for r in pr.pegs]
        check(zs and all("零间隙" in zh(r.verdict) for r in zs), f"{a}↔{b} 的方桩都判零间隙")
    for a, b in [("S09", "S05"), ("S09", "S07")]:
        r = find(a, b, "桩位1")
        check(r is not None and "零间隙" in zh(r.verdict), f"{a}↔{b} 桩位1 判零间隙（{r and r.verdict}）")
    r = find("S11_LeftSleeve", "S13_Cat", "其他接近区域1")
    check(r is not None and r.level == "bad", "袖口插进猫：确认干涉")
    for a, b in [("S18", "S15"), ("S15", "Lan_22_SubTools_Final")]:
        bad = [x for pr in res if {pr.a.name, pr.b.name} == {a, b} for x in pr.regions
               if x.level == "bad" and x.kind != "桩位"]
        check(not bad, f"{a}↔{b} 接缝处不误报干涉（实际 {[x.verdict for x in bad]}）")
    big = [r for pr in res for r in pr.pegs if r.diameter > 15 and r.gender != "套合"]
    check(not big, "直径很大的配合标为套合")
    n_pegs = sum(len(pr.pegs) for pr in res)
    check(24 <= n_pegs <= 30, f"桩位数量在人工核对范围内（实际 {n_pegs}，人工确认约 27）")


def test_tol():
    print("[9] 调整桩位公差：缩桩 / 扩孔都要回到目标间隙，网格保持封闭，其他地方不动")
    import pegcheck_tol as tol
    s = c.Settings(workers=1)
    parts = c.load_parts([os.path.join(HERE, "samples", "身体.stl"), os.path.join(HERE, "samples", "头部.stl")],
                         s, log=lambda m: None)
    pr = c.check_all(parts, s, log=lambda m: None)[0]
    for mode in ("缩桩", "扩孔"):
        out = tol.adjust(pr, pr.pegs, s, target=0.15, end_target=0.2, mode=mode, log=lambda m: None)
        gaps = [j.after.gap_mean for j in out.jobs if j.after is not None]
        check(len(gaps) == 3 and all(abs(g - 0.15) < 0.01 for g in gaps),
              f"{mode}：3 个桩都调到 0.15（{[round(g, 3) for g in gaps]}）")
        check(out.ok, f"{mode}：复验合格（{out.problems}）")
        for name, m in out.new_meshes.items():
            check(m.is_watertight and m.is_winding_consistent, f"{mode}：{name} 仍是封闭网格")
            old = pr.a.mesh if pr.a.name == name else pr.b.mesh
            far = np.linalg.norm(old.vertices - np.array([0, 0, 12.0]), axis=1) > 14   # 离桩位很远的顶点
            if len(m.vertices) == len(old.vertices):
                check(np.abs(m.vertices[far] - old.vertices[far]).max() < 1e-9, f"{mode}：远处顶点没动")
    out = tol.adjust(pr, pr.pegs[:1], s, target=0.15, end_target=0.8, mode="缩桩", log=lambda m: None)
    e = out.jobs[0].after.end_gap
    check(e is not None and abs(e - 0.8) < 0.03, f"桩头缩短到端部 0.8（{e}）")


def _thick_plate():
    p = trimesh.creation.box(extents=(20, 20, 0.8))
    for _ in range(5):
        p = p.subdivide()
    return trimesh.Trimesh(p.vertices, p.faces, process=True)


def _thick_box(ext, pos):
    b = trimesh.creation.box(extents=ext)
    b.apply_translation(pos)
    for _ in range(4):
        b = b.subdivide()
    return trimesh.Trimesh(b.vertices, b.faces, process=True)


def test_thicken():
    print("[10] 布料增厚：先推背面；背面顶到东西时正面补 70%；分不清正反两面各一半；复查不新增问题")
    import pegcheck_thicken as tk
    s = c.Settings()
    q = lambda *_: None
    # A：0.8mm 板，+z 是正面；下面"身体"左半离板 1.5mm（够推），右半只有 0.3mm（推不够）
    pl = _thick_plate()
    nbs = [c.Part("bodyL", _thick_box((10, 22, 4), (-5.2, 0, -3.9)), "synth"),
           c.Part("bodyR", _thick_box((10, 22, 4), (5.2, 0, -2.7)), "synth")]
    res = tk.thicken_checked(c.Part("plateA", pl, "synth"), nbs, s,
                             tk.ThickenSettings(target=1.5, view_front=(0, 0, 1)), log=q)
    V0, V1 = np.asarray(pl.vertices), np.asarray(res.new_mesh.vertices)
    mid = lambda lo, hi: (V0[:, 0] > lo) & (V0[:, 0] < hi) & (np.abs(V0[:, 1]) < 6)
    top, bot = V0[:, 2] > 0.39, V0[:, 2] < -0.39
    th = lambda sel: V1[sel & top, 2].mean() - V1[sel & bot, 2].mean()
    L, R = mid(-7, -3), mid(3, 7)
    check(np.abs(V1[top & L] - V0[top & L]).max() < 1e-6, "背面够推的地方正面一点不动")
    check(abs(th(L) - 1.5) < 0.03, f"背面够推：厚度到 1.5（{th(L):.3f}）")
    gap = V1[bot & (V0[:, 0] > 1), 2].min() - (-0.7)
    check(gap >= 0.095, f"背面推不够：和身体仍留出间隙（{gap:.3f} ≥ 0.1）")
    fr = (V1[top & R, 2] - V0[top & R, 2]).mean()
    check(abs(fr - 0.52 * 0.7) < 0.05, f"背面推不够：正面补差额的 70%（外扩 {fr:.3f}，期望≈0.36）")
    check(not any(not zh(p).startswith("体检：体积变化") for p in res.problems), f"复查没有新增问题 {res.problems}")
    check(len(res.new_mesh.vertices) == len(pl.vertices) and np.array_equal(res.new_mesh.faces, pl.faces),
          "只移动顶点，拓扑不变")
    # B：悬空板，从侧面看，两面一样容易看到 → 两面各推一半
    pl = _thick_plate()
    res = tk.thicken_checked(c.Part("plateB", pl, "synth"), [], s,
                             tk.ThickenSettings(target=1.5, view_front=(1, 0, 0)), log=q)
    V0, V1 = np.asarray(pl.vertices), np.asarray(res.new_mesh.vertices)
    C = mid(-5, 5)
    up = (V1[C & (V0[:, 2] > 0.39), 2] - 0.4).mean()
    dn = (-0.4 - V1[C & (V0[:, 2] < -0.39), 2]).mean()
    check(abs(up + dn + 0.8 - 1.5) < 0.05 and abs(up - dn) < 0.05,
          f"分不清正反：两面各推一半（上 {up:.3f} / 下 {dn:.3f}）")


if __name__ == "__main__":
    test_samples()
    test_wavy_surfaces_not_peg()
    test_health()
    test_undercut()
    test_pegwall()
    test_fix()
    test_gpu()
    test_tol()
    test_thicken()
    if "--quick" not in sys.argv:
        test_lan_review()
    print("\n全部通过" if not FAILS else f"\n{len(FAILS)} 项失败")
    sys.exit(1 if FAILS else 0)
