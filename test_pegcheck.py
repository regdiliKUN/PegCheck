# -*- coding: utf-8 -*-
"""回归测试：python test_pegcheck.py
1. 测试零件（make_samples.py 生成，间隙已知）必须测得准
2. 合成的“干扰”几何不能被当成桩/干涉：两片波浪面靠在一起、开放网格的薄边
3. 可选：Lan 手办人工复查过的结论（有 D:\\pegcheck_test\\export 时才跑）
"""
import os
import sys

import numpy as np
import trimesh

import pegcheck_core as c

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
    check("干涉" in tight.verdict and abs(tight.ecc - 0.10) < 0.02, f"偏心孔判干涉+偏心 0.10（{tight.verdict}）")
    check(abs(loose.gap_mean - 0.30) < 0.01 and "过松" in loose.verdict, f"方桩 0.30 判过松（{loose.verdict}）")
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
        check(zs and all("零间隙" in r.verdict for r in zs), f"{a}↔{b} 的方桩都判零间隙")
    for a, b in [("S09", "S05"), ("S09", "S07")]:
        r = find(a, b, "桩位1")
        check(r is not None and "零间隙" in r.verdict, f"{a}↔{b} 桩位1 判零间隙（{r and r.verdict}）")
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


if __name__ == "__main__":
    test_samples()
    test_wavy_surfaces_not_peg()
    test_health()
    test_undercut()
    if "--quick" not in sys.argv:
        test_lan_review()
    print("\n全部通过" if not FAILS else f"\n{len(FAILS)} 项失败")
    sys.exit(1 if FAILS else 0)
