# -*- coding: utf-8 -*-
"""生成测试用的两个零件（单位 mm），用来验证检测结果是否正确。
身体: 30×30×10 底座 + 3 个桩
  桩1 圆柱 Ø4.0  -> 孔 Ø4.30，单边间隙 0.15  （应判 合适）
  桩2 圆柱 Ø4.0  -> 孔 Ø4.10 且偏 0.10mm  （应判 干涉/偏心）
  桩3 方桩 3×3   -> 方孔 3.6×3.6，单边 0.30 （应判 过松）
"""
import os
import numpy as np
import trimesh
from trimesh.creation import box, cylinder

out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "samples")
os.makedirs(out, exist_ok=True)

def at(m, x, y, z):
    m.apply_translation([x, y, z]); return m

base = at(box([30, 30, 10]), 0, 0, 5)
pegs = [at(cylinder(2.0, 4.0, sections=96), -8, 0, 12),
        at(cylinder(2.0, 4.0, sections=96), 8, 0, 12),
        at(box([3, 3, 4]), 0, 8, 12)]
body = trimesh.boolean.union([base, *pegs], engine="manifold")

top = at(box([30, 30, 10]), 0, 0, 15)
holes = [at(cylinder(2.15, 4.6, sections=96), -8, 0, 12.3),
         at(cylinder(2.05, 4.6, sections=96), 8.10, 0, 12.3),
         at(box([3.6, 3.6, 4.6]), 0, 8, 12.3)]
head = trimesh.boolean.difference([top, *holes], engine="manifold")

body.export(os.path.join(out, "身体.stl"))
head.export(os.path.join(out, "头部.stl"))
print("written to", out, body.is_watertight, head.is_watertight)
