# -*- coding: utf-8 -*-
"""生成 PegCheck 图标（等轴测立体图）：
蓝色零件底下伸出圆柱桩，插进橙色零件顶面的圆孔，孔比桩大一圈 —— 露出的那圈缝用亮黄色描出来，就是“公差”。"""
import math
import os
from PIL import Image, ImageDraw, ImageFilter

S = 1024
K = 205                 # 等轴测缩放
CX, CY = S / 2, 400
C30, S30 = math.cos(math.radians(30)), 0.5
here = os.path.dirname(os.path.abspath(__file__))


def P(x, y, z):
    return (CX + (x - y) * K * C30, CY + (x + y) * K * S30 - z * K)


def ellipse_pts(r, z, n=96, cx=0.0, cy=0.0):
    return [P(cx + r * math.cos(t), cy + r * math.sin(t), z) for t in (2 * math.pi * i / n for i in range(n))]


def box(d, x0, x1, y0, y1, z0, z1, top, left, right):
    d.polygon([P(x0, y0, z1), P(x1, y0, z1), P(x1, y1, z1), P(x0, y1, z1)], fill=top)          # 顶面
    d.polygon([P(x0, y1, z1), P(x1, y1, z1), P(x1, y1, z0), P(x0, y1, z0)], fill=left)         # 左前面 (y=max)
    d.polygon([P(x1, y0, z1), P(x1, y1, z1), P(x1, y1, z0), P(x1, y0, z0)], fill=right)        # 右前面 (x=max)


def cylinder(d, r, z0, z1, side_l, side_r, top):
    a = r * K * C30 * math.sqrt(2)          # 等轴测下圆的半宽
    (bx, by), (tx, ty) = P(0, 0, z0), P(0, 0, z1)
    # 侧面：左右两半用不同明暗
    lower = [p for p in ellipse_pts(r, z0) if p[1] >= by]
    lower.sort(key=lambda p: p[0])
    left_half = [(bx - a, ty)] + [p for p in lower if p[0] <= bx] + [(bx, ty)]
    right_half = [(bx, ty)] + [p for p in lower if p[0] >= bx] + [(bx + a, ty)]
    d.polygon(left_half, fill=side_l)
    d.polygon(right_half, fill=side_r)
    d.polygon(ellipse_pts(r, z1), fill=top)


img = Image.new("RGBA", (S, S), (0, 0, 0, 0))
# 背景圆角方块
bg = Image.new("RGBA", (S, S))
bd = ImageDraw.Draw(bg)
for y in range(S):
    t = y / S
    bd.line([(0, y), (S, y)], fill=(int(44 - 22 * t), int(56 - 28 * t), int(84 - 40 * t), 255))
mask = Image.new("L", (S, S), 0)
ImageDraw.Draw(mask).rounded_rectangle((24, 24, S - 24, S - 24), 190, fill=255)
img.paste(bg, (0, 0), mask)

layer = Image.new("RGBA", (S, S), (0, 0, 0, 0))
d = ImageDraw.Draw(layer)

R_HOLE, R_PEG = 0.50, 0.38
Z_LO_TOP, Z_LO_BOT = -0.85, -1.45
Z_UP_BOT, Z_UP_TOP = 0.30, 0.72

# 下零件（橙色，带孔）
box(d, -1, 1, -1, 1, Z_LO_BOT, Z_LO_TOP, (255, 176, 92), (230, 120, 48), (186, 86, 30))
d.polygon(ellipse_pts(R_HOLE, Z_LO_TOP), fill=(52, 26, 12))                       # 孔口（深色）
# 孔内壁的后半圈稍亮，看起来有深度
back = [p for p in ellipse_pts(R_HOLE, Z_LO_TOP) if p[1] <= P(0, 0, Z_LO_TOP)[1]]
back.sort(key=lambda p: p[0])
d.polygon(back + [(p[0], p[1] + 0.32 * K) for p in reversed(back)], fill=(120, 60, 24))
d.polygon(ellipse_pts(R_HOLE, Z_LO_TOP - 0.32), fill=(30, 14, 6))

# 圆柱桩（蓝色），已插进孔里一截
cylinder(d, R_PEG, Z_LO_TOP - 0.05, Z_UP_BOT, (70, 170, 235), (36, 112, 186), (120, 200, 245))
# 孔外的桩底端被顶面挡住：重画孔前半圈的顶面边缘
front_rim = [p for p in ellipse_pts(R_HOLE, Z_LO_TOP) if p[1] >= P(0, 0, Z_LO_TOP)[1]]
front_rim.sort(key=lambda p: p[0])
peg_front = [p for p in ellipse_pts(R_PEG, Z_LO_TOP) if p[1] >= P(0, 0, Z_LO_TOP)[1]]
peg_front.sort(key=lambda p: p[0])
d.polygon(front_rim + list(reversed(peg_front)), fill=(52, 26, 12))             # 前面露出的缝隙

# 上零件（蓝色）
box(d, -0.78, 0.78, -0.78, 0.78, Z_UP_BOT, Z_UP_TOP, (150, 215, 250), (64, 150, 222), (30, 98, 170))

# 公差缝：亮黄色描孔口和桩的交界
d.line(front_rim, fill=(255, 226, 60), width=26, joint="curve")
d.line(peg_front, fill=(255, 226, 60), width=12, joint="curve")

# 轻微阴影让立体感更强
shadow = Image.new("RGBA", (S, S), (0, 0, 0, 0))
ImageDraw.Draw(shadow).polygon([P(-1, -1, Z_LO_BOT), P(1, -1, Z_LO_BOT), P(1, 1, Z_LO_BOT), P(-1, 1, Z_LO_BOT)],
                               fill=(0, 0, 0, 140))
shadow = shadow.transform((S, S), Image.AFFINE, (1, 0, 0, 0, 1, -24)).filter(ImageFilter.GaussianBlur(28))
img = Image.alpha_composite(img, Image.composite(shadow, Image.new("RGBA", (S, S)), mask))
img = Image.alpha_composite(img, layer)

png = os.path.join(here, "pegcheck_icon.png")
ico = os.path.join(here, "pegcheck.ico")
img.resize((256, 256), Image.LANCZOS).save(png)
img.save(ico, sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])
print(png, ico)
