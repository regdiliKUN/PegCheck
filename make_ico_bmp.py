# -*- coding: utf-8 -*-
"""把 pegcheck_icon.png 写成 Windows 资源管理器兼容的 ICO：
16~128 用 BMP(32位带透明)，只有 256 用 PNG。Pillow 默认全用 PNG，嵌进 exe 后资源管理器常显示不出图标。"""
import io, os, struct
from PIL import Image
here = os.path.dirname(os.path.abspath(__file__))
src = Image.open(os.path.join(here, "pegcheck_icon.png")).convert("RGBA")
entries = []
for s in (16, 24, 32, 48, 64, 128, 256):
    im = src.resize((s, s), Image.LANCZOS)
    if s == 256:
        b = io.BytesIO(); im.save(b, "PNG"); data = b.getvalue()
    else:
        px = im.transpose(Image.FLIP_TOP_BOTTOM).tobytes("raw", "BGRA")
        mask_row = ((s + 31) // 32) * 4
        hdr = struct.pack("<IiiHHIIiiII", 40, s, s * 2, 1, 32, 0, len(px) + mask_row * s, 0, 0, 0, 0)
        data = hdr + px + b"\0" * (mask_row * s)
    entries.append((s, data))
out = struct.pack("<HHH", 0, 1, len(entries))
off = 6 + 16 * len(entries)
for s, d in entries:
    out += struct.pack("<BBBBHHII", s % 256, s % 256, 0, 0, 1, 32, len(d), off); off += len(d)
out += b"".join(d for _, d in entries)
for name in ("pegcheck.ico", os.path.join("dist", "PegCheck.ico")):
    open(os.path.join(here, name), "wb").write(out)
print("ok", len(out))
