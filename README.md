**简体中文** | [English](README.en.md) | [日本語](README.ja.md)

# PegCheck 手办桩位公差检测

给分件打印的手办做装配前检查的 Windows 桌面软件：把 ZBrush 导出的零件（保持组装好的位置）拖进来，
自动找出零件之间的桩位（凸桩 / 孔），测量单边配合间隙，标出干涉、过紧、过松、偏心，
并检查**倒扣**——装好位置间隙正常、但直线方向根本装不进去的结构。

A Windows desktop tool that checks split 3D-printed figure parts before assembly: drop in the parts exported from ZBrush
(in their assembled positions), and it finds the pegs and holes between them, measures the clearance, flags interference,
tight/loose fits and offsets, and detects **undercuts** — parts whose clearance looks fine but that cannot be assembled
in any straight direction.

![screenshot](docs/screenshot.png)

## 功能

- **桩位间隙**：自动识别圆桩 / 方桩 / 大套合，测单边间隙（最小 / 平均 / 最大）、偏心、桩头到孔底的端部间隙
- **干涉检查**：成片穿插才报，零星网格误差不误报；网格不封闭时标“疑似”
- **倒扣检查**：对每组零件搜索能直线拔出的方向，找不到就报“倒扣”，给出挡住量（大约要削多少）和建议插入方向；
  3D 里用紫色标出卡住的面，点这一条时镜头自动转到能看见它的一侧
- **倒扣自动切分修复**（v1.1）：不是普通布尔（A − B 会把对方弧面整个刻进去）。以两件接触/穿插的那一圈拟合平面，
  加上装入方向、桩轴组成候选切面，切面两侧各留间隙、切分区外不动、已识别的桩整根保护；每个方案都复验
  能否直线装入、壁厚（默认 ≥ 1.5 mm）、桩有没有穿出、有没有切穿 / 新增环，列表对比后导出新 STL/OBJ（不覆盖原件）
- **调整桩位公差**（v1.3）：勾选桩位、填目标单边间隙，自动缩桩或扩孔——方桩每个侧面各自平移到目标间隙（棱角保持尖角、
  顺带摆正偏心），圆桩整圈沿法线平移；桩头到孔底不够时缩短桩头。桩根、孔口外形不变，只动选中桩位附近的面，
  改完复验间隙 / 穿插 / 穿出 / 孔壁 / 倒扣后导出新文件（不覆盖原件）
- **布料增厚**（v1.4）：飘带、裙摆、袖子太薄时，按观众方向判断正反面，先只把背面沿法线推到目标厚度（默认 1.5 mm），
  背面贴着身体推不动的地方正面往外补差额的 70%，分不清正反的两面各推一半；布边渐变、正面外观不变。
  推完自动复查和相邻零件的装配与公差，有新问题就收回那一块再查。导出 OBJ 顶点顺序不变，可在 ZBrush 同拓扑导回
- **桩位穿出 / 孔壁过薄**（v1.1）：装好位置下，桩有没有从被装配件外表面穿出（弧面、斜面上的方桩常见），
  孔周围剩余壁厚够不够（默认 1.5 mm，翻硅胶模防破孔）；按真实三角形求交，所有零件对都检查
- **CPU 占用档位**（v1.1）：省电 / 均衡 / 全速。均衡档只用约一半线程并以“低于正常”优先级运行，检测时电脑不卡
- **GPU 加速**（自动 / 关）：倒扣、桩位穿出检查里的射线求交放到显卡上（OpenGL 4.3 compute，N 卡 / A 卡 / 核显通用，
  不需要 CUDA，exe 不变大）。显卡计算在单独的子进程里，显卡不支持、驱动崩溃或卡死都自动改用 CPU，结果一致。
  Lan 手办 22 件实测：检测 767 s → 191 s（约 4 倍），与 CPU 结果最大差 0.00004 mm
- **零件体检**：壁厚、破洞、碎块、内部空腔、环（穿通的洞），树脂用量估算；可对比改动前的原件
- **装配路径回放**：指定移动件和方向，逐步检测沿路径会撞到哪个零件、在哪一步
- **3D 预览**：按间隙着色，对面零件半透明叠加；离屏渲染，装了虚拟显示器驱动的电脑也不会黑屏
- **导出**：HTML 报告、CSV 表格、间隙色图（OBJ 带 #MRGB，可导回 ZBrush 当 Polypaint 看）

详细操作见 [使用说明.md](使用说明.md)。

## 下载

到 [Releases](https://github.com/regdiliKUN/PegCheck/releases) 下载 `PegCheck.exe`，双击运行，不用装 Python。

试用：把 `samples/倒扣示例` 里的两个 STL 拖进软件，点“开始检测”，再点结果里的“倒扣”。

## 从源码运行

需要 Python 3.12+：

```
pip install numpy scipy trimesh rtree matplotlib PySide6 pyqtgraph PyOpenGL manifold3d pillow
python pegcheck_gui.py
```

回归测试：

```
python test_pegcheck.py --quick
```

打包（单文件 exe）：

```
python -m PyInstaller PegCheck.spec
```

## 局限

- 倒扣只按**直线平移**、**两两零件**判断：需要转着装、软胶能掰进去的结构也会报出来；
  三件以上互相挡住的装配顺序问题请用“装配路径回放”。
- 自动切分修复只用平面切面（还没有低阶曲面）；要求两件都是封闭实体网格；倒扣卡在桩本身上时，
  会把那个“桩”当成要切的部分，结果请对照 3D 和复验结论确认。
- 调整公差按“平移侧面”做：桩直径和让出量相比很小时（例如 Ø1 的桩要让出 0.3）可能挤翻面，复验会报出来；
  导出为三角面，多边形组和 Polypaint 不保留。
- 布料增厚只沿法线推顶点、不加面：贴身又被别的零件夹住的布只能靠正面补料；大件（200 万点以上）一次要几分钟。
- GPU 加速目前只覆盖射线求交（倒扣、桩位穿出）；截取配合区、带符号距离、壁厚仍由 CPU 计算。
- 模型最好是封闭网格（DynaMesh / 3D Print Hub 导出），否则内外判断可能不准。

## 许可

AGPL-3.0
