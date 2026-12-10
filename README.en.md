[简体中文](README.md) | **English** | [日本語](README.ja.md)

# PegCheck — Peg Clearance Checker for Figures

A Windows desktop tool that checks split 3D-printed figure parts before assembly. Drop in the parts exported from ZBrush
(kept in their assembled positions) and it finds the pegs and holes between parts, measures the per-side clearance,
flags interference, tight/loose fits and offsets, and checks for **undercuts** — parts whose clearance looks fine in place
but that cannot be pushed in along any straight direction.

![screenshot](docs/screenshot.png)

## Features

- **Peg clearance**: automatically recognises round pegs / square pegs / large sleeve fits; measures per-side clearance (min / mean / max), offset, and the end gap from peg tip to hole bottom
- **Interference check**: only reports real overlapping patches, not scattered mesh noise; marks results as "suspected" when the mesh is not closed
- **Undercut check**: for each pair of parts, searches for a direction in which it can be pulled out straight; if none exists it reports an "undercut", with the blocking amount (roughly how much to trim) and a suggested insertion direction.
  The blocking faces are shown in purple in 3D, and clicking the item turns the camera to a side where they are visible
- **Automatic undercut split repair** (v1.1): not a plain boolean (A − B would carve the other part's whole curved surface in). It fits a plane to the ring where the two parts touch/overlap,
  combines it with the insertion direction and peg axes into candidate cutting planes, leaves clearance on both sides of the cut, leaves everything outside the cut region untouched and protects recognised pegs as a whole. Each candidate is re-checked for
  straight insertion, wall thickness (default ≥ 1.5 mm), pegs poking through, cut-throughs / new loops; compare them in a list and export new STL/OBJ files (originals are not overwritten)
- **Adjust peg clearance** (v1.3): tick pegs, enter a target per-side clearance, and it shrinks the peg or enlarges the hole — each side of a square peg is shifted to the target clearance (corners stay sharp,
  offsets are straightened along the way); round pegs are offset along the normal all around; if the tip-to-bottom gap is too small, the peg tip is shortened. The peg root and hole mouth keep their shape and only faces near the selected peg change.
  After the change it re-checks clearance / overlap / poke-through / hole wall / undercut and exports new files (originals are not overwritten)
- **Cloth thickening** (v1.4): when ribbons, skirt hems or sleeves are too thin, it decides front and back from the viewer's direction and first pushes only the back face along the normal to the target thickness (default 1.5 mm).
  Where the back sits against the body and cannot move, the front is pushed out by 70% of the shortfall; where front and back cannot be told apart, both sides move half. Cloth edges are blended and the front look is unchanged.
  Afterwards assembly and clearance with neighbouring parts are re-checked automatically; any area that causes a new problem is pulled back and checked again. Exported OBJ keeps vertex order, so it can be imported back into ZBrush on the same topology
- **Peg poke-through / thin hole wall** (v1.1): in the assembled position, checks whether a peg pokes out through the outer surface of the mating part (common with square pegs on curved or slanted surfaces)
  and whether enough wall is left around the hole (default 1.5 mm, so silicone molds don't tear the hole); uses real triangle intersection and checks every pair of parts
- **CPU usage levels** (v1.1): Power saving / Balanced / Full speed. Balanced uses about half the threads at "below normal" priority so the PC stays responsive during checks
- **GPU acceleration** (Auto / Off): ray intersection for undercut and poke-through checks runs on the graphics card (OpenGL 4.3 compute; works on NVIDIA / AMD / integrated GPUs,
  no CUDA needed, the exe does not grow). GPU work runs in a separate subprocess; if the GPU is unsupported, the driver crashes or hangs, it falls back to CPU automatically with identical results.
  Measured on a 22-part figure: 767 s → 191 s (about 4×), max difference from CPU 0.00004 mm
- **Part health check**: wall thickness, holes, loose fragments, internal cavities, loops (through-holes), resin volume estimate; can compare against the original before edits
- **Assembly path replay**: pick a moving part and direction, and it steps along the path to find which part it hits and at which step
- **3D preview**: coloured by clearance, with the mating part overlaid semi-transparently; rendered off-screen, so it does not go black on PCs with virtual display drivers
- **Export**: HTML report, CSV table, clearance colour map (OBJ with #MRGB, can be imported into ZBrush as Polypaint)
- **Interface language** (v1.5): Simplified Chinese / English / Japanese. Follows the system language by default; switch it with "Language" at the top left (applies after a restart and is remembered). HTML / CSV reports and exported file names use the same language

For detailed operation see [使用说明.md](使用说明.md) (the manual is in Chinese; the program itself can be switched to English).

## Download

Download `PegCheck.exe` from [Releases](https://github.com/regdiliKUN/PegCheck/releases) and double-click it; no Python needed.

To try it: drag the two STL files in `samples/倒扣示例` (undercut example) into the program, click "Start check", then click "Undercut" in the results.

## Run from source

Requires Python 3.12+:

```
pip install numpy scipy trimesh rtree matplotlib PySide6 pyqtgraph PyOpenGL manifold3d pillow
python pegcheck_gui.py
```

Regression tests:

```
python test_pegcheck.py --quick
```

Packaging (single-file exe):

```
python -m PyInstaller PegCheck.spec
```

## Limitations

- Undercuts are judged only for **straight translation** between **pairs of parts**: structures that need rotating in, or that soft resin can be bent into, are still reported;
  for assembly-order problems where three or more parts block each other, use "Assembly path replay".
- Automatic split repair only uses planar cuts (no low-order curved surfaces yet) and requires both parts to be closed solid meshes. When the undercut is on the peg itself,
  it treats that "peg" as the part to cut — check the result against the 3D view and the re-check conclusions.
- Clearance adjustment works by "shifting side faces": when the peg is very small compared with the amount to give (e.g. a Ø1 peg that must give 0.3) faces may fold over; the re-check will report it.
  Output is triangles; polygroups and Polypaint are not kept.
- Cloth thickening only pushes vertices along the normal and adds no faces: cloth that hugs the body and is pinched by other parts can only be thickened from the front; large parts (over 2 million points) take a few minutes.
- GPU acceleration currently covers only ray intersection (undercut, poke-through); extracting fit regions, signed distance and wall thickness still run on the CPU.
- Models should preferably be closed meshes (DynaMesh / 3D Print Hub export); otherwise inside/outside decisions may be inaccurate.

## License

AGPL-3.0
