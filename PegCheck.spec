from pathlib import Path
# -*- mode: python ; coding: utf-8 -*-


a = Analysis(
    [str(Path(SPECPATH)/'pegcheck_gui.py')],
    pathex=[],
    binaries=[],
    datas=[(str(Path(SPECPATH)/'viewer.tpl'), '.'), (str(Path(SPECPATH)/'pegcheck.ico'), '.')],
    hiddenimports=['PIL.Image', 'PIL.PngImagePlugin', 'pegcheck_gpu', 'pegcheck_gpu_kernels', 'pegcheck_tol', 'pegcheck_thicken', 'shapely', 'pegcheck_i18n', 'pegcheck_i18n_data'],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=['cadquery','OCP','casadi','IPython','PyQt6','PyQt5','PySide2','torch', 'torchvision', 'numba', 'llvmlite', 'vtk', 'vtkmodules', 'pyvista', 'onnxruntime', 'open3d', 'tensorflow', 'pandas', 'sklearn', 'skimage', 'cv2', 'IPython', 'jupyter', 'notebook', 'pytest', 'sympy', 'pymeshlab', 'igl', 'transformers', 'cupy', 'cupyx', 'cupy_backends', 'nvidia'],
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name='PegCheck',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    upx_exclude=[],
    runtime_tmpdir=None,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=[str(Path(SPECPATH)/'pegcheck.ico')],
)
