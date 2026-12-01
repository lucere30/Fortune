# PyInstaller spec for the Fortune desktop app (one-folder build).
#   pyinstaller packaging/fortune.spec --noconfirm
# Output: dist/Fortune/Fortune(.exe) + _internal/ ; configs/ is copied next to the program on first run.
from pathlib import Path

from PyInstaller.utils.hooks import collect_all, collect_data_files, collect_submodules, copy_metadata

ROOT = Path(SPECPATH).parent  # noqa: F821  (provided by PyInstaller)

datas = [(str(ROOT / "configs"), "configs")]
binaries = []
hiddenimports = collect_submodules("fortune")
datas += collect_data_files("fortune")          # ui/static/index.html
datas += collect_data_files("numba") + collect_data_files("llvmlite") + copy_metadata("numba")
for pkg in ("akshare", "optuna", "baostock"):
    try:
        d, b, h = collect_all(pkg)
        datas += d
        binaries += b
        hiddenimports += h
    except Exception as e:  # optional dependency not installed
        print(f"spec: skipping {pkg}: {e}")

a = Analysis(  # noqa: F821
    [str(ROOT / "packaging" / "fortune_app.py")],
    pathex=[str(ROOT / "src")],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    excludes=["tkinter", "matplotlib", "IPython", "jupyter", "notebook", "pytest"],
    noarchive=False,
)
pyz = PYZ(a.pure)  # noqa: F821
exe = EXE(  # noqa: F821
    pyz, a.scripts, [], exclude_binaries=True, name="Fortune", console=True, upx=False,
)
coll = COLLECT(exe, a.binaries, a.datas, name="Fortune", upx=False)  # noqa: F821
