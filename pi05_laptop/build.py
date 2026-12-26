"""Compiles kernels/pi05.cu for the graphics card of this computer (about half a minute).     python build.py [--arch sm_89]

Needs nvcc, NVIDIA's compiler: part of JetPack on a Jetson; on a PC get_compiler.py fetches it, or install the CUDA toolkit. On Windows also Visual Studio 2019 or 2022 with C++."""
import argparse
import glob
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent / "kernels"
WIN = sys.platform == "win32"


def find_nvcc():
    exe = "nvcc.exe" if WIN else "nvcc"
    for p in (os.environ.get("NVCC"), HERE.parent / "compiler/bin" / exe, shutil.which("nvcc"), f"{os.environ.get('CUDA_PATH', '')}/bin/{exe}", "/usr/local/cuda/bin/nvcc"):
        if p and Path(p).is_file():
            return Path(p)
    raise SystemExit("nvcc not found: run get_compiler.py, or install the CUDA toolkit")


def find_cl():
    """The newest C++ compiler of Visual Studio"""
    a = [q for r in (os.environ.get("ProgramFiles", ""), os.environ.get("ProgramFiles(x86)", "")) for q in glob.glob(f"{r}/Microsoft Visual Studio/20*/*/VC/Tools/MSVC/*/bin/Hostx64/x64/cl.exe")]
    if not a:
        raise SystemExit("no C++ compiler: install the Visual Studio Build Tools with 'Desktop development with C++'")
    return Path(max(a, key=lambda q: [int(x) for x in re.search(r"MSVC[\\/]([\d.]+)", q).group(1).split(".")])).parent


ap = argparse.ArgumentParser(); ap.add_argument("--arch", help="for example sm_87 (Jetson Orin), sm_86 (RTX 30), sm_89 (RTX 40), sm_120 (RTX 50); without it: this graphics card"); a = ap.parse_args()
if not a.arch:
    import torch
    a.arch = "sm_%d%d" % torch.cuda.get_device_capability()
if not re.fullmatch(r"sm_\d+", a.arch) or int(a.arch[3:]) < 80:
    raise SystemExit(f"{a.arch}: an RTX 30 or newer is needed (8-bit and 16-bit tensor units, asynchronous loading)")
nvcc = find_nvcc()
src, out = HERE / "pi05.cu", HERE / ("pi05.dll" if WIN else "libpi05.so"); tmp = out.with_name("new_" + out.name)
cmd = [str(nvcc.resolve()), "-O3", "-std=c++17", f"-arch={a.arch}", "-shared", "-o", tmp.name, src.name]
if WIN:
    names = sorted(set(re.findall(r"^(?:int|void) (pi05_\w+)\(", src.read_text(encoding="utf-8"), re.M))); d = HERE / "pi05.def"
    d.write_text("EXPORTS\n" + "\n".join(names) + "\n"); cmd += ["--compiler-bindir", str(find_cl()), "-Xlinker", "/DEF:pi05.def"]
else:
    cmd += ["-Xcompiler", "-fPIC"]
print(f"compiling for {a.arch} with {nvcc}", flush=True)
r = subprocess.run(cmd, cwd=HERE, capture_output=True, text=True, errors="replace")
if r.returncode or not tmp.is_file():
    raise SystemExit("COMPILING FAILED, the old library stays\n" + (r.stdout + r.stderr)[-3000:])
os.replace(tmp, out)
for f in (*HERE.glob("new_*"), *HERE.glob("*.def")):
    f.unlink()
print("done:", out)
