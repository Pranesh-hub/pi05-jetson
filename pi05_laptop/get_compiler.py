"""Gets NVIDIA's compiler (nvcc 12.8) into ./compiler, 127 MB to download, without admin rights.     python get_compiler.py

Not needed if the CUDA toolkit is installed. The files come from developer.download.nvidia.com; NVIDIA's list of parts says which checksum each must have."""
import hashlib
import io
import json
import shutil
import sys
import tarfile
import urllib.request
import zipfile
from pathlib import Path

SITE, VERSION, PARTS = "https://developer.download.nvidia.com/compute/cuda/redist/", "12.8.1", ("cuda_nvcc", "cuda_cudart", "cuda_cccl")
system = "windows-x86_64" if sys.platform == "win32" else "linux-x86_64"
to, work = Path(__file__).resolve().parent / "compiler", Path(__file__).resolve().parent / "compiler_new"
get = lambda u: urllib.request.urlopen(SITE + u, timeout=60).read()                       # noqa: E731
parts = json.loads(get(f"redistrib_{VERSION}.json"))
shutil.rmtree(work, ignore_errors=True); work.mkdir()
for name in PARTS:
    f = parts[name][system]
    print(f"{name} {parts[name]['version']}, {int(f['size']) / 1e6:.0f} MB", flush=True)
    data = get(f["relative_path"])
    if hashlib.sha256(data).hexdigest() != f["sha256"]:
        raise SystemExit(f"{name}: wrong checksum, nothing was installed")
    if f["relative_path"].endswith(".zip"):
        zipfile.ZipFile(io.BytesIO(data)).extractall(work)
    else:
        tarfile.open(fileobj=io.BytesIO(data)).extractall(work, filter="data")
    top = next(q for q in work.iterdir() if q.name.endswith("-archive"))                  # every archive has one folder at the top: put their contents together
    shutil.copytree(top, work / "all", dirs_exist_ok=True); shutil.rmtree(top)
shutil.rmtree(to, ignore_errors=True); (work / "all").rename(to); work.rmdir()
print("done:", to)
