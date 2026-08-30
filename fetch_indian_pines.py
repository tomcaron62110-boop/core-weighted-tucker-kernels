#!/usr/bin/env python3
"""Download and verify the two public Indian Pines files used by ESWA-v8.

The expected hashes are pinned to the public corrected 200-band Indian Pines files.
The benchmark script independently re-checks them and refuses synthetic or altered files.
"""
from pathlib import Path
from urllib.request import Request, urlopen
import hashlib
import shutil

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data"
OUT.mkdir(parents=True, exist_ok=True)

FILES = {
    "Indian_pines_corrected.mat": {
        "sha256": "ec2f8808710919d566f70f0d4aa885aae1ddfd42b734aba71c5e12ca65450939",
        "urls": [
            "https://www.ehu.eus/ccwintco/uploads/6/67/Indian_pines_corrected.mat",
            "https://huggingface.co/datasets/danaroth/indian_pines/resolve/main/Indian_pines_corrected.mat?download=true",
            "https://github.com/researcher111/LearningHyperspectral/raw/refs/heads/master/starter-Pines/Indian_pines_corrected.mat",
        ],
    },
    "Indian_pines_gt.mat": {
        "sha256": "65c4687a8ab04f6da4789799bc3bc4f6e88bccac3ed6a2e6ae367e5e6b9e429c",
        "urls": [
            "https://www.ehu.eus/ccwintco/uploads/c/c4/Indian_pines_gt.mat",
            "https://huggingface.co/datasets/danaroth/indian_pines/resolve/main/Indian_pines_gt.mat?download=true",
            "https://github.com/tanmlh/Optimal-Neighboring-Reconstruction-for-Hyperspectral-Band-Selection/raw/refs/heads/master/Indian_pines_gt.mat",
        ],
    },
}

def digest(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1024*1024), b''): h.update(b)
    return h.hexdigest()

for name, spec in FILES.items():
    dest = OUT / name
    if dest.exists() and digest(dest) == spec["sha256"]:
        print(f"verified existing: {dest}")
        continue
    if dest.exists(): dest.unlink()
    last = None
    for url in spec["urls"]:
        try:
            print(f"downloading {name} from {url}")
            req = Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urlopen(req, timeout=90) as r, open(dest, "wb") as f:
                shutil.copyfileobj(r, f)
            got=digest(dest)
            if got != spec["sha256"]:
                raise RuntimeError(f"SHA256 mismatch: {got}")
            print(f"saved+verified: {dest} ({dest.stat().st_size} bytes)")
            break
        except Exception as e:
            last=e
            if dest.exists(): dest.unlink()
    else:
        raise RuntimeError(f"Could not download verified {name}: {last}")
