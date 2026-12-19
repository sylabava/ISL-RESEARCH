"""Build an in-memory image cache for the DuoGen experiments.

Purpose : decode every image once, resize it to 84x84 and 112x112 (PIL bilinear,
          as in the released code) and store uint8 arrays plus metadata.
Inputs  : argv[1] = dataset name ("isl" or "asl")
          argv[2] = dataset root
                    isl: <root>/<class>/User_<n>/*.jpg
                    asl: <root>/<signer A-E>/<letter>/color_*.png
          argv[3] = output .npz path
Outputs : npz with x84 (N,3,84,84) uint8, x112 (N,3,112,112) uint8,
          cls (N,) str, signer (N,) str, path (N,) str.
Rules   : at most 150 images per (class, signer).
          isl: the first 150 files in sorted order (only work/User_1 has more).
          asl: 150 evenly spaced frames (np.linspace), as in the released code.
"""
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image

MAX_PER_PAIR = 150


def list_samples(name: str, root: Path):
    out = []
    if name == "isl":
        for cdir in sorted(p for p in root.iterdir() if p.is_dir()):
            for sdir in sorted(p for p in cdir.iterdir() if p.is_dir()):
                files = sorted(f for f in sdir.iterdir() if f.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"})
                for f in files[:MAX_PER_PAIR]:
                    out.append((str(f), cdir.name, sdir.name))
    elif name == "asl":
        signers = sorted(p.name for p in root.iterdir() if p.is_dir())
        letters = sorted({p.name for s in signers for p in (root / s).iterdir() if p.is_dir()})
        for cls in letters:
            for s in signers:
                files = sorted(f for f in (root / s / cls).iterdir() if f.name.startswith("color_") and f.suffix == ".png")
                assert len(files) >= MAX_PER_PAIR, f"{s}/{cls}: {len(files)} files"
                for i in np.linspace(0, len(files) - 1, MAX_PER_PAIR, dtype=int):
                    out.append((str(files[i]), cls, s))
    else:
        raise ValueError(name)
    return out


def load(path: str):
    with Image.open(path) as im:
        im = im.convert("RGB")
        a = np.asarray(im.resize((84, 84), Image.Resampling.BILINEAR), dtype=np.uint8)
        b = np.asarray(im.resize((112, 112), Image.Resampling.BILINEAR), dtype=np.uint8)
    return a.transpose(2, 0, 1).copy(), b.transpose(2, 0, 1).copy()


def main():
    name, root, out = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
    samples = list_samples(name, root)
    print(f"{name}: {len(samples)} images", flush=True)
    with Pool(8) as pool:
        res = pool.map(load, [s[0] for s in samples], chunksize=64)
    x84 = np.stack([r[0] for r in res])
    x112 = np.stack([r[1] for r in res])
    tmp = out.with_suffix(".tmp.npz")
    np.savez(tmp, x84=x84, x112=x112,
             cls=np.array([s[1] for s in samples]), signer=np.array([s[2] for s in samples]),
             path=np.array([s[0] for s in samples]))
    tmp.rename(out)
    pairs = {}
    for _, c, s in samples:
        pairs[(c, s)] = pairs.get((c, s), 0) + 1
    print(f"saved {out}: x84 {x84.shape}, x112 {x112.shape}, "
          f"{len({c for c, _ in pairs})} classes, {len({s for _, s in pairs})} signers, "
          f"{len(pairs)} (class, signer) pairs, min/max per pair {min(pairs.values())}/{max(pairs.values())}", flush=True)


if __name__ == "__main__":
    main()
