"""E2E Task 2h data: caching, integrity checks, leakage checks and splits.

Files (from the ML4SCI test document):
- Dataset_Specific_Unlabelled.h5: `jet` (60000, 125, 125, 8), pretraining only.
- Dataset_Specific_labelled.h5 (CERNBox) or
  Dataset_Specific_labelled_full_only_for_2i.h5 (NERSC): `jet` (10000, 125, 125, 8)
  and `Y` (class). Only the NERSC file also holds the jet mass `m` and `pT`;
  its jets and labels are identical to the CERNBox file.

Every pixel is an integer in [0, 255] stored as float32, so the images are
cached as uint8 (4x smaller; checked chunk by chunk, so nothing is lost).

Usage:
    python e2e/data.py --data ~/ml4sci-data/e2e
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import urllib.request
from pathlib import Path

import h5py
import numpy as np
import torch

NERSC_FULL = "https://portal.nersc.gov/cfs/m4392/G25/Dataset_Specific_labelled_full_only_for_2i.h5"
LOG256 = float(np.log(256.0))


# ------------------------------------------------------------ caching

def _to_uint8(chunk: np.ndarray) -> np.ndarray:
    if not (np.all(chunk >= 0) and np.all(chunk <= 255) and np.all(chunk == np.round(chunk))):
        raise ValueError("pixels are not integers in [0, 255]; uint8 cache would lose information")
    return chunk.astype(np.uint8)


def cache_images(h5_path: Path, out: Path, chunk: int = 500) -> np.ndarray:
    """jet -> uint8 .npy (memory-mapped); returns a 16-byte hash per jet.

    A finished cache (its hash file is written last) is reused, not rewritten,
    so a second run never touches a file that training may be reading.
    """
    hfile = out.with_suffix(".hashes.npy")
    if out.exists() and hfile.exists():
        print(f"  {out.name}: cached")
        return np.load(hfile)
    with h5py.File(h5_path, "r") as f:
        ds = f["jet"]
        arr = np.lib.format.open_memmap(out, mode="w+", dtype=np.uint8, shape=ds.shape)
        hashes = []
        for s in range(0, ds.shape[0], chunk):
            u8 = _to_uint8(ds[s:s + chunk])
            arr[s:s + len(u8)] = u8
            hashes += [hashlib.blake2b(j.tobytes(), digest_size=16).digest() for j in u8]
            print(f"  {out.name}: {s + len(u8)}/{ds.shape[0]}", end="\r", flush=True)
        arr.flush()
    print()
    h = np.frombuffer(b"".join(hashes), dtype="S16")
    np.save(hfile, h)
    return h


class _HTTPRange(io.RawIOBase):
    """Read-only file object over HTTP range requests (64 KB blocks)."""

    def __init__(self, url: str):
        self.url, self.pos, self.cache = url, 0, {}
        req = urllib.request.Request(url, method="HEAD")
        self.size = int(urllib.request.urlopen(req, timeout=60).headers["Content-Length"])

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else (self.pos + off if whence == 1 else self.size + off)
        return self.pos

    def _block(self, b):
        if b not in self.cache:
            s, e = b * 65536, min((b + 1) * 65536, self.size) - 1
            req = urllib.request.Request(self.url, headers={"Range": f"bytes={s}-{e}"})
            self.cache[b] = urllib.request.urlopen(req, timeout=120).read()
        return self.cache[b]

    def readinto(self, buf):
        n = min(len(buf), self.size - self.pos)
        out = b""
        while len(out) < n:
            b, o = divmod(self.pos + len(out), 65536)
            out += self._block(b)[o:o + n - len(out)]
        buf[:n] = out
        self.pos += n
        return n


def labelled_targets(h5_path: Path, nersc_npz: Path | None = None) -> dict[str, np.ndarray]:
    """Y, m, pT. If the local file lacks m/pT (the CERNBox copy), read just
    those small arrays from the NERSC copy over HTTP (or from an .npz already
    saved from it) and check that Y agrees."""
    with h5py.File(h5_path, "r") as f:
        out = {k: np.asarray(f[k][:]).reshape(-1) for k in ("Y", "m", "pT") if k in f}
    if "m" not in out:
        if nersc_npz:
            full = dict(np.load(nersc_npz))
        else:
            remote = h5py.File(io.BufferedReader(_HTTPRange(NERSC_FULL), 65536), "r")
            full = {k: np.asarray(remote[k][:]).reshape(-1) for k in ("Y", "m", "pT")}
        if not np.array_equal(full["Y"], out["Y"]):
            raise ValueError("NERSC and local labels differ")
        out.update(m=full["m"], pT=full["pT"])
    return out


# ------------------------------------------------------------ splits

def make_splits(y: np.ndarray, groups: np.ndarray, seed: int = 0) -> dict[str, list[int]]:
    """Stratified 80/20 train/test; 10% of train held out for validation;
    nested 10% and 25% label subsets of the remaining training jets.
    Identical jets (same hash) are kept in the same split."""
    rng = np.random.default_rng(seed)
    uniq, first, inv = np.unique(groups, return_index=True, return_inverse=True)
    members = [[] for _ in uniq]
    for i, g in enumerate(inv.ravel()):
        members[g].append(i)
    order = rng.permutation(len(uniq))
    label = y[first]
    test, train = [], []
    for c in (0, 1):
        g = order[label[order] == c]
        cut = int(round(0.2 * len(g)))
        test += list(g[:cut]); train += list(g[cut:])
    rng.shuffle(train)
    n_val = int(round(0.1 * len(train)))
    val, fit = train[:n_val], train[n_val:]
    expand = lambda gs: sorted(i for g in gs for i in members[g])
    out = {"test": expand(test), "val": expand(val), "train": expand(fit)}
    fit_arr = np.array(out["train"])
    perm = rng.permutation(len(fit_arr))
    for frac in (0.10, 0.25):
        out[f"train_{int(frac * 100)}"] = sorted(fit_arr[perm[:int(round(frac * len(fit_arr)))]].tolist())
    return out


# ------------------------------------------------------------ torch side

def preprocess(x_u8: torch.Tensor) -> torch.Tensor:
    """(B, 125, 125, 8) uint8 -> (B, 8, 125, 125) float in [0, 1].

    log1p compresses the long tail of large deposits; dividing by log(256)
    maps 0..255 to 0..1. Fixed, so nothing is fitted on any split.
    """
    return torch.log1p(x_u8.permute(0, 3, 1, 2).float()) / LOG256


def augment(x: torch.Tensor) -> torch.Tensor:
    """Random flips in eta and in phi, per jet (detector reflection symmetries)."""
    b = x.shape[0]
    fh = torch.rand(b, device=x.device) < 0.5
    fw = torch.rand(b, device=x.device) < 0.5
    x = torch.where(fh[:, None, None, None], x.flip(2), x)
    return torch.where(fw[:, None, None, None], x.flip(3), x)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", type=Path, default=Path("~/ml4sci-data/e2e"))
    ap.add_argument("--labelled", default="Dataset_Specific_labelled.h5")
    ap.add_argument("--unlabelled", default="Dataset_Specific_Unlabelled.h5")
    ap.add_argument("--skip-unlabelled", action="store_true")
    ap.add_argument("--nersc-targets", type=Path, help="Y/m/pT already read from the NERSC file (.npz)")
    args = ap.parse_args()
    d = args.data.expanduser()

    print("labelled images")
    h_lab = cache_images(d / args.labelled, d / "labelled_u8.npy")
    t = labelled_targets(d / args.labelled, args.nersc_targets)
    np.savez(d / "labelled_targets.npz", **t)
    splits = make_splits(t["Y"].astype(int), h_lab)
    report = {"labelled": len(h_lab), "labelled_unique": int(len(np.unique(h_lab))),
              "split_sizes": {k: len(v) for k, v in splits.items()}}
    if not args.skip_unlabelled:
        print("unlabelled images")
        h_unl = cache_images(d / args.unlabelled, d / "unlabelled_u8.npy")
        overlap = np.isin(h_unl, h_lab)
        report |= {"unlabelled": len(h_unl), "unlabelled_unique": int(len(np.unique(h_unl))),
                   "unlabelled_also_in_labelled": int(overlap.sum())}
        # Pretraining never sees a labelled jet (in particular no test jet).
        np.save(d / "pretrain_index.npy", np.flatnonzero(~overlap))
    Path("results/e2e").mkdir(parents=True, exist_ok=True)
    Path("results/e2e/splits.json").write_text(json.dumps(splits))
    Path("results/e2e/data_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
