"""Make local OpenGait-style folders from the controlled NumPy release."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import pickle
import shutil

import numpy as np

from pairgait.data import manifest


def frame_array(x):
    """Restore the all-zero middle channel in a measured event array."""
    if x.dtype != np.uint8 or x.shape[-1] != 2:
        raise ValueError("Expected the two measured polarity channels")
    out = np.zeros(x.shape[:-1] + (3,), dtype=x.dtype)
    out[..., ::2] = x
    return out


def export(root, dest):
    rows = manifest(root)
    if (dest.exists() or root.resolve() in dest.resolve().parents
            or Path(__file__).resolve().parent in dest.resolve().parents):
        raise ValueError("Choose a new private directory outside the repository and the dataset")
    os.umask(0o077)
    dest.mkdir(parents=True)
    estimated = sum(r["frames"] for r in rows) * 8 * 128 * 128 * 3
    if shutil.disk_usage(dest).free < estimated + (1 << 30):
        raise OSError("Allow at least 39 GB of free space for uncompressed arrays")
    for i, r in enumerate(rows):
        leaf = Path(r["subject"]) / "00-walk" / r["view"]
        path = root / r["path"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != r["sha256"]:
            raise ValueError(f"Bad digest for {r['path']}")
        with np.load(path, allow_pickle=False) as z:
            for name in ("rgb", "event30fps", "voxel"):
                folder = dest / name / leaf
                folder.mkdir(parents=True)
                x = z[name]
                if name != "rgb":
                    x = frame_array(x)
                with (folder / "sequence.pkl").open("xb") as f:
                    pickle.dump(x, f, protocol=4)
            folder = dest / "masks" / leaf
            folder.mkdir(parents=True)
            np.savez_compressed(folder / "sequence.npz", **{
                name: z[name] for name in ("rgb_valid", "event_roi_valid", "event_nonzero")})
        if (i + 1) % 8 == 0:
            print(f"Converted {i+1}/{len(rows)} clips", flush=True)
    split = json.loads((root / "partition.json").read_text())
    (dest / "partition.json").write_text(json.dumps(split, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    export(args.data, args.out)
