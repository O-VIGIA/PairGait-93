"""PairGait-93 v1.0. Keep time slots intact, including missing crops."""
import hashlib
import json
from pathlib import Path

import numpy as np


SEEDS = (20261020, 20261021, 20261022)
ARMS = ("R", "B", "D", "V", "E")
VIEWS = tuple(f"{i:03d}" for i in range(0, 360, 45))
WINDOW = 30
STEPS = 2000


def manifest(root):
    root = Path(root)
    split = json.loads((root / "partition.json").read_text())
    rows = json.loads((root / "manifest.json").read_text())
    people = split["TRAIN_SET"] + split["TEST_SET"]
    if (len(split["TRAIN_SET"]) != 23 or people != [f"P{i:03d}" for i in range(1, 94)]
            or len(rows) != 744):
        raise ValueError("Expected the 23/70 paper split and all 744 clips")
    for i, r in enumerate(rows):
        pid, view = people[i // 8], VIEWS[i % 8]
        if (r["subject"], r["view"], r["split"], r["path"]) != (
                pid, view, "train" if i < 184 else "test", f"clips/{pid}/{view}.npz"):
            raise ValueError(f"Unexpected manifest ordering at row {i}")
    if sum(r["frames"] for r in rows) != 95226:
        raise ValueError("Frame count mismatch")
    return rows


def _sum_cells(a):
    """Accumulate 2x2 cells without the large strided multi-axis reduction."""
    out = a[:, ::2, ::2].astype(np.uint16)
    out += a[:, 1::2, ::2]
    out += a[:, ::2, 1::2]
    out += a[:, 1::2, 1::2]
    return out


def signal(z, arm):
    """Return unnormalized [T,C,64,64] data and a Boolean mask.

    RGB stays uint8 until batching. Motion is kept as two float32 channels.
    The simulated input is the cached sum of the original video simulation.
    """
    valid = z["rgb_valid"]
    n = len(valid)
    if arm in ("R", "B", "D"):
        small = _sum_cells(z["rgb"]).astype(np.float32) * .25
        rgb = np.rint(small).astype(np.uint8).transpose(0, 3, 1, 2).copy()
        if arm in ("R", "B"):
            return rgb, valid
        intensity = rgb.sum(1, dtype=np.uint16).astype(np.float32) / 765.
        diff = np.diff(intensity, axis=0)
        values = np.stack((np.maximum(diff, 0.), np.maximum(-diff, 0.)), axis=1)
    elif arm in ("V", "E"):
        if arm == "E":
            valid = valid & z["event_roi_valid"]
            fine = z["voxel"][3:-3].reshape(n - 1, 6, 128, 128, 2)
            q = _sum_cells(fine.sum(1, dtype=np.uint16)).transpose(0, 3, 1, 2).copy()
        else:
            q = z["simulated"]
        # The original feature cache rounded log counts to half precision.
        values = np.log1p(q.astype(np.float32) / 24.).astype(np.float16).astype(np.float32)
    else:
        raise ValueError(f"Unknown arm {arm}")
    return values, valid[:-1] & valid[1:]


def load_split(root, split, arm):
    """Materialize one arm only. No reference scores or test-fitted statistics."""
    if split not in ("train", "test"):
        raise ValueError(split)
    data = []
    for r in manifest(root):
        if r["split"] != split:
            continue
        path = Path(root) / r["path"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != r["sha256"]:
            raise ValueError(f"Damaged clip {r['path']}")
        with np.load(path, allow_pickle=False) as z:
            x, valid = signal(z, arm)
        n = r["frames"] - int(arm in ("D", "V", "E"))
        if (x.shape != (n, 3 if arm in ("R", "B") else 2, 64, 64)
                or valid.dtype != np.bool_ or valid.shape != (n,)):
            raise ValueError(f"Bad shape in {r['path']}")
        data.append((x, valid))
    return data


def train_stats(data):
    """Mean and population standard deviation over valid training pixels."""
    if len(data) != 184:
        raise ValueError("Statistics require the training split")
    video = data[0][0].dtype == np.uint8
    total = np.zeros(3 if video else 2, dtype=np.float64)
    sq = np.zeros_like(total)
    count = 0
    for x, mask in data:
        a = x[mask].astype(np.float64)
        if video:
            a /= 255.
        total += a.sum((0, 2, 3))
        sq += np.square(a).sum((0, 2, 3))
        count += len(a) * 4096
    if count == 0:
        raise ValueError("No valid pixels")
    mean = total / count
    std = np.sqrt(np.maximum(0, sq / count - mean * mean)).clip(.01)
    if not video:
        mean, std = np.insert(mean, 1, 0.), np.insert(std, 1, 1.)
    return dict(mean=mean.tolist(), std=std.tolist(), pixels=count)


def train_plan(root, arm, seed):
    key = ("measured" if arm == "E" else "video") + f"_{seed}"
    with np.load(Path(root) / "reference/plans.npz", allow_pickle=False) as plans:
        plan = plans[key]
    if plan.shape != (STEPS, 8, 2) or plan.dtype.kind not in "iu":
        raise ValueError("Bad sampling schedule")
    indices = plan[..., 0]
    if indices.max() >= 184 or plan.min() < 0:
        raise ValueError("The sampling schedule must only contain train rows")
    # Batches consist of four consecutive pairs from four different subjects.
    pairs = indices.reshape(STEPS, 4, 2)
    ids = pairs[:, :, 0] // 8
    if (np.any(ids != pairs[:, :, 1] // 8) or np.any(pairs[:, :, 0] == pairs[:, :, 1])
            or np.any(np.diff(np.sort(ids, axis=1), axis=1) == 0)):
        raise ValueError("Expected four subjects with two directions per subject")
    return plan


def batch(data, items, stats):
    """Items are [split-local row, zero-based start]. Infer input length by dtype."""
    video = data[0][0].dtype == np.uint8
    length = WINDOW if video else WINDOW - 1
    x = np.zeros((len(items), length, 3, 64, 64), dtype=np.float32)
    valid = np.empty((len(items), length), dtype=bool)
    for j, (row, start) in enumerate(items):
        values, mask = data[row]
        if not 0 <= start <= len(values) - length:
            raise ValueError(f"Window outside clip {row}")
        idx = slice(start, start + length)
        if video:
            x[j] = values[idx].astype(np.float32) / 255.
        else:
            x[j, :, ::2] = values[idx]
        valid[j] = mask[idx]
    if not valid.any(1).all():
        raise ValueError("Window with no valid input")
    x -= np.asarray(stats["mean"], np.float32)[None, None, :, None, None]
    x /= np.asarray(stats["std"], np.float32)[None, None, :, None, None]
    x[~valid] = 0
    return x, valid


def evaluation_plans(data):
    if len(data) != 560:
        raise ValueError("Expected the 70-person evaluation split")
    last = [len(x) - (WINDOW if x.dtype == np.uint8 else WINDOW - 1) for x, _ in data]
    for starts in ([0] * len(last), last, [k // 2 for k in last]):
        yield list(enumerate(starts))


def score_windows(features):
    """Input first/last/center, output center/first-gallery/last-gallery."""
    v = np.asarray(features, dtype=np.float64)
    if v.ndim != 3 or v.shape[:2] != (3, 560):
        raise ValueError("Expected three views of 560 clip descriptors")
    length = np.linalg.norm(v, axis=2, keepdims=True)
    if not np.isfinite(length).all() or np.any(length < 1e-12):
        raise ValueError("Invalid descriptor")
    v = v / length
    gallery = np.arange(0, 560, 8)
    query = (gallery[None, :] + np.arange(1, 8)[:, None]).ravel()
    return np.stack([(v[q] @ v[g].T)[query[:, None], gallery[None, :]]
                     for g, q in ((2, 2), (0, 1), (1, 0))])
