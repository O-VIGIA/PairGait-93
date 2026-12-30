"""Fit the five independent matchers, then score the frozen 23/70 protocol."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np
import torch

from pairgait.data import (ARMS, SEEDS, STEPS, batch, evaluation_plans, load_split,
                           score_windows, train_plan, train_stats)
from pairgait.models import build_model, encode, losses


def fingerprint(root):
    """Prevent mixing different training plans or revisions on resume."""
    h = hashlib.sha256()
    for name in ("partition.json", "manifest.json", "protocol.json", "reference/plans.npz"):
        h.update((root / name).read_bytes())
    for name in ("run.py", "pairgait/data.py", "pairgait/models.py"):
        h.update((Path(__file__).resolve().parent / name).read_bytes())
    return h.hexdigest()


def atomic_npz(path, **arrays):
    temp = path.with_suffix(".tmp")
    with temp.open("wb") as out:
        np.savez(out, **arrays)
    temp.replace(path)


def save_state(path, model, meta):
    state = {k: v.detach().cpu().numpy() for k, v in model.state_dict().items()}
    atomic_npz(path, metadata=np.array(json.dumps(meta)), **state)


def read_state(path, arm, seed, run_id, model=None):
    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(z["metadata"].item())
        if (meta["arm"], meta["seed"], meta["run_id"], meta["steps"]) != (arm, seed, run_id, STEPS):
            raise ValueError(f"Stale checkpoint {path}. Use a new output folder.")
        if model is not None:
            model.load_state_dict({k: torch.from_numpy(z[k]) for k in z.files if k != "metadata"})
    return meta["stats"]


def train_one(path, arm, seed, run_id, plan, data, stats, device):
    model = build_model(arm, seed).to(device).train()
    opt = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.0001)
    with path.with_suffix(".jsonl").open("w") as log:
        for step, items in enumerate(plan):
            x, mask = batch(data, items, stats)
            if arm == "R":
                first = mask.argmax(axis=1)
                x = x[np.arange(len(mask)), first][:, None]
                mask = np.ones((len(x), 1), dtype=bool)
            y = torch.from_numpy((items[:, 0] // 8).astype(np.int64)).to(device)
            lr = .001 * (.1 + .45 * (1 + math.cos(math.pi * step / (STEPS - 1))))
            for g in opt.param_groups:
                g["lr"] = lr
            opt.zero_grad(set_to_none=True)
            ce, tri = losses(model, torch.from_numpy(x).to(device),
                             torch.from_numpy(mask).to(device), y)
            loss = ce + tri
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
            if not (torch.isfinite(norm) and torch.isfinite(loss)):
                raise FloatingPointError(f"Nonfinite step {step + 1}")
            opt.step()
            if step == 0 or (step + 1) % 25 == 0:
                record = dict(arm=arm, seed=seed, step=step+1, lr=lr,
                              ce=ce.item(), triplet=tri.item(), gradient_norm=norm.item())
                log.write(json.dumps(record) + "\n")
                log.flush()
                print(f"{arm} seed={seed} step={step+1} loss={loss.item():.5f}", flush=True)
    save_state(path, model, dict(arm=arm, seed=seed, steps=len(plan), stats=stats,
                                torch=torch.__version__, run_id=run_id))


@torch.no_grad()
def retrieve(model, data, stats, device):
    descriptors = []
    for plan in evaluation_plans(data):
        chunks = []
        for i in range(0, len(plan), 8):
            x, mask = batch(data, plan[i:i+8], stats)
            chunks.append(encode(model, torch.from_numpy(x).to(device),
                                 torch.from_numpy(mask).to(device)).cpu().numpy())
        descriptors.append(np.concatenate(chunks))
    return score_windows(np.stack(descriptors))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("train", "score"))
    parser.add_argument("--data", type=Path, required=True, help="Extracted PairGait-93-v1.0 folder")
    parser.add_argument("--out", type=Path, required=True, help="Private directory outside this repository")
    parser.add_argument("--arm", choices=ARMS, help="Train just this branch")
    parser.add_argument("--seed", type=int, choices=SEEDS, help="Train just this seed")
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True,
                        help="Use one visible GPU for cuda")
    args = parser.parse_args()
    if args.action == "score" and (args.arm or args.seed):
        parser.error("Scoring requires the complete five-branch, three-seed study")
    if args.device == "cuda" and torch.cuda.device_count() != 1:
        parser.error("Expose exactly one authorized GPU with CUDA_VISIBLE_DEVICES")
    if Path(__file__).resolve().parent in (args.out.resolve(), *args.out.resolve().parents):
        parser.error("Keep biometric outputs outside the source repository")
    if args.out.resolve() in (args.data.resolve(),) or args.data.resolve() in args.out.resolve().parents:
        parser.error("Keep derived outputs separate from the read-only data")
    os.umask(0o077)
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    run_id = fingerprint(args.data)

    def checkpoint(arm, seed):
        return args.out / f"{arm}_{seed}.npz"

    if args.action == "train":
        for a in ([args.arm] if args.arm else ARMS):
            data = None
            for s in ([args.seed] if args.seed else SEEDS):
                path = checkpoint(a, s)
                if path.exists():
                    read_state(path, a, s, run_id)
                    print(f"Skipping complete checkpoint {path.name}", flush=True)
                    continue
                if data is None:
                    data = load_split(args.data, "train", a)
                    stats = train_stats(data)
                plan = train_plan(args.data, a, s)
                train_one(path, a, s, run_id, plan, data, stats, device)
            del data
        return
    # Verify all terminal states before processing any test clip.
    for a in ARMS:
        for s in SEEDS:
            read_state(checkpoint(a, s), a, s, run_id)
    scores = {}
    for a in ARMS:
        data = load_split(args.data, "test", a)
        arm_scores = []
        for s in SEEDS:
            model = build_model(a, s)
            stats = read_state(checkpoint(a, s), a, s, run_id, model)
            arm_scores.append(retrieve(model.to(device).eval(), data, stats, device))
            print(f"Scored {a} seed={s}", flush=True)
        del data
        scores[a] = np.stack(arm_scores, axis=1)
    atomic_npz(args.out / "scores.npz", **scores)


if __name__ == "__main__":
    main()
