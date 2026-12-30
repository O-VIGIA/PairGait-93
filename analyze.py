"""Replay the paired first/last comparison, or run a three-candidate example.

The frozen score archive uses axes [window assignment, seed, query, gallery].
Assignments are center, head-gallery/tail-query and tail-gallery/head-query.
For each seed, queries are seven blocks of 70 people in gallery order. The
center block is excluded here. Only aggregate results are printed or saved.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from rma import analyze, decompose

KEYS = ("R", "B", "D", "E", "V")
SHAPE = (3, 3, 490, 70)
BOOTSTRAP_SEED = 20261113
DRAWS = 10_000


def demo():
    """The two matchers favor different rivals over the true match."""
    r = [0.0, 0.2, -0.3]
    e = [0.0, -0.3, 0.2]
    x = [0.0, 0.2, -0.3]
    d = analyze(r, e, 0)
    h = decompose(r, e, x, 0)
    return {
        "example": "Synthetic. Columns: true match, rival j, rival k.",
        "rgb": r, "events": e, "alternative": x,
        "equal_fusion": ((np.array(r) + e) / 2).tolist(),
        "diagnostics": {k: v.item() for k, v in d.items()},
        "exchange": {k: v.item() for k, v in h.items()},
    }


def load_scores(path):
    """Validate the frozen archive layout and retain the two endpoint blocks."""
    result = {}
    with np.load(path, allow_pickle=False) as bank:
        if sorted(bank.files) != sorted(KEYS):
            raise ValueError("expected exactly R, B, D, E and V in the NPZ")
        for key in KEYS:
            s = bank[key]
            if s.shape != SHAPE or s.dtype != np.float64 or not np.isfinite(s).all():
                raise ValueError(f"{key} must have shape {SHAPE} and finite float64 scores")
            result[key] = s[1:].reshape(-1, SHAPE[-1])
    return result


def _summarize(scores):
    r = scores["R"]
    q, n = r.shape
    if q % n:
        raise ValueError("queries must be complete blocks in gallery order")
    y = np.arange(q) % n
    # Keep all repeated observations of each query person together. Every
    # contrast reuses the same participant draws, with the gallery fixed.
    draws = np.random.default_rng(BOOTSTRAP_SEED).integers(0, n, (DRAWS, n))

    def estimate(delta):
        per_person = delta.reshape(-1, n).mean(axis=0)
        sampled = 100.0 * per_person[draws].mean(axis=1)
        return {"pp": float(100 * delta.mean()),
                "ci95_pp": np.percentile(sampled, [2.5, 97.5]).tolist()}

    def difference(lhs, rhs):
        return estimate(lhs.astype(float) - rhs)

    def count(a):
        return int(np.count_nonzero(a))

    def pct(a):
        return float(100 * a.mean())

    # With a target tie, exchanging rival columns may change the tie-broken
    # target rank. Reject that case for this rank-preserving paper protocol.
    for name, s in scores.items():
        if ((s == s[np.arange(q), y, None]).sum(axis=1) != 1).any():
            raise ValueError(f"{name}: target tie violates the reference protocol")

    hit = r.argmax(axis=1) == y
    rows = {k: analyze(r, scores[k], y) for k in KEYS[1:]}
    e = rows["E"]
    result = {
        "protocol": {"assignments": ["head_gallery_tail_query", "tail_gallery_head_query"],
                     "auxiliary_weight": 0.5, "decisions": q, "participants": n,
                     "decisions_per_participant": q // n, "bootstrap_seed": BOOTSTRAP_SEED,
                     "draws": DRAWS, "resampling_unit": "query participant"},
        "rgb": {"hits": count(hit), "errors": count(~hit), "rank1_pct": pct(hit)},
        "table_iii": {}, "table_iv": {},
    }
    for key, d in rows.items():
        if not np.array_equal(d["strict_hit"], d["fused_hit"]):
            raise ValueError(f"R+{key}: strict and operational hits disagree")
        result["table_iii"][key] = {
            "alone_pct": pct(d["aux_hit"]), "fused_pct": pct(d["fused_hit"]),
            "covered": count(~hit & d["aux_hit"]), "retained": count(d["retained"]),
            "joint": count(d["joint_rescue"]), "rescues": count(d["rescue"]),
            "harms": count(d["harm"]), "net": count(d["rescue"]) - count(d["harm"]),
            "E_minus_auxiliary_fusion": difference(e["fused_hit"], d["fused_hit"]),
        }
        result["table_iv"][key] = {
            "shared_rival": count(~hit & d["shared_rival"]),
            "incompatible": count(~hit & d["incompatible"]),
            "reachable_missed": count(~hit & d["reachable"] & ~d["fused_hit"]),
            "rescued": count(d["rescue"]), "reachable": count(~hit & d["reachable"]),
        }

    for key in ("D", "V"):
        h = decompose(r, scores["E"], scores[key], y)
        result["E_minus_" + key] = {
            "gap": estimate(h["gap"]), "order_effect": estimate(h["order_effect"]),
            "value_effect": estimate(h["value_effect"]),
            "alone_gap": difference(e["aux_hit"], rows[key]["aux_hit"]),
            "improved": count(h["gap"] > 0), "worsened": count(h["gap"] < 0),
        }
        if key == "V":
            # Compare two assignments on exactly the same errors and values.
            joint = ~hit & ~e["aux_hit"]
            a = h["H_EE"][joint] == 1
            b = h["H_EX"][joint] == 1
            result["joint_errors"] = {
                "total": len(a), "measured_order": count(a), "simulated_order": count(b),
                "both": count(a & b), "measured_only": count(a & ~b),
                "simulated_only": count(~a & b), "neither": count(~a & ~b),
            }
            reference = {}
            for name, order_e, order_v in (("E", "H_EE", "H_EX"), ("V", "H_XE", "H_XX")):
                p = rows[name]["uniform_hit_probability"]
                reference[name] = {
                    "uniform_expected_hits": float(p.sum()),
                    "measured_order_hits": count(h[order_e]),
                    "simulated_order_hits": count(h[order_v]),
                    "measured_minus_uniform": difference(h[order_e], p),
                    "simulated_minus_uniform": difference(h[order_v], p),
                }
            result["uniform_reference"] = reference
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--demo", action="store_true", help="run a synthetic example")
    source.add_argument("--scores", type=Path, help="path to the reference scores.npz")
    parser.add_argument("--output", type=Path, help="write aggregate JSON to this file")
    args = parser.parse_args(argv)
    if args.output and args.output.suffix.lower() != ".json":
        parser.error("--output must end in .json")
    try:
        result = demo() if args.demo else _summarize(load_scores(args.scores))
        payload = json.dumps(result, indent=2, allow_nan=False)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(payload + "\n", encoding="utf-8")
        else:
            print(payload)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
