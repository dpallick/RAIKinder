"""Count which behaviour ended each rollout in a run_dynaguide.py output file.

A rollout stops at the first behaviour change, so the label is read by comparing
the first and last recorded scene states. Thresholds follow core/calvin_utils.py.
"""
import json, sys
import h5py
import numpy as np

ART = {"door": (0, 0.27), "drawer": (1, 0.16), "switch": (3, 0.09), "button": (5, 1.0)}
BLOCKS = {"red": slice(6, 9), "blue": slice(12, 15), "pink": slice(18, 21)}


def last_frame(a):
    a = np.asarray(a)
    return a[:, -1] if a.ndim == 3 else a


def label(first, last):
    for name, (i, hi) in ART.items():
        a, b = first[i] > hi / 2, last[i] > hi / 2
        if a != b:
            if name == "door":
                return "door_left" if b else "door_right"
            if name == "drawer":
                return "drawer_open" if b else "drawer_close"
            return f"{name}_on" if b else f"{name}_off"
    for name, s in BLOCKS.items():
        if np.linalg.norm(last[s][:2] - first[s][:2]) > 0.001:
            return f"{name}_displace"
    return "no_behavior"


def main(path):
    counts, lengths = {}, []
    with h5py.File(path, "r") as f:
        for demo in f["data"]:
            g = f["data"][demo]
            first = last_frame(g["obs"]["states"])[0]
            last = last_frame(g["next_obs"]["states"])[-1]
            k = label(first, last)
            counts[k] = counts.get(k, 0) + 1
            lengths.append(int(g["actions"].shape[0]))
    n = sum(counts.values())
    print(json.dumps({"file": path, "n": n, "mean_len": float(np.mean(lengths)),
                      "counts": dict(sorted(counts.items(), key=lambda kv: -kv[1]))}, indent=1))


if __name__ == "__main__":
    for p in sys.argv[1:]:
        main(p)
