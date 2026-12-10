"""Confirmation test of ONE picker chosen in advance, on a batch it has never seen.

Picker fixed before this batch was run: boosted-tree value function V(s, switch-on) on 27 inputs
(arm tip position + scene state), trained on measurement batches 1 and 2 plus the pilot and paired
run. Test: batch 3. Compared with a random pick and the simulator pick (B repeats 0-2 of each
candidate), all scored on B repeats 3-4. No other model or setting is tried on batch 3.
"""
import collections, glob, json, sys
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

ROOT = "/oscar/data/gdk/lzheng35/rai-calvin/results"
TRAIN, TEST, H = sys.argv[1:3], sys.argv[3], 100
rng = np.random.default_rng(0)
hit = lambda ts: np.array([t is not None and t <= H for t in ts], dtype=float)

def load(b):
    X, Hh, g = [], [], []
    for p in sorted(glob.glob(f"{ROOT}/{b}/shard_*.jsonl")):
        for l in open(p):
            r = json.loads(l)
            if not r["switch_on_after_A"]:
                X.append(r["end_robot"][:3] + r["end_scene"]); Hh.append(hit(r["t_switch"])); g.append(r["index"])
    return np.array(X), np.stack(Hh), np.array(g)

Xs, Hs = [], []
for b in TRAIN:
    X, Hh, _ = load(b); Xs.append(X); Hs.append(Hh)
by = collections.defaultdict(list)
for p in sorted(glob.glob(f"{ROOT}/pilot_switch_on_10233619/*.jsonl")):
    for l in open(p):
        r = json.loads(l); by[r["index"]].append(r)
ex, eh = [], []
for v in by.values():
    ex.append(v[0]["end_tcp"] + v[0]["end_scene"]); eh.append(hit([r["t_switch"] for r in v]))
fresh, after, arow = collections.defaultdict(list), collections.defaultdict(list), {}
for p in sorted(glob.glob(f"{ROOT}/paired_switch_on_10250716/shard_*.jsonl")):
    for l in open(p):
        r = json.loads(l)
        (fresh if r["cond"] == "fresh" else after if r["cond"] == "afterA" else collections.defaultdict(list))[r["index"]].append(r)
        if r["cond"] == "A": arow[r["index"]] = r
for v in fresh.values():
    ex.append(v[0]["start_tcp"] + v[0]["start_scene"]); eh.append(hit([r["t_switch"] for r in v]))
for i, v in after.items():
    ex.append(arow[i]["end_tcp"] + arow[i]["end_scene"]); eh.append(hit([r["t_switch"] for r in v]))
Xtr, Htr = np.concatenate(Xs + [np.array(ex)]), np.concatenate(Hs + [np.stack(eh)])
m = HistGradientBoostingClassifier(max_depth=3, max_iter=150, learning_rate=0.05, l2_regularization=1.0, random_state=0)
m.fit(np.repeat(Xtr, 5, axis=0), Htr.ravel())
X, Hh, g = load(TEST)
V = m.predict_proba(X)[:, 1]
q = Hh.mean(1)
sp = lambda a, b: float(np.corrcoef(np.argsort(np.argsort(a)), np.argsort(np.argsort(b)))[0, 1])
print(f"training states {len(Xtr)}   test endings {len(X)}   test start states {len(set(g))}   pooled success {Hh.mean():.3f}")
print(f"value function on the test batch: AUC {roc_auc_score(Hh[:, 3:].ravel(), np.repeat(V, 2)):.3f} (held-out repeats 3-4), "
      f"AUC {roc_auc_score(Hh.ravel(), np.repeat(V, 5)):.3f} (all repeats), rank correlation with success rate {sp(V, q):+.2f}")
print(f"simulator pick for reference: AUC {roc_auc_score(Hh[:, 3:].ravel(), np.repeat(Hh[:, :3].sum(1), 2)):.3f}")
groups = [np.where(g == i)[0] for i in sorted(set(g))]
groups = [x for x in groups if len(x) >= 2]
for N in [2, 4, 8]:
    res = collections.defaultdict(list)
    for x in groups:
        acc = collections.defaultdict(list)
        for _ in range(400):
            c = rng.choice(x, size=min(N, len(x)), replace=False); tie = rng.random(len(c))
            acc["random"].append(Hh[c[np.argmax(tie)], 3:].mean())
            acc["value function"].append(Hh[c[np.lexsort((tie, V[c]))[-1]], 3:].mean())
            acc["simulator pick"].append(Hh[c[np.lexsort((tie, Hh[c, :3].sum(1)))[-1]], 3:].mean())
            acc["value function, scored on all 5 repeats"].append(Hh[c[np.lexsort((tie, V[c]))[-1]]].mean())
            acc["random, scored on all 5 repeats"].append(Hh[c[np.argmax(tie)]].mean())
        for k, v in acc.items():
            res[k].append(np.mean(v))
    print(f"\nN={N}")
    for k, basek in [("random", None), ("value function", "random"), ("simulator pick", "random"),
                     ("value function, scored on all 5 repeats", "random, scored on all 5 repeats")]:
        v = np.array(res[k])
        if basek is None:
            print(f"   {k:42s} {v.mean():.3f}"); continue
        d = v - np.array(res[basek]); b = rng.integers(0, len(d), (5000, len(d)))
        print(f"   {k:42s} {v.mean():.3f}   gain over random {d.mean():+.3f} ({np.percentile(d[b].mean(1), 2.5):+.3f} to {np.percentile(d[b].mean(1), 97.5):+.3f})")
