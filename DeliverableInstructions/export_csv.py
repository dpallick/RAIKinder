"""Export the CALVIN run data in the group's shared format: one row per (start, sample, repeat of the second skill).

Only held-out start states are exported: the learned selector (boosted-tree value function on 27 simulator-state
inputs) was trained on measurement batches 1 and 2 plus the pilot and paired run, and fixed before these were run.
Scores are all "higher is better". Usage: export_csv.py OUT.csv HELDOUT_BATCH [HELDOUT_BATCH ...]
"""
import csv, glob, json, sys
import numpy as np
OUT, HELD = sys.argv[1], sys.argv[2:]
ROOT = "/oscar/data/gdk/lzheng35/rai-calvin/results"
SW = np.array([0.27980308053048975, 0.023739273400879772, 0.5706737502343485])
TRAIN = ["measure_switch_on_10258521", "measure_switch_on_10332037"]
src = open("/oscar/data/gdk/lzheng35/rai-calvin/scripts/confirm.py").read().split("print(f\"training states")[0]
C = np.load(f"{ROOT}/pickers/closeness_heldout.npz", allow_pickle=True)
pos = {(k[0], int(k[1]), int(k[2])): i for i, k in enumerate(C["keys"])}
BUDGET = 100
cols = ["domain", "condition", "request", "batch", "start_id", "sample", "first_skill_success", "first_skill_did_request",
        "handoff_var", "first_skill_steps", "score_value_function", "score_dynaguide_objective", "score_dynaguide_state_distance",
        "score_arm_to_switch_distance", "repeat", "second_skill_success", "second_skill_steps", "second_skill_on_within_300"]
n_rows = n_start = n_end = 0
with open(OUT, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=cols); w.writeheader()
    for b in HELD:
        sys.argv = ["x", TRAIN[0], TRAIN[1], b]
        ns = {}
        exec(src, ns)                       # same fixed model: trained on batches 1-2 + pilot + paired run
        m = ns["m"]
        starts = set()
        for p in sorted(glob.glob(f"{ROOT}/{b}/shard_*.jsonl")):
            for l in open(p):
                r = json.loads(l); starts.add(r["index"])
                base = {"domain": "CALVIN tabletop", "condition": "pretrained policy, unguided predecessor", "request": f"switch_on_within_{BUDGET}_steps",
                        "batch": b, "start_id": f"{b}:{r['index']}", "sample": r["a"], "first_skill_success": int(r["a_label"] != "no_behavior"),
                        "first_skill_did_request": int(r["switch_on_after_A"]), "handoff_var": r["a_label"], "first_skill_steps": r["a_len"]}
                if r["switch_on_after_A"]:
                    w.writerow(base); n_rows += 1   # the predecessor turned the switch on itself: no second-skill runs exist
                    continue
                x = np.array([r["end_robot"][:3] + r["end_scene"]])
                i = pos[(b, r["index"], r["a"])]
                base.update({"score_value_function": round(float(m.predict_proba(x)[0, 1]), 6),
                             "score_dynaguide_objective": round(float(C["dyn_score"][i]), 6),
                             "score_dynaguide_state_distance": round(-float(C["dyn_state_min"][i]), 4),
                             "score_arm_to_switch_distance": round(-float(np.linalg.norm(np.array(r["end_robot"][:3]) - SW)), 6)})
                n_end += 1
                for rep, t in enumerate(r["t_switch"]):
                    w.writerow({**base, "repeat": rep, "second_skill_success": int(t is not None and t <= BUDGET),
                                "second_skill_steps": "" if t is None else t, "second_skill_on_within_300": int(t is not None)})
                    n_rows += 1
        n_start += len(starts)
print(f"EXPORT_DONE rows={n_rows} start_states={n_start} endings_with_second_skill_runs={n_end} -> {OUT}")
