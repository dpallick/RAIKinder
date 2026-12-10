"""Recompute selector, hindsight-oracle, and coverage rates from the exported CSV.

Usage: python3 recompute_candidate_table.py online_final_chunk_all_candidates1321_1440.csv
Requires only the Python standard library.
"""

import argparse
import csv
from collections import defaultdict
from statistics import mean


def load(path):
    layouts = defaultdict(lambda: defaultdict(list))
    with open(path, newline="") as file:
        for row in csv.DictReader(file):
            layouts[int(row["layout_seed"])][int(row["candidate_index"])].append(row)
    for candidates in layouts.values():
        assert sorted(candidates) == list(range(8))
        for rows in candidates.values():
            assert [int(row["b_trial_index"]) for row in rows] == list(range(4))
    return layouts


def candidate_rate(rows):
    return mean(int(row["chain_success"]) for row in rows)


def choose(candidates, budget, method):
    if method == "unsteered":
        return 0
    eligible = [i for i in range(budget) if candidates[i][0]["a_success"] == "1"]
    if method == "chunk_critic":
        return max(range(budget), key=lambda i: float(candidates[i][0]["chunk_critic_score"]))
    if not eligible:
        return 0
    score_column = {
        "conveyor_rule": "projected_conveyor_clearance",
        "terminal_scorer": "terminal_scorer_probability",
    }[method]
    return max(eligible, key=lambda i: float(candidates[i][0][score_column]))


def summarize(layouts):
    methods = ("unsteered", "conveyor_rule", "terminal_scorer", "chunk_critic")
    print(f"Layouts: {len(layouts)}; each has 8 ordered A candidates x 4 B trials")
    print("N,unsteered,conveyor_rule,terminal_scorer,chunk_critic,"
          "hindsight_oracle,any_success_coverage")
    for budget in (1, 2, 4, 8):
        rates = defaultdict(list)
        for candidates in layouts.values():
            per_candidate = [candidate_rate(candidates[i]) for i in range(budget)]
            for method in methods:
                rates[method].append(per_candidate[choose(candidates, budget, method)])
            rates["hindsight_oracle"].append(max(per_candidate))
            rates["any_success_coverage"].append(float(any(rate > 0 for rate in per_candidate)))
        names = (*methods, "hindsight_oracle", "any_success_coverage")
        print(",".join([str(budget), *(f"{mean(rates[name]):.4f}" for name in names)]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_path", help="full candidate-level evaluation CSV")
    args = parser.parse_args()
    summarize(load(args.csv_path))
