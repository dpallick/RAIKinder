# Candidate-level data and evaluation protocol

## Files for analysis

Send these three files together:

1. `online_final_chunk_all_candidates1321_1440.csv` — every ordered A candidate and every B repeat (3,840 rows).
2. `recompute_candidate_table.py` — standard-library script that recomputes selector rates, an empirical hindsight oracle, and coverage from the CSV.
3. This note — task, parameters, columns, and interpretation.

The larger `online_final_chunk_all_candidates1321_1440.json` is optional. It contains the same outcomes grouped by layout, along with method selections and summary intervals. The repository's `evaluate_online_final_chunk.py` and four frozen checkpoints are needed only to rerun the simulator and model inference; they are not needed to analyze the CSV.

## What the experiment varies

**Domain:** seeded, kinematic 2D manipulation with a long blocking box, a conveyor, and two target deliveries. **Condition:** choose among the first N proposed *final chunks* of frozen diffusion Skill A, for N=1,2,4,8. **Request:** after A parks and releases the box, frozen learned Skill B must retrieve and deliver two targets sequentially. B's two retrievals use a learned waypoint/gripper-intent diffusion policy with a fixed collision-checked movement servo; the return between retrievals is scripted. Full-chain success requires both local A success and both B deliveries.

A scripted setup grasps the box. A then executes 32 carried-box actions shared by all candidates for that layout. From this one action-32 state, the policy samples eight ordered proposed final chunks; each contributes eight executed actions to complete the 40-action transport. A scripted handoff releases the box and returns the robot to B's start. **This is not eight complete A rollouts from reset.** `candidate_index=0` is the unsteered choice. The eight candidates are nested, so budget N means candidates `0` through `N-1`.

The box is locally successful for A when the executed transport and handoff leave it in a valid parking bay. Its position, heading, and conveyor velocity can nevertheless obstruct B's routes. Each valid ending is copied into four B runs. The four B seeds are paired across candidates within each layout. Failed A candidates remain in the CSV as chain failures; B is not run from them.

## Fixed run parameters and provenance

| Item | Value |
| --- | --- |
| Evaluation layout seeds | 1321–1440 inclusive, 120 layouts |
| A candidates per shared state | 8, retained in sample order |
| B repeats per candidate | 4, paired seeds across candidates |
| B action budget | 400 per retrieval (two retrievals form one B repeat) |
| Environment | `oriented_box`, eight-bay parking, conveyor retrieval geometry, conveyor speed 0.017, orientation-dependent direction |
| A checkpoint | `transport_eight_bay_diffusion.pt`, frozen; 2D movement actions, 16-step predictions, execute 8 at a time |
| B checkpoint | `skill_b_conveyor_orientation_prefix16_diffusion.pt`, frozen; 3D waypoint/gripper output, 4-step predictions, execute 2 at a time |
| Learned terminal scorer | `conveyor_terminal_scorer_dev.pt`; scores each *simulated A terminal state* |
| Learned chunk critic | `final_chunk_structured_critic.pt`; scores the observed action-32 state and proposed eight actions **before executing that candidate**, using an analytic geometric preview |
| Hand-written rules | `projected_conveyor_clearance` and `same_first_target_side`, both computed from simulated A terminal states |

The evaluator checks that these 120 layout seeds do not overlap the terminal scorer or chunk critic training layout seeds. The terminal scorer checkpoint lists training seeds in 120–839; the critic lists training seeds in 120–1199. This held-out statement concerns the **selectors**. The CSV is an evaluation output, not training data for these selectors.

## CSV columns

One row represents **one A candidate × one B repeat**. Candidate-level values repeat on four rows.

| Column(s) | Meaning |
| --- | --- |
| `domain`, `condition`, `request` | Fixed labels to identify the task and intervention in a combined table. |
| `layout_seed`, `decision_state`, `shared_a_prefix_actions` | Identify the held-out layout and the common action-32 state. |
| `candidate_index` | Sampling order, 0–7. Index 0 is unsteered. |
| `a_success`, `a_status`, `prefix_status` | Local Skill A outcome and diagnostic status. `a_success` is binary 0/1. |
| `handoff_var` | JSON record of terminal box pose, box velocity, and robot pose. There is no single binary handoff label in this task. Equivalent numeric fields are `box_x`, `box_y`, `box_heading`, `box_velocity_x`, `box_velocity_y`, `robot_x`, `robot_y`, and `robot_heading`. These are blank if A fails. |
| `chunk_critic_score` | Learned pre-execution ranking score for the proposed chunk; higher is preferred. |
| `terminal_scorer_probability` | Learned score for the simulated candidate ending; blank if A fails; higher is preferred. |
| `projected_conveyor_clearance`, `same_first_target_side` | Hand-written terminal-state rule scores; blank if A fails; higher is preferred. |
| `b_trial_index`, `b_seed` | Repeat index 0–3 and its reproducible policy seed; the same four seeds are reused for all eight candidates on a layout. |
| `b_ran`, `b_success`, `chain_success`, `b_status` | Binary run/success flags and B diagnostic. If A fails: `b_ran=0`, `b_success=0`, `chain_success=0`, `b_status=a_failed`. Otherwise B is run and chain success equals B success. |
| `b_completion_steps` | Simulated transitions across both B retrievals, including target switch and scripted return; **blank on failure**. This is not wall-clock time. |

The learned scores are sigmoid outputs used for **ranking**; they should not be assumed calibrated success probabilities. Terminal-state scores and hand-written rules have access to simulated A endings. The chunk critic is the selector in this dataset that ranks proposed chunks before their simulator transitions. None of the selectors uses the four B evaluation trials when choosing.

## Recompute from the CSV

Run from the repository root:

```bash
python3 docs/recompute_candidate_table.py \
  data/models/online_final_chunk_all_candidates1321_1440.csv
```

The script uses only Python's standard library. For each layout and N, it selects among candidate indices `0..N-1`, then averages the selected candidate's four `chain_success` values. The conveyor rule and terminal scorer rank only locally successful A candidates and fall back to candidate 0 if none succeeds. The chunk critic ranks all proposed chunks without seeing A's actual outcome. Ties choose the earliest candidate. The empirical hindsight oracle chooses the candidate with the highest **observed** four-repeat chain rate. Coverage means at least one candidate among the first N succeeded on at least one B repeat. The oracle uses the same four trials to choose and score, so it is an optimistic in-sample ceiling, not a deployable result.

| N | Unsteered | Conveyor rule | Terminal scorer | Chunk critic | Hindsight oracle | Any-success coverage |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 62.3% | 62.3% | 62.3% | 62.3% | 62.3% | 90.8% |
| 2 | 62.3% | 65.0% | 68.1% | 66.5% | 75.0% | 96.7% |
| 4 | 62.3% | 65.4% | 69.8% | 68.3% | 82.5% | 98.3% |
| 8 | 62.3% | 68.8% | 72.5% | 73.3% | 89.2% | 98.3% |

All CSV-derived selector rates match the saved evaluation. A succeeded for 936/960 candidates, so B was actually run 3,744 times; 96 rows mark failed-A candidates. Candidate B success rates differed across sampled endings on 118/120 layouts. With only four B repeats per ending, per-candidate rates and the hindsight oracle are noisy. The central observation is a **final-chunk** steering improvement, not evidence for steering at every A chunk.
