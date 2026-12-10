# CALVIN handoff experiment: what was run

One page for understanding the CALVIN domain of the handoff paper. Read this first, then `measure.py`.

## The experiment in five lines

1. Draw a start state on the CALVIN play table (switch off, other objects random). Record it so it can be restored.
2. **First skill (predecessor):** run the frozen pretrained diffusion policy, unguided, until its first behaviour ends
   (it moves a block, presses the button, moves the drawer or the door). Do this 8 times from the same start state.
3. **Second skill (successor):** from *every* ending, run the same policy guided by DynaGuide toward "switch on",
   5 times, up to 300 steps. Record the step at which the switch turned on.
4. A chain **succeeds** if the switch is on within **T = 100 steps** of the second skill starting.
5. Compare ways of choosing which of the N sampled endings to continue from.

Nothing is trained except the selector. Policy, dynamics model and guidance examples are DynaGuide's released files.

## Files

| File | What it is |
| --- | --- |
| `measure.py` | The experiment (steps 1 to 3). One JSON line per sampled ending, with the 5 second-skill times. |
| `confirm.py` | The learned selector and its test. |
| `export_csv.py` | Writes the runs in the group's shared CSV format. |
| `restore_test.py`, `first_behavior.py` | Helpers imported by the above (state restore, labelling the first behaviour). |
| `fig_main_handoff.pdf` | The main figure. |
| `calvin_handoff_runs.csv` | The raw run data for held-out start states (added when the last batch finishes). |

## The selectors being compared

| Name | How it picks an ending | Needs the simulator? |
| --- | --- | --- |
| Unsteered | Takes sample 0 (or a random one) | No |
| Learned value function | Boosted trees on 27 simulator-state numbers (arm tip position, scene state) predicting "switch on within 100 steps" | No, but it reads simulator state |
| DynaGuide objective | The dynamics model's own closeness-to-goal score | No |
| Oracle (simulator pick) | Runs the second skill from each ending and keeps the best; picked on some repeats, scored on others | Yes |
| Chain coverage | Not a selector: the chance that at least one of N sampled chains succeeds | n/a |

The value function was trained on earlier batches and fixed before the held-out batches were run.

## Results so far (59 held-out start states, N = 8)

| | Chain success | Gain over unsteered (95% interval) |
| --- | --- | --- |
| Unsteered | 0.66 | |
| Learned value function | 0.76 | +0.10 (+0.04 to +0.17) |
| Oracle (simulator pick) | 0.74 | +0.09 (+0.02 to +0.15) |
| DynaGuide objective | 0.59 | -0.07 (-0.15 to +0.02) |
| Chain coverage | 0.99 | |

Other facts: guided vs unguided second skill from fresh starts is 0.51 vs 0.11 at T = 100; second-skill success by
ending ranges from 0 of 5 to 5 of 5; the dependence on the ending fades as T grows and is gone by T = 300.

## CSV columns

`domain, condition, request, batch, start_id, sample, first_skill_success, first_skill_did_request, handoff_var,
first_skill_steps, score_value_function, score_dynaguide_objective, score_dynaguide_state_distance,
score_arm_to_switch_distance, repeat, second_skill_success, second_skill_steps, second_skill_on_within_300`

- One row per (start state, sample, repeat of the second skill). `sample` is the draw order, 0 to 7.
- All `score_*` columns are higher-is-better and were computed without running the second skill.
- `second_skill_success` uses T = 100. `second_skill_steps` is blank if the switch never turned on within 300 steps.
- `handoff_var` is what the first skill did. CALVIN has no known handoff variable; this is a proxy label.

## Things that will trip you up

- **About 1 sample in 5 has the first skill turning the switch on itself.** Those rows have
  `first_skill_did_request = 1` and no second-skill runs. Decide whether to count them as successes or exclude them.
- **The oracle is noisy.** It picks on 3 second-skill runs and is scored on the other 2, so it under-estimates the true
  maximum. That is why the learned selector can appear to beat it.
- **The first skill is not one skill.** It is whatever the unguided policy did first, and it stops the instant an object
  moves. Some "endings" are the gripper just touching a block.
- **Every rollout starts from a restored state:** positions are set, velocities are zero, and the policy's observation
  history is fresh.
- **The scripts are as-run and unreviewed.** They need the Oscar environment (DynaGuide, checkpoints, a GPU).
