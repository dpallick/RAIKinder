# PushT handoff experiment: fresh-device launch preparation

## Objective for the coding agent

Prepare this repository so the user can launch the full PushT handoff experiment overnight from a fresh machine after cloning the GitHub repository. Attempt the preparation **in one focused pass**: inspect the repository and these instructions, implement the missing pieces, run the small validations, fix issues they reveal, document the exact launch command, and report readiness. Do not stop after giving a plan. Do not launch the 100+ held-out-start data collection during preparation.

The user specifically wants an experiment matching the shared deliverable protocol below. Calvin-specific environment details in the companion instructions are examples only; translate the protocol to PushT rather than importing Calvin’s switch task or state fields.

## Repository and relevant files

Repository root after clone:

```text
RAIKinder/
```

Read these files before editing:

```text
DeliverableInstructions/README (1).md
DeliverableInstructions/measure.py
DeliverableInstructions/export_csv.py
DeliverableInstructions/confirm.py
DeliverableInstructions/restore_test.py
DeliverableInstructions/first_behavior.py
DeliverableInstructions/example/README_candidate_study.md
DeliverableInstructions/example/recompute_candidate_table.py
DeliverableInstructions/example/online_final_chunk_all_candidates1321_1440.csv
```

The example CSV and README are the desired style of raw candidate-level data. Run its recomputation script and compare the output with its documented table to understand expected analysis behavior.

Inspect existing PushT implementation and supporting scripts:

```text
pusht_official_experiment.py
pusht_action_steering.py
pusht_two_skill_experiment.py
collect_oracle_pusht_demos.py
plot_two_skill_results.py
plot_pusht_results.py
requirements.txt
.gitignore
README.md
third_party/diffusion_policy/
```

Prior pilot outputs are under:

```text
reslog/official_pusht_small_pilot/
reslog/official_pusht_20min/
reslog/official_pusht_baseline/
```

They are pipeline diagnostics only. They used small training/evaluation splits and fewer than eight candidates and four repeats. Do not claim they satisfy the full deliverable. Older results under `reslog/pusht_two_skill_100/` used a different KinDER DynPushT2D environment and are not canonical PushT results.

## Fresh clone and machine setup

The repository includes the upstream Diffusion Policy source under `third_party/diffusion_policy/`, with local compatibility edits. Do not turn it back into an embedded Git repository or a bare gitlink. A regular clone must contain the source files and local edits.

The official pretrained low-dimensional PushT policy weights are not committed because they are large. Add or verify a reproducible download/setup script that retrieves the public official checkpoint into:

```text
data/diffusion_policy_pusht_transformer.ckpt
```

The script must verify the file exists, report its size, and verify a documented SHA-256 checksum when one is available. If the checkpoint URL changes or is unavailable, report that as a blocker rather than silently substituting another model. Generated data, checkpoints, virtual environments, and run outputs belong in ignored local paths; do not commit them.

Provide a GPU setup path for the target CUDA machine. Detect and report Python version, PyTorch version, CUDA availability, GPU name, simulator/physics versions, checkpoint hash, and policy inference settings. Keep the existing KinDER requirements functional; use a separate PushT requirements file or a clearly documented optional install if needed. Do not pin a CPU-only Torch build for the GPU run. Verify that fresh setup can import and instantiate the exact environment and policy.

At repository root, the basic clone should be reproducible using commands documented in README, such as:

```bash
git clone <repository-url> RAIKinder
cd RAIKinder
git submodule update --init --recursive  # only if the repository actually uses submodules
```

Because the PushT source is currently vendored as ordinary tracked files, the submodule command should not be required unless the repository structure has intentionally changed. Include checkpoint setup and CUDA environment commands after clone.

## Fixed PushT protocol to implement

Use the official pretrained PushT low-dimensional diffusion policy, frozen for all collection and evaluation. Do not silently train or replace that policy. The selector/value function is the only learned decision component for this study. Record the checkpoint identity/hash and inference settings in every run’s config.

Use an independent training split for the selector and a held-out evaluation split. Save the actual seed lists. No evaluation start, candidate outcome, or evaluation repeat may be used to train, tune, calibrate, or select the held-out selector.

For every held-out start:

1. Initialize a PushT scene with a reproducible seed and save its complete start state.
2. Draw **8 first-skill candidates** from the frozen policy from the same start state. Keep draw order exactly; `sample_index=0` is the first draw and defines the unsteered baseline.
3. Define Skill 1 explicitly as one sampled 8-action policy chunk executed from that start. Record its action sequence, executed steps, outcome, ending state, and handoff features.
4. From every eligible candidate ending, execute Skill 2 **4 times**. Before every repeat, restore the same ending state, reset the policy observation history, and use a distinct saved random seed.
5. Skill 2 continues the same frozen policy closed-loop from that handoff for up to 300 environment actions. Record first success step and whether it succeeded within the primary budget.

At 100 held-out starts this yields 800 first-skill candidates and 3,200 second-skill repeat rows, except where a documented first-skill completion policy applies.

### Domain, request, and outcome definitions

Use and record the following definitions unless repository inspection reveals a simulator/API conflict. If a change is required, document why and make it before the validation run, not after inspecting full evaluation results.

- `domain`: canonical PushT using the vendored official PushT simulator and official checkpoint.
- `request`: push the T into the goal pose.
- `condition`: frozen-policy Skill 1 followed by frozen-policy Skill 2; selector determines which sampled handoff is continued for the policy-level comparison.
- `skill1`: one sampled 8-action chunk from the frozen policy.
- `skill2`: closed-loop continuation of that frozen policy from the Skill-1 ending, at most 300 actions.
- PushT coverage is the intersection area between the T and goal, divided by goal area. The environment marks success above its 0.95 threshold.
- Primary `second_skill_success`: goal coverage exceeds 0.95 within **100 Skill-2 actions**.
- Also record `second_skill_success_within_300`, first-success step within 300, and actions actually executed. If never successful, the “steps to success” field is blank; the executed-step count remains populated.
- `first_skill_success` / `first_skill_did_request`: whether Skill 1 itself reaches coverage >0.95 during its eight actions. This must be explicitly handled: record it, mark it as an immediate chain completion, and exclude it from comparisons of Skill-2 success from candidate endings. Do not silently run Skill 2 or treat it as a regular handoff after the request has already been completed.
- First-behavior label: define and document a reproducible PushT label, for example `goal_reached`, `block_displaced`, `agent_moved_without_block_displacement`, or `no_behavior`. State the exact block displacement threshold and use it consistently. This is a PushT analogue to Calvin’s first-behavior label; do not reuse Calvin object names.
- `handoff_var`: save actual ending measurements rather than inventing one binary causal label: coverage, block-to-goal x/y position error, angular error, agent-to-block relative x/y position, block velocity x/y, and angular velocity. Document units and angle convention. A derived empirical label such as “at least one of four repeats succeeded” may be added but must be named as empirical, not ground truth about all possible successors.

If Skill 1 already reaches the goal, emit a complete identifiable row for that first skill with `first_skill_did_request=1`; set an explicit `second_skill_ran=0` and document the chosen CSV representation for the four nonexistent successor repeats. Never count missing repeats as ordinary Skill-2 failures. Make analysis handle these rows explicitly.

## State snapshot and repeatability requirements

Do not assume a PushT observation alone restores a physics state. Inspect the simulator and identify all state that affects the next transitions, including agent and block position, angle, linear/angular velocity, relevant physics state, goal pose, clock/termination state, and policy observation history.

Implement a snapshot/restore path or an equivalent deterministic replay method. Before collecting the small pilot:

1. Save a Skill-1 ending snapshot.
2. Restore it twice.
3. Replay the same fixed action sequence.
4. Compare body pose, velocities, coverage, and resulting state.
5. Save the maximum restore/replay error and the accepted tolerance.

If the simulator cannot reproduce sufficiently similar branches, correct that before continuing. Different random seeds do not replace restoring the same physical ending.

## Selector scores and policy comparisons

For each sample, save numeric, higher-is-better scores from each selector/rule before any Skill-2 outcome is observed. Do not save only the selected candidate. This enables candidate selection to be recomputed at N=1,2,4,8.

At minimum, implement and document:

- **Unsteered:** sample index 0.
- **Learned value function:** trained only on separate training starts; predicts the chosen downstream outcome/utility from start state and candidate action chunk or handoff features. State clearly which inputs it uses and whether it scores before or after executing Skill 1. It must produce scores for all eight candidates.
- **Hand-written rule:** choose one rule in advance and score every candidate. A reasonable PushT rule is immediate coverage after Skill 1, or negative T-to-goal pose error. Document formula, units, and tie handling. Do not change it after viewing held-out outcomes.
- **Empirical oracle:** choose based on observed Skill-2 outcomes only as a diagnostic. With four repeats it is noisy. Ideally split repeats for oracle selection and scoring; if the protocol requires four repeats total and no further repeats, label the oracle as optimistic in-sample hindsight and explain the bias.
- **Chain coverage:** fraction of starts for which at least one among the first N eligible candidate endings has a successful Skill-2 repeat. This is an availability statistic, not a selector.

Avoid calling a final-state heuristic a learned value function. Save selector checkpoints, feature schema, training seed list, labels/outcomes, and selector scores.

## Required raw CSV and related files

Main data table: one row per held-out `(start, sample, second-skill repeat)`. Candidate/sample-level columns repeat identically across the four repeat rows. Preserve all samples even if Skill 1 fails; document whether Skill 2 runs from such an ending. If Skill 1 completed the request, mark it as above and represent missing second-skill runs explicitly.

Include at least:

```text
domain,condition,request,batch,start_id,start_seed,
sample,sample_seed,first_skill_success,first_skill_did_request,
first_skill_behavior,first_skill_steps,first_skill_actions,
handoff_var,coverage_at_handoff,block_goal_dx,block_goal_dy,
block_goal_angle_error,agent_block_dx,agent_block_dy,
block_vx,block_vy,block_angular_velocity,
score_value_function,score_hand_rule,
repeat,second_skill_ran,second_skill_seed,second_skill_success,
second_skill_steps,second_skill_steps_executed,
second_skill_success_within_300,second_skill_final_coverage,
second_skill_max_coverage
```

Also save full states/actions in linked rollout files if embedding large JSON fields makes the CSV cumbersome. Include stable file IDs/paths so each row resolves to the exact trajectory. Preserve raw per-repeat outcomes; aggregate summaries and plots never replace the raw data.

Save alongside the CSV:

- Machine-readable frozen experiment config and data dictionary, with units and missing-value rules.
- Selector model, training metadata, seed split, and checkpoint hash.
- Restore/replay validation report.
- Progress log and safe resume/checkpointing behavior for interruptions; resume must not duplicate candidate/repeat keys.
- Environment, dependency, Python, CUDA/GPU, PyTorch, and physics-engine versions.

## Analysis and figures

Create an analysis script that reads only the saved raw CSV plus the frozen config. It must recompute selector choice and outcomes at N=1,2,4,8 and generate tables and plots for:

- Unsteered sample-0 success.
- Learned selector success.
- Hand-rule success.
- Empirical oracle (clearly labeled as noisy/optimistic if selection and scoring reuse the same repeats).
- Chain coverage.
- Success within 100 and within 300 actions.
- Paired per-start gains over unsteered, with a documented confidence interval method.

Use the same held-out starts for all methods and preserve per-start pairing. Validate that the recomputation script reproduces saved summaries from the CSV. Include figures with labels, sample counts, and uncertainty intervals. Do not overclaim from the small validation sample.

## GPU throughput and safe runtime planning

Check whether the fresh device has CUDA and a compatible GPU. The user expects the full run to use the GPU when available. Benchmark the official checkpoint and physics loop, then measure seconds per start/candidate/repeat. Policy inference is the likely bottleneck, but simulation is CPU-based.

Test batching policy predictions when it preserves the same policy and candidate semantics. You may test fewer diffusion denoising steps for speed, but compare success on the same fixed pilot starts against the official inference setting. Do not lower inference steps based on timing alone. Freeze the chosen setting before held-out collection and record it in config.

Give a measured full-run estimate that includes selector training data, held-out first-skill samples, every required Skill-2 repeat, export, and analysis. If runtime remains too long for overnight, implement or recommend an exact throughput improvement and measure it before calling the run ready.

## Small validation before launch

Complete a small but structurally complete validation, e.g. several separate training starts plus at least 3 held-out starts, 8 candidates per start, and 4 repeats per eligible ending. It must validate the actual intended schema and replay path, not the reduced 2-candidate pilot. At minimum check:

- Train/evaluation seed disjointness.
- Eight ordered candidate indices per held-out start; sample 0 remains the first draw.
- Four repeat rows per eligible ending with distinct saved seeds.
- The four repeats restore the same ending and start with fresh policy history.
- Per-sample selector/rule scores repeat identically across its rows and are computable without Skill-2 outcomes.
- First-skill completion cases and failed Skill-1 cases have explicit statuses.
- Expected row counts and uniqueness of `(start_id,sample,repeat)` keys.
- Recomputed N=1,2,4,8 summaries match saved metrics.
- Analysis plots can be regenerated from the CSV.

Do not begin the full 100+ start collection until this validation passes. Once ready, leave the exact command for the user to start the long run and stop there.

## Fresh-device launch instructions to leave behind

Update the root `README.md` and/or a PushT setup README with:

1. Clone command and working-directory command.
2. CUDA environment creation/install commands that do not replace CUDA Torch with CPU Torch.
3. Checkpoint download/verification command.
4. One short environment/policy smoke-test command.
5. The exact validated small-run command.
6. The exact full overnight launch command, with output path and resume behavior.
7. How to inspect progress, where CSV/config/checkpoints/plots will be written, and how to resume safely.

The full command should explicitly use 100+ held-out starts, 8 candidates and 4 repeats and should use only the frozen config/selector verified by the small run.

## Required final report to the user

After completing the preparation, report:

1. Launch-ready status and evidence.
2. Files changed and the role of each.
3. Small validation counts, row count, success totals, and restore error/tolerance.
4. CSV schema location and data files.
5. GPU name/CUDA/PyTorch, simulator/physics versions, policy checkpoint hash and inference steps.
6. Measured throughput and total run-time estimate.
7. The exact long-run command.
8. Any unresolved issue that prevents launch readiness.

Attempt to complete the preparation in one shot, fixing validation failures as you encounter them. Stop before starting the full long run.
