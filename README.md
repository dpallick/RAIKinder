# Retrieval experiment (v2)

## More naturally scattered obstacles

The latest layout, `scattered`, keeps three obstacles between the purple target block and brown goal but samples each position independently across a broad band. Longitudinal positions vary from 18–82% of the target-to-goal distance; lateral offsets vary up to 0.32 world units (or 20% of that distance). Obstacles no longer have equal spacing or need to touch the centerline. Rotations and sizes vary, with the same collision-free reset checks and native physics. This remains a custom initialization distribution.

```sh
MPLCONFIGDIR=/tmp/rai-mpl .venv/bin/python skill_experiment.py --obstructions 3 --layout scattered --output results_scattered
MPLCONFIGDIR=/tmp/rai-mpl .venv/bin/python record_skill_videos.py --results results_scattered
MPLCONFIGDIR=/tmp/rai-mpl .venv/bin/python test_scattered.py
```

Models and videos are regenerated for this layout in `results_scattered`. Older corridor results are preserved. Layout tests verify the placement band, separation, lateral variation and seed reproducibility.

## Obstacles between the target and goal

Use the new `corridor` layout to place three red obstacles along the line between the purple **target block** and the brown goal region. The purple circle is the robot. This is a custom reset distribution, not the benchmark's original random layout: start/goal pairs are resampled until there is room for the clutter, and obstacle centers are spaced along their connecting line with small random offsets and random rotations. Every obstacle intersects that line. Robot, target, goal, and obstacles start separated; the native physics and goal test remain unchanged.

```sh
MPLCONFIGDIR=/tmp/rai-mpl .venv/bin/python skill_experiment.py --obstructions 3 --layout corridor --output results_corridor
MPLCONFIGDIR=/tmp/rai-mpl .venv/bin/python record_skill_videos.py --results results_corridor
MPLCONFIGDIR=/tmp/rai-mpl .venv/bin/python test_corridor.py
```

The models are retrained on this distribution. `results_corridor/layout_preview.png` shows the first evaluation scene before movement. Videos use the same first three held-out scenes for each method. Existing random-layout outputs are preserved. Layout is included in the dataset cache signature, so incompatible datasets cannot be reused silently. The corridor sampler is intended for small obstacle counts; it reports an error if enough space cannot be found.

## Adjustable clutter

For a moderate increase, use **three randomly generated obstructions** (the same native environment class, with `num_obstructions=3`). The official ten-obstruction variant is also available as a stress test. Scene positions are still randomly generated; no scene filtering or manual layouts are used. Both the diffusion context and critic features include every obstacle's pose and dimensions. Models are retrained for each obstacle count.

```sh
MPLCONFIGDIR=/tmp/rai-mpl .venv/bin/python skill_experiment.py --obstructions 3 --output results_o3
MPLCONFIGDIR=/tmp/rai-mpl .venv/bin/python record_skill_videos.py --results results_o3
# Harder stress test:
MPLCONFIGDIR=/tmp/rai-mpl .venv/bin/python skill_experiment.py --obstructions 10 --output results_o10
MPLCONFIGDIR=/tmp/rai-mpl .venv/bin/python record_skill_videos.py --results results_o10
```

Latest run (24 unseen scenes, one training seed): three obstacles yielded 13/24 successes for the diffusion-skill baseline, 8/24 for balanced unsteered, and 11/24 for balanced steered. Ten obstacles yielded 4/24, 1/24, and 5/24 respectively. Steering did not outperform the baseline in the moderate-clutter run.

The dataset cache checks scene count and obstacle count before reuse. Original `results_v2` artifacts are retained. Old caches lacking `data_config.json` are deliberately rejected for retraining; use a fresh output directory. The controllers still attempt direct pick-and-place without rearranging clutter, so densely obstructed scenes may fail before any motion. Videos retain these failures.


The original approach-only diagnostic below did not solve retrieval. Use this version for actual grasp/transport/placement behavior on the **unchanged random initialization distribution** of ClutteredRetrieval2D-o1. Previous files and results are preserved.

```sh
uv pip install --python .venv/bin/python -r requirements.txt
MPLCONFIGDIR=/tmp/rai-mpl .venv/bin/python skill_experiment.py
MPLCONFIGDIR=/tmp/rai-mpl .venv/bin/python record_skill_videos.py
MPLCONFIGDIR=/tmp/rai-mpl .venv/bin/python test_retrieval_skills.py
```

The v2 experiment is explicitly **hybrid**: a conditional DDPM proposes one of four grasp sides; official KinDER parameterized skills plan and execute collision-aware approach, vacuum grasp, transport, and placement. This is not an end-to-end low-level diffusion policy. All three methods share the same motion controllers, fixed mid-edge grasp ratio and arm length, and target orientation aligned to the goal. No obstacle removal or replanning is added; infeasible grasps and motion-planning failures are counted as failures.

The critic predicts complete-chain success from initial scene geometry and candidate grasp side. Targets come from actual skill-chain executions, not distance reduction. Of 80 random collection scenes, 64 train the models and 16 select the critic checkpoint. Evaluation uses 24 separate seeds starting at 10000, without filtering scenes. This is one training seed and a small experiment, not a benchmark claim.

Comparisons: (1) diffusion trained on feasible grasp examples using their natural frequencies, (2) a diffusion model trained with inverse grasp-side-frequency weighting, without steering, and (3) that same balanced model with learned value selection among 16 samples. Baselines each select one sample. The latter two share sampling seeds; the unsteered choice is the first candidate in the steered candidate pool. Balancing is a data-reweighting ablation, **not** implementation of the PDF's PPO rarity-reward objective. The critic can filter failed grasps as well as failed handoffs, so an improvement alone does not isolate skill-handoff gains. Low-level motion planning is model based in every condition; only the steered condition uses learned candidate scores, with no candidate rollout oracle at selection time.

Outputs are in `results_v2/`. Videos concatenate the first three held-out scenes, including failures, with actual success labels. A planning failure can leave the robot stationary; it is not replaced with a fabricated trajectory. `data.npz` stores every candidate and outcome, including failures. Delete it or use a new `--output` folder to recollect data with a different scene count.

Official skills source: https://github.com/Princeton-Robot-Planning-and-Learning/kinder-baselines/tree/0c13d8bb70d7edbb605db166dbfc82d1c2a432fd/kinder-models . The dependency is pinned to this revision. The environment package remains kindergarden 0.2.5.

---

# KinDER steering proof of concept — original diagnostic

A small CPU experiment on **real** `kinder/ClutteredRetrieval2D-o1-v0` (kindergarden 0.2.5).

## Run

```sh
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
MPLCONFIGDIR=/tmp/rai-mpl .venv/bin/python experiment.py
```

Outputs in `results/`: comparison and training PNGs, episode-level JSON, configuration, model checkpoint, and collected training data. Defaults: 20 collection scenes, 12 unseen evaluation scenes, 1,500 updates, 16 candidates, four repeated actions per chunk. Training/validation split is by scene; evaluation seeds start at 10000.

## What is implemented

A conditional 32-step DDPM learns normalized five-dimensional action proposals from exploratory simulator data. A separate MLP learns W(s,a), the **four-step change in a dense geometric potential**, plus a five-point terminal success bonus. The potential is minus robot-to-block distance minus twice block-to-region distance. The diffusion policy is frozen at evaluation, and the critic ranks its candidate actions. Every selected action is executed using KinDER's collision and manipulation physics.

Three conditions:

- Diffusion baseline: one sample.
- Without steering: random selection among 16 samples.
- With steering: maximum predicted rollout value among the same-sized candidate pool.

The latter two use matched scene seeds and diffusion random seeds. Their states naturally diverge after selection. The single-sample diffusion baseline is distributionally equivalent to random-of-N unsteered sampling; its distinction is sampling cost, not a different trained policy. No simulator lookahead is used for evaluation selection.

## Scope and limitations

This is a **short-horizon value-steering diagnostic**, not a successful full retrieval solver or a reproduction of published Diffusion Policy. Training proposals are exploratory, not expert demonstrations. Repeated actions are a restricted chunk parameterization. Observations use 12 pose features, omitting dimensions and grasp state. Dense geometric progress can disagree with successful retrieval; report the separate environment termination metric. Zero success must not be interpreted as solved retrieval. Shaded bands show scene standard errors, not uncertainty across training runs.

The project PDFs motivate sample ranking. This implementation does **not** yet learn downstream skill initiation probabilities, chain values, symbolic planning, or implement the rarity-reward diffusion fine-tuning objective. It also does not establish superiority over the official KinDER diffusion baseline. Next: collect successful grasp/transport demonstrations, represent grasp state and object geometry, train a terminal-success critic over complete skill rollouts, and repeat across training seeds. Comparing original vs diversity-trained diffusion requires a fourth condition to separate policy training from selection.

Sources: https://prpl-group.com/kinder-site/environments/clutteredretrieval2d/index.html and the two user-provided project PDFs. Their CALVIN/cluster suggestions are background, not setup instructions for this implementation.

## Replay videos

Run `MPLCONFIGDIR=/tmp/rai-mpl .venv/bin/python record_videos.py` to replay all three saved models on held-out scene 10000. Use `--seed 10001` for another scene. Videos are saved under `results/videos/`, with method labels and step counters, at 20 fps. The recorder verifies decoded frame counts and checks replay outcomes against the existing metrics when the scene is present. No retraining is needed.

## Cross-experiment plots

Run `MPLCONFIGDIR=/tmp/rai-mpl .venv/bin/python plot_results.py` to regenerate three PNG and SVG figures in `plots/`:

- `success_vs_obstacle_count`: 1, 3, and 10 obstacles, using only original random-layout runs.
- `success_by_layout`: original random, centerline, and scattered layouts, holding obstacle count at three.
- `failure_breakdown_scattered`: success and observed failure stages for the latest scattered layout.

`plots/summary.json` records the input sources, counts, rates, and intervals. Every condition has 24 held-out scenes and one training seed, with models retrained for each condition. The 95% Wilson intervals describe scene-level binomial uncertainty, not training-seed variability or paired significance. Lines connect measured obstacle counts only. The older zero-success action-level diagnostic is excluded because it used a different method. These plots do not establish statistical superiority of steering. No new experiments were run to produce the plots.

## Complete 1–10 obstacle sweep (plain NumPy/Matplotlib)

```sh
MPLCONFIGDIR=/tmp/rai-mpl .venv/bin/python run_obstacle_sweep.py
MPLCONFIGDIR=/tmp/rai-mpl .venv/bin/python plot_obstacle_sweep.py
```

The sweep reuses validated completed counts and runs missing counts, at most three processes at a time. Every count uses the original random layout, 80 collection scenes (64 train / 16 validation), and 24 held-out scenes per approach. The training seed is zero. This is **not** the scattered-layout distribution. Counts between 1 and 10 are measured, not interpolated.

`plots/success_vs_obstacles_1_to_10.png` is a standard Matplotlib line plot with NumPy arrays and no custom styling. An SVG and a separate confidence-interval plot are also saved. `plots/obstacle_sweep.npz` contains:

- `obstacle_counts`: shape (10,), values 1–10.
- `methods`: shape (3,), method names in plotted order.
- `seeds`: shape (24,), held-out scene seeds.
- `success`: shape (3, 10, 24), actual Boolean episode outcomes.
- `success_rate`, `ci_low`, `ci_high`: shape (3, 10), rates and 95% Wilson bounds as fractions.

The plain plot shows point estimates; uncertainty remains substantial with 24 scenes and one training seed. The optional interval plot quantifies scene-level uncertainty, not variability from retraining.
