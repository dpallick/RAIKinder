# RAIKinder

A proof of concept for value-steering generative robot skills in KinDER. The retrieval experiment proposes grasp-side parameters, while the DynPushT2D experiment generates and steers multi-step continuous action sequences.

## Installation

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
```

## Run an experiment

Run the default experiment (one obstacle, random layout):

```bash
MPLCONFIGDIR=/tmp/rai-mpl .venv/bin/python skill_experiment.py
```

Choose a layout and obstacle count, and save to a separate output directory:

```bash
MPLCONFIGDIR=/tmp/rai-mpl .venv/bin/python skill_experiment.py \
  --obstructions 3 --layout scattered --output results_scattered
```

Available layouts are `random`, `corridor`, and `scattered`. The default run writes its generated data, model, metrics, plots, and videos to `results_v2/`; use `--output` to choose another location. To record videos for an experiment:

```bash
MPLCONFIGDIR=/tmp/rai-mpl .venv/bin/python record_skill_videos.py \
  --results results_v2
```

### DynPushT2D action steering

Collect successful action demonstrations using the on-screen controls (WASD
moves the dot, N starts a new random scene, and Q saves and quits):

```bash
MPLCONFIGDIR=/tmp/rai-mpl .venv/bin/python collect_pusht_demos.py \
  --output data/pusht_success_demos.npz --target 30
```

Train and evaluate a conditional diffusion model that proposes sequences of
continuous 2D actions. It executes the first few actions, then replans from the
new observation. The critic scores each candidate sequence by its predicted
terminal pose score.

```bash
MPLCONFIGDIR=/tmp/rai-mpl .venv/bin/python pusht_action_steering.py \
  --demonstrations data/pusht_success_demos.npz
```

The PushT variant keeps the movable T at its original size, renders a goal
marker 2 times thicker, and accepts position error below 0.10 per axis and
orientation error below 20 degrees. Metrics, model, training data, and plots
are saved under `results_pusht/`.

To collect the two-stage held-out dataset (100 starts, 8 ordered first-skill
samples per start, and 4 second-skill rollouts from every endpoint):

```bash
MPLCONFIGDIR=/tmp/rai-mpl .venv/bin/python pusht_two_skill_experiment.py \
  --model reslog/pusht_relative_success_critic/models.pt \
  --config reslog/pusht_relative_success_critic/config.json \
  --starts 100 --first-samples 8 --second-repeats 4 \
  --output reslog/pusht_two_skill_100
```

The run writes `first_skill_samples.csv` (all 800 candidates and both selector
scores), `second_skill_rollouts.csv` (all 3,200 continuation outcomes and
executed actions), `per_start_summary.csv`, and `aggregate_summary.csv` for
N=1, 2, 4, and 8. In this PushT implementation, the second skill is the same
frozen diffusion policy continued closed-loop from each first-skill endpoint;
it is not a separately trained skill.

## Tests

```bash
MPLCONFIGDIR=/tmp/rai-mpl .venv/bin/python test_simulator.py
MPLCONFIGDIR=/tmp/rai-mpl .venv/bin/python test_retrieval_skills.py
MPLCONFIGDIR=/tmp/rai-mpl .venv/bin/python test_clutter.py
MPLCONFIGDIR=/tmp/rai-mpl .venv/bin/python test_corridor.py
MPLCONFIGDIR=/tmp/rai-mpl .venv/bin/python test_scattered.py
```

## File structure

```text
.
├── skill_experiment.py        # Main data collection, training, and evaluation
├── retrieval_skills.py        # KinDER environment and pick/place execution
├── corridor_env.py            # Custom corridor and scattered layouts
├── run_obstacle_sweep.py      # Runs missing experiments for 1–10 obstacles
├── plot_obstacle_sweep.py     # Plots the obstacle-count sweep
├── plot_results.py            # Summarizes existing experiment results
├── record_skill_videos.py     # Records skill-chain evaluation videos
├── experiment.py              # Earlier short-horizon diagnostic
├── pusht_action_steering.py   # Multi-step action diffusion and critic steering
├── pusht_two_skill_experiment.py # Exhaustive held-out two-stage outcome data
├── collect_pusht_demos.py     # Keyboard teleoperation for successful PushT demos
├── record_videos.py           # Video replay for the earlier diagnostic
├── requirements.txt           # Python dependencies
├── .gitignore                 # Excludes local data and generated outputs
└── results*/                  # Local generated experiment outputs (ignored by Git)
```
