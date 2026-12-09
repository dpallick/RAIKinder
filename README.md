# RAIKinder

A small proof of concept for value-steering generative robot skills in KinDER's `ClutteredRetrieval2D` environment. A diffusion model proposes grasp-side parameters; an optional learned critic ranks candidate grasps by predicted complete pick-and-place success. KinDER's parameterized motion-planning skills perform execution.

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
├── record_videos.py           # Video replay for the earlier diagnostic
├── requirements.txt           # Python dependencies
├── .gitignore                 # Excludes local data and generated outputs
└── results*/                  # Local generated experiment outputs (ignored by Git)
```

## Method note

The current `balanced` condition reweights successful grasp-side examples. It is a data-reweighting baseline; it does not implement the proposed rarity-reward training objective. The current method proposes one of four grasp sides, while motion planning and continuous execution are handled by KinDER skills. Results are a proof of concept, not evidence of statistical superiority or an end-to-end diffusion controller.
