# Adaptive Reward Shaping in Flappy Bird

Four Double DQN variants × three reward strategies × five training seeds.
Run commands from this directory with the existing `.venv` environment.

## Retrain a model on all five seeds

```sh
.venv/bin/python train.py train --model baseline --reward combined_adaptive --run-name rerun1
```

This trains seeds **123, 456, 789, 1024, 2026**, each for 200,000 environment steps,
then evaluates its best and final checkpoints on 100 games. Outputs go to
`checkpoints/adaptive_reward_rerun1/` and `results/adaptive_reward_rerun1/`.
The original final-project models remain in `checkpoints/adaptive_reward/`.

- Models: `baseline`, `demos`, `success`, `success_combined`, or `all`.
- Main rewards: `default`, `combined_fixed`, `combined_adaptive`.
- Individual rewards: `alignment_linear`, `pipe_quadratic_w0005`, `survival_exponential_w0025`.
- Omit `--run-name` to create a new timestamped run automatically.
- Use `--seeds 123` (or a list) to train fewer seeds; the default is all five.
- Add `--dry-run` to inspect the requested jobs without writing anything.
- Add `--smoke` for 1,200-step runs in a separate `_smoke` folder.

A run name cannot overwrite existing output for the selected model. To restart
an interrupted run or retrain again, choose a new name. This starts fresh; it does
not resume optimizer/replay state. Consolidated CSVs are saved after each seed,
without creating an archive or duplicate per-seed training CSVs.

## Evaluate or record gameplay

Evaluate a retrained model on 500 games across all five training seeds:

```sh
.venv/bin/python train.py evaluate --model baseline --reward combined_adaptive --run-name rerun1 --episodes 500 --game-seed 30000
```

Omit `--run-name` to evaluate the original final-project checkpoints. Use
`--checkpoint best` or `--checkpoint last` to select one checkpoint type (default:
both). Evaluation output names include game seeds, episode counts, checkpoint
selection, and training seeds to keep different evaluations separate.

```sh
.venv/bin/python record_best_gameplay.py --model baseline --reward combined_adaptive --run-name rerun1 --output presentation_videos/rerun1.mp4
```

## Code map

| File | Purpose |
|---|---|
| `dqn.py` | Network, replay, demonstration pretraining, checkpoints |
| `rewards.py` | Individual, fixed, and adaptive reward functions |
| `train.py` | One CLI for training and evaluation, including five-seed runs |
| `final_evaluation.py` | Original 12-condition report evaluation, statistics, and plots |
| `analyze_controller.py` | Offline selection of the adaptive controller |
| `record_best_gameplay.py` | Gameplay video export |
| `test_project.py` | Agent and reward regression tests |
| `demonstrations/package_demos.py` | Rebuild the demonstration dataset from original episodes |

```sh
.venv/bin/python -m unittest test_project
.venv/bin/python final_evaluation.py
.venv/bin/python analyze_controller.py --output /tmp/flappy-controller-analysis
```

`final_evaluation.py` targets the original final-project experiments and validates
cached results before reusing them. Use `train.py evaluate` for individual reruns.
Offline controller selection uses only default and selected individual-reward
training records, matching the original selection dataset.

## Report artifacts

- `checkpoints/{default_reward,fixed_reward,adaptive_reward}/`: all 120 original
  best/final checkpoints; matching `results/` folders contain training and original
  evaluation CSVs.
- `results/{alignment_reward,pipe_reward,survival_reward}/`: supporting evidence
  for selection of the three shaping components.
- `final_evaluation/`: 60,000 fresh evaluation episodes, summaries, statistical
  comparisons, and learning/performance plots. Use `condition_summary.csv` for
  model comparisons and `aggregate_summary.csv` for reward-strategy averages.
- `adaptive_offline_results/`: 972 controller rankings, recommendation, trajectories.
- `presentation_videos/`: all original videos and selection metadata.
- `demonstrations/`: original episodes, combined dataset, and dataset report.
- `final_training.log`, `final_evaluation.log`: historical execution records.

Original checkpoint metadata and historical logs retain their old experiment
names for provenance; loading supports the renamed folders without rewriting
model files. Earlier exploratory archives, smoke outputs, redundant ZIP exports,
and non-final checkpoints were removed.

Comparisons have five independent training seeds per condition. Videos select
high-scoring games for presentation and are not representative performance estimates.
