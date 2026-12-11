# Adaptive Reward Shaping in Flappy Bird

CS175 project comparing four Double DQN training methods, three reward strategies,
and five training seeds. Run commands below from the repository root.

Open **[project.ipynb](project.ipynb)** at the repository root to run the demo, or
**[project.html](project.html)** to view its saved outputs. The root notebook reads
its small demo assets from the adjacent `project.zip` into a temporary directory.
Its outputs start empty and appear inline only when run; it saves no models or
result files and cleans up temporary assets and plotting caches at completion.
The HTML and submission ZIP retain executed outputs for grading.

## Repository layout

| Path | Contents |
|---|---|
| `src/` | All Python source, tests, and submission builder |
| `data/demonstrations/` | Original human gameplay and the combined training dataset |
| `checkpoints/` | 120 original best/final checkpoints used by the report |
| `results/` | Training and original evaluation CSVs, including reward-selection evidence |
| `reports/final_evaluation/` | Fresh evaluation data, summaries, statistics, and plots |
| `reports/controller_analysis/` | Offline controller selection results |
| `presentation_videos/` | All gameplay videos and their selection metadata |
| `project.ipynb` | Easily accessible runnable demo notebook |
| `project.html` | Saved notebook outputs, viewable without running Python |
| `project.zip` | Ready-to-upload course submission and root notebook assets |
| `requirements.txt` | Dependencies for the code and submission notebook |

The original experiments use `default_reward`, `fixed_reward`, and
`adaptive_reward` folders. Historical checkpoint metadata is preserved and remains
compatible with these names. Generated caches, redundant console logs, and the
unpacked submission copy are omitted; all report data and videos are retained.

## Setup and tests

Use the existing `.venv`, or install dependencies in a Python environment:

```sh
python -m pip install -r requirements.txt
.venv/bin/python -m unittest discover -s src -p 'test_*.py'
```

## Retrain a model

```sh
.venv/bin/python src/train.py train --model baseline --reward combined_adaptive --run-name rerun1
```

This trains all five seeds (123, 456, 789, 1024, 2026), each for 200,000 steps,
and evaluates best/final checkpoints on 100 games. Outputs are saved in
`checkpoints/adaptive_reward_rerun1/` and `results/adaptive_reward_rerun1/`.
Existing models are never overwritten. Omit `--run-name` for a timestamped run.

- Models: `baseline`, `demos`, `success`, `success_combined`, or `all`.
- Main rewards: `default`, `combined_fixed`, `combined_adaptive`.
- Individual rewards: `alignment_linear`, `pipe_quadratic_w0005`, `survival_exponential_w0025`.
- `--seeds 123` selects a subset; the default is all five.
- `--dry-run` previews jobs; `--smoke` uses 1,200-step runs in separate folders.
- Use a new run name to restart an interrupted run; training does not resume replay state.

## Evaluate and record

```sh
.venv/bin/python src/train.py evaluate --model baseline --reward combined_adaptive --run-name rerun1 --episodes 500 --game-seed 30000
.venv/bin/python src/record_best_gameplay.py --model baseline --reward combined_adaptive --run-name rerun1 --output presentation_videos/rerun1.mp4
```

Omit `--run-name` to use the original checkpoints. Evaluation accepts
`--checkpoint best`, `last`, or `both` (default). Output filenames distinguish
training seeds, game seeds, episode counts, and checkpoint selection.

```sh
.venv/bin/python src/final_evaluation.py
.venv/bin/python src/analyze_controller.py --output /tmp/flappy-controller-analysis
```

Full report evaluation reuses validated cached games. Controller analysis uses only
original default and selected individual-reward runs, excluding later reruns.
Comparisons use five independent training seeds; presentation videos show selected
games rather than representative performance estimates.

## Course submission

Upload `project.zip`. It contains a single `project/` directory with a runnable
notebook, executed HTML export, per-file README, three inference models, small
sample data, and all Python source in `src/`. Extract the ZIP to view the notebook
or HTML. No training or downloads occur during notebook execution.

Rebuild after source changes:

```sh
.venv/bin/python src/build_submission.py
```

The builder stages files in a temporary directory, executes the notebook in a
standalone copy, verifies runtime under one minute and data under 5 MB, and
refreshes `project.zip`, `project.ipynb`, and `project.html`. It leaves no duplicate unpacked code in the repository.
