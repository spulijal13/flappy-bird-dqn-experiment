"""Build and execute the self-contained course submission from repository artifacts."""
from pathlib import Path
import hashlib
import json
import pickle
import shutil
import sys
import tempfile
import time
import zipfile

import nbformat as nbf
import numpy as np
import torch
from nbclient import NotebookClient
from nbconvert import HTMLExporter
from jupyter_client import AsyncKernelManager

ROOT = Path(__file__).resolve().parents[1]


def notebook():
    md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
    nb = nbf.v4.new_notebook(cells=[
        md('''# Adaptive Reward Shaping in Flappy Bird
**CS175 project — executable demonstration**

Can changing reward priorities improve Double DQN learning? We compared four training
methods with default, fixed, and adaptive rewards across five training seeds.
This notebook loads three pretrained **baseline** agents (training seed 123, best
validation checkpoints), predicts actions for real demonstration observations,
and runs short, greedy Flappy Bird simulations. No training or downloads occur.

Install `requirements.txt` once, select that Python environment as the notebook
kernel, and choose **Run All** from the repository root or extracted `project/` directory. Dependency
installation is separate from the under-one-minute demonstration runtime.
All paths are relative to this folder; CPU execution and headless rendering are used.'''),
        code('''import os, sys, time, random, json, tempfile
from pathlib import Path
started = time.perf_counter()
runtime_workspace = tempfile.TemporaryDirectory(prefix='flappy-notebook-')
sys.dont_write_bytecode = True
os.environ['MPLCONFIGDIR'] = str(Path(runtime_workspace.name) / 'matplotlib')
os.environ['XDG_CACHE_HOME'] = str(Path(runtime_workspace.name) / 'cache')
os.environ['SDL_VIDEODRIVER'] = 'dummy'
os.environ['SDL_AUDIODRIVER'] = 'dummy'
os.environ['PYGAME_HIDE_SUPPORT_PROMPT'] = '1'
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
import gymnasium as gym
import flappy_bird_gymnasium
from IPython.display import display
ROOT = Path.cwd()
# At the repository root, use the submission assets without adding duplicate folders.
if not (ROOT / 'models').is_dir() and (ROOT / 'project.zip').is_file():
    import zipfile
    with zipfile.ZipFile(ROOT / 'project.zip') as archive:
        archive.extractall(runtime_workspace.name)
    ROOT = Path(runtime_workspace.name) / 'project'
assert (ROOT / 'models').is_dir(), 'Open this notebook beside project.zip or inside the extracted project directory.'
sys.path.insert(0, str(ROOT / 'src'))
from dqn import DQN
torch.set_num_threads(1)
plt.rcParams.update({'figure.dpi': 100, 'axes.spines.top': False, 'axes.spines.right': False})
labels = ['Default', 'Fixed', 'Adaptive']
models = {}
for label in labels:
    model = DQN(12)
    model.load_state_dict(torch.load(ROOT / 'models' / (label.lower() + '.pt'), map_location='cpu', weights_only=True))
    models[label] = model.eval()
print('Loaded 3 trained Double DQN policies: 12 → 128 → 128 → 2, running on CPU.')'''),
        md('''## 1. Predictions on real human gameplay
The sample contains 128 evenly spaced transitions from the original 30-episode
human demonstration dataset. Each observation has 12 numerical features. Action
**0** means no flap; **1** means flap. Q-values estimate discounted return under
each model's reward scheme; they are not probabilities and their magnitudes should
not be compared across reward schemes. Agreement with a human is illustrative,
not an evaluation of gameplay quality.'''),
        code('''sample = np.load(ROOT / 'data' / 'demo_sample.npz', allow_pickle=False)
states = torch.tensor(sample['states'], dtype=torch.float32)
predictions = pd.DataFrame({'sample_index': sample['indices'], 'human_action': sample['actions']})
with torch.inference_mode():
    for label, model in models.items():
        q = model(states)
        predictions[label + '_action'] = q.argmax(1).numpy()
        if label == 'Adaptive':
            predictions['adaptive_Q_no_flap'] = q[:, 0].numpy().round(3)
            predictions['adaptive_Q_flap'] = q[:, 1].numpy().round(3)
display(predictions.head(12))
print(f"Sample data: {len(states)} real transitions; observations per state: {states.shape[1]}")'''),
        md('''## 2. Run the agents in the game
Each policy plays the same three game seeds (40000–40002), with no exploration.
Each episode stops on collision or after 600 steps. A capped episode is marked
explicitly; its score is a partial game score. This small, bounded demonstration
is not a replacement for the 60,000-episode report evaluation.

The snapshots show the adaptive agent's first game at several moments; the
trajectory plot compares all three agents on the first game seed.'''),
        code('''rows, trajectories, frames = [], {}, []
with torch.inference_mode():
    for label, model in models.items():
        env = gym.make('FlappyBird-v0', use_lidar=False,
                       render_mode='rgb_array' if label == 'Adaptive' else None)
        try:
            for game_seed in (40000, 40001, 40002):
                random.seed(game_seed)
                np.random.seed(game_seed)
                state, _ = env.reset(seed=game_seed)
                trace, total = [], 0.0
                terminated = truncated = False
                for step in range(600):
                    if label == 'Adaptive' and game_seed == 40000 and step in (0, 30, 60, 90):
                        frames.append((step, env.render().copy()))
                    trace.append(float(state[9]))
                    action = int(model(torch.as_tensor(state, dtype=torch.float32).unsqueeze(0)).argmax(1).item())
                    state, reward, terminated, truncated, info = env.step(action)
                    total += float(reward)
                    if terminated or truncated:
                        break
                rows.append(dict(policy=label, game_seed=game_seed, pipes=int(info['score']),
                                 steps=step+1, raw_return=round(total, 2), capped=not (terminated or truncated)))
                if game_seed == 40000:
                    trajectories[label] = trace
        finally:
            env.close()
games = pd.DataFrame(rows)
display(games)
fig, ax = plt.subplots(figsize=(8, 3))
for label, trace in trajectories.items():
    ax.plot(trace, label=label)
ax.invert_yaxis()
ax.set(xlabel='Game step', ylabel='Normalized bird vertical position', title='Same game seed, different trained policies')
ax.legend()
plt.tight_layout()
plt.show()
fig, axes = plt.subplots(1, len(frames), figsize=(3 * len(frames), 4), squeeze=False)
for ax, (step, frame) in zip(axes.flat, frames):
    ax.imshow(frame)
    ax.set_title(f'Adaptive: step {step}')
    ax.axis('off')
plt.tight_layout()
plt.show()'''),
        md('''## 3. Full experiment results (trained and evaluated offline)
These saved summaries cover **all 12 conditions**, each with five independent
training seeds. Every best/final checkpoint was evaluated on 500 shared fresh
game seeds. The figure shows means across the five training seeds, with error
bars representing the standard deviation of their means. These results describe
the full study, not just the three models demonstrated above.'''),
        code('''results = pd.read_csv(ROOT / 'data' / 'condition_summary.csv')
reward_labels = {'default': 'Default', 'combined_fixed': 'Fixed', 'combined_adaptive': 'Adaptive'}
model_order = ['baseline', 'demos', 'success', 'success_combined']
fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
for ax, kind, title in zip(axes, ['best', 'last'], ['Best validation checkpoint', 'Final checkpoint']):
    for i, (reward, label) in enumerate(reward_labels.items()):
        values = results[(results.reward_mode == reward) & (results.checkpoint == kind)].set_index('model').loc[model_order]
        ax.bar(np.arange(4) + (i-1)*.25, values.mean_pipes, .25, yerr=values.seed_sd, capsize=3, label=label)
    ax.set_xticks(np.arange(4), ['Baseline', 'Demos', 'Success', 'Combined'])
    ax.set_title(title)
    ax.set_ylabel('Mean pipes passed ± training-seed SD')
    ax.legend()
plt.tight_layout()
plt.show()
display(results.groupby(['reward_mode', 'checkpoint']).mean_pipes.mean().unstack().rename(index=reward_labels).round(3))'''),
        md('''## Interpretation and limitations
- Adaptive shaping has the highest overall final-checkpoint mean: **2.460** pipes,
  compared with **1.606** for default and **2.272** for fixed shaping.
- Adaptive baseline has the highest best-checkpoint mean (**4.119**), while fixed
  success replay has the highest final-checkpoint mean (**2.827**).
- Adaptation is not universally better; its effect depends on the training method.
  Five independent training seeds do not establish statistical superiority.
- The reward controller adjusts during training. At inference, a saved policy
  simply chooses the action with the highest Q-value; it does not keep adapting.
- Three seed-123 models and nine short games illustrate behavior, not the study's
  full variability. The saved full-study summaries provide the report evidence.

All team Python source is in `src/`. Full training datasets and 120 original
checkpoints remain in the repository; this submission intentionally includes
only the sample data and three inference policies used here.'''),
        code('''sample.close()
plt.close('all')
runtime_workspace.cleanup()
elapsed = time.perf_counter() - started
print(f'Notebook computation time: {elapsed:.2f} seconds (target: under 60 seconds).')
assert elapsed < 60, 'Runtime exceeded one minute on this machine.'
print('Complete: models loaded, sample predictions generated, nine games simulated, and report results displayed.')'''),
    ])
    nb.metadata.kernelspec = {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}
    return nb


def build(project):
    for folder in ('src', 'models', 'data'):
        (project/folder).mkdir(parents=True, exist_ok=True)
    for source in sorted((ROOT/'src').glob('*.py')):
        shutil.copy2(source, project/'src'/source.name)
    provenance = {'training_seed': 123, 'selection': 'Best validation checkpoint for each baseline reward; same training seed for all three.', 'models': {}}
    for label, folder in [('default','default_reward'),('fixed','fixed_reward'),('adaptive','adaptive_reward')]:
        path = ROOT/'checkpoints'/folder/'baseline_seed123_best.pt'
        checkpoint = torch.load(path, map_location='cpu', weights_only=False)
        torch.save(checkpoint['policy_net'], project/'models'/f'{label}.pt')
        provenance['models'][label] = dict(source=str(path.relative_to(ROOT)), source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(), training_steps=checkpoint['training_steps'], reward=checkpoint['metadata']['reward_mode'])
    with (ROOT/'data/demonstrations/human_demos_all.pkl').open('rb') as f:
        transitions = pickle.load(f)['transitions']
    indices = np.linspace(0, len(transitions)-1, 128, dtype=int)
    sample = [transitions[i] for i in indices]
    np.savez_compressed(project/'data/demo_sample.npz', indices=indices,
                        states=np.asarray([r[0] for r in sample],dtype=np.float32),
                        actions=np.asarray([r[1] for r in sample],dtype=np.int64),
                        rewards=np.asarray([r[2] for r in sample],dtype=np.float32),
                        next_states=np.asarray([r[3] for r in sample],dtype=np.float32),
                        dones=np.asarray([r[4] for r in sample],dtype=bool))
    shutil.copy2(ROOT/'reports/final_evaluation/condition_summary.csv', project/'data/condition_summary.csv')
    (project/'data/provenance.json').write_text(json.dumps(provenance,indent=2)+'\n')
    shutil.copy2(ROOT/'requirements.txt', project/'requirements.txt')
    from importlib.metadata import version
    distributions = (project/'requirements.txt').read_text().splitlines()
    (project/'tested_environment.txt').write_text('Python '+sys.version.split()[0]+'\n'+'\n'.join(f'{p.split("==")[0]}=={version(p.split("==")[0])}' for p in distributions)+'\n')
    nb = notebook()
    nbf.write(nb, project/'project.ipynb')
    # Execute an extracted-layout copy: no repository data or source paths are available to the notebook.
    with tempfile.TemporaryDirectory(prefix='flappy-submission-') as temp:
        standalone = Path(temp)/'project'
        shutil.copytree(project,standalone)
        started = time.perf_counter()
        manager = AsyncKernelManager(kernel_name='python3')
        manager.kernel_spec.argv = [sys.executable, '-m', 'ipykernel_launcher', '-f', '{connection_file}']
        client = NotebookClient(nb, km=manager, timeout=55, resources={'metadata':{'path':str(standalone)}})
        try:
            client.execute()
        finally:
            client._cleanup_kernel()
        duration = time.perf_counter()-started
        assert duration < 60, f'Notebook wall runtime: {duration:.2f}s'
    nbf.write(nb, project/'project.ipynb')
    html, _ = HTMLExporter(template_name='lab').from_notebook_node(nb)
    (project/'project.html').write_text(html)
    descriptions = {
        'README.md':'Submission setup instructions and one-line descriptions of every included file.',
        'project.ipynb':'Executed, runnable demonstration of three pretrained agents, real sample predictions, gameplay, and report results.',
        'project.html':'HTML export of the executed notebook with every cell output visible.',
        'requirements.txt':'Python dependencies to install once before running the notebook.',
        'tested_environment.txt':'Exact Python and package versions used to validate the submitted notebook.',
        'data/demo_sample.npz':'128 real human-gameplay transitions sampled evenly from the original dataset.',
        'data/condition_summary.csv':'Full-study metrics for 12 conditions at best and final checkpoints across five seeds.',
        'data/provenance.json':'Source checkpoint identifiers, hashes, training steps, and model-selection rationale.',
        'src/dqn.py':'Double DQN network, replay buffers, human pretraining, and checkpoint support.',
        'src/rewards.py':'Default, individual, fixed-combined, and adaptive-combined reward implementations.',
        'src/train.py':'Training and evaluation CLI with all five seeds and separate named reruns.',
        'src/final_evaluation.py':'Offline full-study evaluation, statistical comparisons, and report plots.',
        'src/analyze_controller.py':'Offline comparison and selection of 972 adaptive-controller configurations.',
        'src/record_best_gameplay.py':'Selection and MP4 recording of a pretrained agent playing Flappy Bird.',
        'src/test_project.py':'Regression tests for agent learning, replay, checkpointing, and reward logic.',
        'src/build_submission.py':'Submission builder run from the full original repository, including execution and ZIP validation.',
        'src/package_demos.py':'Validation and packaging of the original human demonstration recordings.',
    }
    for label in ('default','fixed','adaptive'):
        descriptions[f'models/{label}.pt']=f'Inference-only weights for the seed-123 baseline agent with {label} rewards, best validation checkpoint.'
    files = sorted(str(p.relative_to(project)) for p in project.rglob('*') if p.is_file() and '__pycache__' not in p.parts)
    assert set(files)|{'README.md'} == set(descriptions), (files,descriptions.keys())
    data_size = sum(p.stat().st_size for p in (project/'data').iterdir())
    assert data_size <= 5_000_000
    readme = f'''# CS175: Adaptive Reward Shaping in Flappy Bird

Extract project.zip, open a terminal in project/, and install the dependencies once:

```sh
python -m pip install -r requirements.txt
python -m jupyter lab project.ipynb
```

Select the installed Python environment and choose Run All. The notebook runs entirely
on CPU, without downloads, training, absolute paths, or external data. It was executed
successfully from a standalone temporary copy in **{duration:.2f} seconds**, including
kernel startup. Runtime varies by machine. Sample data total **{data_size:,} bytes**
(below the 5 MB limit). Open project.html to view the already-executed outputs.
The requirements list portable package names; tested_environment.txt records the
exact environment used. A Python environment compatible with PyTorch is required.

The three included models are the baseline agents for default, fixed, and adaptive
rewards, all training seed 123 and selected by validation performance. They contain
inference weights only. The small live demo is illustrative; the saved results table
covers all 12 conditions and five training seeds. No training is needed to run it.

src/ contains every current team Python source file. Full-training/report scripts
are included for inspection and require the full repository artifacts to reproduce
training or the complete study; the notebook needs only files in this ZIP. The
builder is intended to run from the full repository, not this reduced submission.

## File inventory (one line per file)

'''
    readme += '\n'.join(f'- `{name}` — {description}' for name,description in sorted(descriptions.items()))+'\n'
    (project/'README.md').write_text(readme)
    with zipfile.ZipFile(ROOT/'project.zip.tmp','w',zipfile.ZIP_DEFLATED) as z:
        for path in sorted(project.rglob('*')):
            if path.is_file() and '__pycache__' not in path.parts:
                z.write(path, 'project/'+str(path.relative_to(project)))
    with zipfile.ZipFile(ROOT/'project.zip.tmp') as z:
        assert z.testzip() is None
        assert all(n.startswith('project/') for n in z.namelist())
    (ROOT/'project.zip.tmp').replace(ROOT/'project.zip')
    shutil.copy2(project/'project.html', ROOT/'project.html')
    # Keep saved outputs in the submission, but show root-notebook results only on execution.
    for cell in nb.cells:
        if cell.cell_type == 'code':
            cell.outputs = []
            cell.execution_count = None
    nbf.write(nb, ROOT/'project.ipynb')
    print(f'Created project.zip: {(ROOT/"project.zip").stat().st_size:,} bytes; data: {data_size:,} bytes; executed in {duration:.2f}s')


if __name__ == '__main__':
    with tempfile.TemporaryDirectory(prefix='flappy-build-') as temp:
        build(Path(temp)/'project')
