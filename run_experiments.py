"""Run the complete four-model experiment, or isolated smoke tests."""
import argparse
import csv
import subprocess
import sys
from pathlib import Path
from dqn import MODEL_CONFIGS
from train import TRAIN_SEEDS, DEFAULT_RUN_TAG, STEPS, load_demonstrations


from rewards import REWARD_MODES, default_models
from train import run_tag

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--smoke', action='store_true')
    p.add_argument("--reward", choices=REWARD_MODES, default="default")
    p.add_argument("--model", choices=MODEL_CONFIGS)
    a = p.parse_args()
    models = (a.model,) if a.model else default_models(a.reward)
    if any(MODEL_CONFIGS[m][0] for m in models):
        load_demonstrations()
    tag = run_tag(a.reward, a.smoke)
    seeds = (123,) if a.smoke else TRAIN_SEEDS
    for model in models:
        for seed in seeds:
            prefix = f'{model}_seed{seed}'
            cp = Path('checkpoints') / tag
            log = Path('results') / tag / f'{prefix}_train.csv'
            best, last = (cp / f'{prefix}_{k}.pt' for k in ('best','last'))
            flags = ['--model',model,'--seed',str(seed),'--reward',a.reward] + (['--smoke'] if a.smoke else [])
            if best.exists() and last.exists() and log.exists():
                with log.open(newline='') as f:
                    valid = [int(r['step']) for r in csv.DictReader(f) if r['event']=='validation']
                if not valid or valid[-1] != (1200 if a.smoke else STEPS):
                    raise RuntimeError(f'Incomplete log: {log}')
                print(f'Skipping existing training: {prefix}', flush=True)
            elif any(x.exists() for x in (best,last,log)):
                raise RuntimeError(f'Partial run {prefix}: archive its existing files before restarting')
            else:
                subprocess.run([sys.executable,'train.py',*flags], check=True)
            subprocess.run([sys.executable,'evaluate.py',*flags], check=True)
    print(f'All runs complete: results/{tag}', flush=True)


if __name__ == '__main__':
    main()
