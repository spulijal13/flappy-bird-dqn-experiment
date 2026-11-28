"""Evaluate frozen best and final checkpoints on held-out games."""
import argparse
import csv
from pathlib import Path
from dqn import DQNAgent, MODEL_CONFIGS
from train import evaluate_agent, set_seed, DEFAULT_RUN_TAG, TRAIN_SEEDS, MAX_EPISODE_STEPS, STEPS

from rewards import REWARD_MODES
from train import run_tag

EVAL_SEED = 20000
EVAL_EPISODES = 100


def evaluate(model, seed, checkpoint='both', smoke=False, render=False, reward="default"):
    tag = run_tag(reward, smoke)
    n = 2 if smoke else EVAL_EPISODES
    out = Path('results') / tag
    out.mkdir(parents=True, exist_ok=True)
    for kind in ('best','last') if checkpoint == 'both' else (checkpoint,):
        path = Path('checkpoints') / tag / f'{model}_seed{seed}_{kind}.pt'
        set_seed(EVAL_SEED)
        agent, metadata = DQNAgent.from_checkpoint(path)
        if metadata.get('model') != model or metadata.get('seed') != seed or metadata.get('run_tag') != tag or metadata.get('checkpoint_type') != kind or metadata.get('reward_mode') != reward:
            raise ValueError(f'Checkpoint metadata mismatch: {path}')
        if kind == 'last' and agent.training_steps != (1200 if smoke else STEPS):
            raise ValueError(f'Incomplete training: {path}')
        metrics = evaluate_agent(agent, n, EVAL_SEED, MAX_EPISODE_STEPS, render)
        stem = f'{path.stem}_eval_seed{EVAL_SEED}_n{n}' + ('_rendered' if render else '')
        with (out / f'{stem}.csv').open('w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['episode','seed','pipes','raw_reward','steps','capped'])
            for i, score in enumerate(metrics['scores']):
                w.writerow([i+1,EVAL_SEED+i,score,metrics['rewards'][i],metrics['lengths'][i],metrics['capped'][i]])
        summary = dict(model=model, training_seed=seed, checkpoint=path.stem, training_steps=agent.training_steps,
                       eval_seed=EVAL_SEED, eval_episodes=n, **{k:v for k,v in metrics.items() if k not in ('scores','rewards','lengths','capped')})
        with (out / f'{stem}_summary.csv').open('w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(summary))
            w.writeheader()
            w.writerow(summary)
        print(f'{path.stem}: mean={metrics["mean_pipes"]:.2f}, first pipe={metrics["success_rate_1"]:.1%}, max={metrics["max_pipes"]}', flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', required=True, choices=MODEL_CONFIGS)
    p.add_argument('--seed', type=int, choices=TRAIN_SEEDS, default=123)
    p.add_argument('--checkpoint', choices=('best','last','both'), default='both')
    p.add_argument('--smoke', action='store_true')
    p.add_argument('--render', action='store_true')
    p.add_argument("--reward", choices=REWARD_MODES, default="default")
    a = p.parse_args()
    evaluate(a.model,a.seed,a.checkpoint,a.smoke,a.render,a.reward)


if __name__ == '__main__':
    main()
