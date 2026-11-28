"""Evaluate a demonstration-pretrained DQN before environment training.

Does not modify human demonstrations or existing training checkpoints.
"""
import argparse
from pathlib import Path

import numpy as np

from dqn import DQNAgent
from train import evaluate_agent, load_demonstrations, make_env, set_seed, shaped_reward


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--demo-path', type=Path, default=Path('demonstrations/human_demos.pkl'))
    parser.add_argument('--pretrain-updates', type=int, default=2000)
    parser.add_argument('--seed', type=int, default=789)
    parser.add_argument('--eval-seed', type=int, default=20000)
    parser.add_argument('--eval-episodes', type=int, default=100)
    parser.add_argument('--reward', choices=['default', 'shaped'], default='default')
    parser.add_argument('--max-episode-steps', type=int, default=10000)
    args = parser.parse_args()

    set_seed(args.seed)
    env = make_env()
    try:
        observation, _ = env.reset(seed=args.seed)
        state_size = int(np.asarray(observation).size)
        action_size = env.action_space.n
    finally:
        env.close()

    demonstrations = load_demonstrations(args.demo_path)
    if len(demonstrations[0][0]) != state_size:
        raise ValueError('Demonstration observation size does not match environment')

    agent = DQNAgent(state_size, action_size, prioritized_replay=False)
    print('\nEvaluating randomly initialized agent...')
    before = evaluate_agent(agent, args.eval_episodes, args.eval_seed,
                            max_episode_steps=args.max_episode_steps)
    print(f"Before pretraining: mean={before['mean_pipes']:.3f}, scores={before['scores']}")

    print(f'\nPretraining on {len(demonstrations)} transitions for {args.pretrain_updates} updates...')
    agent.pretrain_on_demos(
        demonstrations,
        updates=args.pretrain_updates,
        reward_transform=lambda s, r, ns, d: shaped_reward(s, r, ns, d, args.reward),
    )
    print('\nEvaluating pretrained agent (no environment training yet)...')
    after = evaluate_agent(agent, args.eval_episodes, args.eval_seed,
                           max_episode_steps=args.max_episode_steps)
    print(f"After pretraining: mean={after['mean_pipes']:.3f}, scores={after['scores']}")

    path = Path('checkpoints') / f'demos_seed{args.seed}_pretrain_only.pt'
    if path.exists():
        raise FileExistsError(f'{path} already exists; refusing to overwrite')
    agent.save(path, metadata={
        'model': 'demos', 'seed': args.seed, 'reward_mode': args.reward,
        'train_steps_requested': 0, 'pretrain_updates': args.pretrain_updates,
        'demo_path': str(args.demo_path),
    })
    print(f'\nSaved pretrained-only checkpoint: {path}')
    print('Note: running train.py --model demos later starts fresh and repeats pretraining.')


if __name__ == '__main__':
    main()
