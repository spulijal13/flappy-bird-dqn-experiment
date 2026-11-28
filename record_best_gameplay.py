"""Select the highest-scoring greedy game and export its gameplay as MP4."""
import argparse
import json
import random
from pathlib import Path

import gymnasium as gym
import imageio.v2 as imageio
import numpy as np
from dqn import DQNAgent, MODEL_CONFIGS
from rewards import REWARD_MODES
from train import TRAIN_SEEDS, MAX_EPISODE_STEPS, evaluate_agent, get_score, run_tag, set_seed


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', choices=MODEL_CONFIGS, default='baseline')
    p.add_argument('--reward', choices=REWARD_MODES, default='combined_adaptive')
    p.add_argument('--seed', type=int, choices=TRAIN_SEEDS, default=123, help='Training seed')
    p.add_argument('--checkpoint', choices=('best', 'last'), default='best')
    p.add_argument('--episodes', type=int, default=20)
    p.add_argument('--game-seed', type=int, default=40000, help='First gameplay seed')
    p.add_argument('--fps', type=int, default=None, help='Override environment playback FPS')
    p.add_argument('--output', type=Path, default=None)
    a = p.parse_args()
    if a.episodes < 1 or a.game_seed < 0 or (a.fps is not None and a.fps < 1):
        p.error('Episodes and FPS must be positive; game seed must be nonnegative.')
    tag = run_tag(a.reward)
    path = Path('checkpoints') / tag / f'{a.model}_seed{a.seed}_{a.checkpoint}.pt'
    out = a.output or Path('presentation_videos') / f'{a.reward}_{path.stem}_game{a.game_seed}_n{a.episodes}.mp4'
    if out.suffix.lower() != '.mp4':
        p.error('Output must end in .mp4')
    sidecar = out.with_suffix('.json')
    if out.exists() or sidecar.exists():
        p.error(f'Output already exists: {out} or {sidecar}; choose --output.')
    if not path.is_file():
        p.error(f'Checkpoint not found: {path}')
    set_seed(a.game_seed)
    agent, meta = DQNAgent.from_checkpoint(path)
    expected = dict(model=a.model, seed=a.seed, run_tag=tag, checkpoint_type=a.checkpoint, reward_mode=a.reward)
    for key, value in expected.items():
        if meta.get(key) != value:
            raise ValueError(f'Checkpoint metadata mismatch for {key}: {meta.get(key)!r} != {value!r}')
    metrics = evaluate_agent(agent, a.episodes, a.game_seed, MAX_EPISODE_STEPS)
    games = [dict(seed=a.game_seed+i, pipes=int(score), steps=int(metrics['lengths'][i]), capped=bool(metrics['capped'][i])) for i, score in enumerate(metrics['scores'])]
    for g in games:
        print(f"Game {g['seed']}: {g['pipes']} pipes ({g['steps']} steps)", flush=True)
    # Highest pipe count; earliest seed wins ties.
    winner = max(games, key=lambda g: g['pipes'])
    print(f'Recording selected game: {winner}', flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    temp = out.with_name(out.stem + '.partial.mp4')
    if temp.exists():
        raise FileExistsError(temp)
    env = gym.make('FlappyBird-v0', render_mode='rgb_array', use_lidar=False)
    try:
        fps = a.fps or int(env.metadata.get('render_fps') or 30)
        random.seed(winner['seed'])
        np.random.seed(winner['seed'])
        state, _ = env.reset(seed=winner['seed'])
        def frame():
            rgb = np.asarray(env.render())
            if rgb.ndim != 3 or rgb.shape[2] not in (3, 4):
                raise RuntimeError(f'Unexpected RGB frame shape: {rgb.shape}')
            return np.ascontiguousarray(rgb[:, :, :3], dtype=np.uint8)
        with imageio.get_writer(str(temp), fps=fps, codec='libx264', pixelformat='yuv420p', macro_block_size=2, quality=8) as writer:
            writer.append_data(frame())
            for step in range(MAX_EPISODE_STEPS):
                state, _, terminated, truncated, info = env.step(agent.select_action(state, training=False))
                writer.append_data(frame())
                if terminated or truncated:
                    break
        actual = dict(pipes=get_score(info), steps=step+1, capped=not (terminated or truncated))
        if any(actual[k] != winner[k] for k in actual):
            raise RuntimeError(f'Recorded replay differs from selected game: {actual} vs {winner}')
        temp.rename(out)
    finally:
        env.close()
        if temp.exists():
            temp.unlink()
    sidecar.write_text(json.dumps(dict(checkpoint=str(path), model=a.model, reward=a.reward, training_seed=a.seed, checkpoint_kind=a.checkpoint, fps=fps, selected_game=winner, candidate_games=games, selection='Highest pipes; earliest game seed breaks ties. Presentation only.'), indent=2)+'\n')
    print(f'Saved {out}\nSelection details: {sidecar}', flush=True)


if __name__ == '__main__':
    main()
