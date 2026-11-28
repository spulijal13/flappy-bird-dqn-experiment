"""Frozen default-reward experiment. Run from the project root."""
import argparse
import csv
import hashlib
import json
import pickle
import random
import time
from collections import deque
from pathlib import Path
from importlib.metadata import version
import flappy_bird_gymnasium
import gymnasium as gym
import numpy as np
import torch
from dqn import (DQNAgent, MODEL_CONFIGS, BUFFER_SIZE, EPSILON_STEPS, EPSILON_VALUES,
                 BATCH_SIZE, GAMMA, LEARNING_RATE, TARGET_UPDATE, RANDOM_FLAP_PROBABILITY,
                 SUCCESS_SAMPLE_FRACTION, PRIORITY_BETA, MARGIN, MARGIN_WEIGHT, GRADIENT_CLIP, HIDDEN_SIZE)

from rewards import REWARD_MODES, StepContext, EpisodeResult, make_reward

DEFAULT_RUN_TAG = 'v3_frozen_default'
DEMO_PATH = Path('demonstrations/human_demos_all.pkl')
VALIDATION_SEED = 10000
TRAIN_SEEDS = (123, 456, 789, 1024, 2026)
STEPS = 200000
WARMUP = 1000
LEARN_EVERY = 4
EVAL_EVERY = 10000
EVAL_EPISODES = 20
MAX_EPISODE_STEPS = 10000
PRETRAIN_UPDATES = 2000


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)


def make_env(render=False):
    return gym.make('FlappyBird-v0', render_mode='human' if render else None, use_lidar=False)


def get_score(info):
    return int(info['score'])


def load_demonstrations(path=DEMO_PATH):
    with Path(path).open('rb') as handle:
        data = pickle.load(handle)
    transitions = data['transitions']
    if len(transitions) != 15692 or data.get('num_episodes', 30) != 30:
        raise ValueError('Expected the frozen 30-episode, 15692-transition dataset')
    for s,a,r,ns,d in transitions:
        if np.shape(s) != (12,) or np.shape(ns) != (12,) or a not in (0,1) or not np.isfinite(r) or not np.isfinite(s).all() or not np.isfinite(ns).all():
            raise ValueError('Invalid demonstration transition')
    return transitions


def evaluate_agent(agent, episodes, seed, max_episode_steps=MAX_EPISODE_STEPS, render=False):
    if episodes < 1 or max_episode_steps < 1:
        raise ValueError('Positive evaluation limits required')
    py_rng, np_rng, torch_rng = random.getstate(), np.random.get_state(), torch.random.get_rng_state()
    env = None
    scores, rewards, lengths, capped = [], [], [], []
    try:
        env = make_env(render)
        for i in range(episodes):
            game_seed = seed + i
            random.seed(game_seed)
            np.random.seed(game_seed)
            state, _ = env.reset(seed=game_seed)
            total = 0.
            for step in range(max_episode_steps):
                state, reward, terminated, truncated, info = env.step(agent.select_action(state, training=False))
                total += float(reward)
                if terminated or truncated:
                    break
            scores.append(get_score(info))
            rewards.append(total)
            lengths.append(step + 1)
            capped.append(not (terminated or truncated))
    finally:
        if env is not None:
            env.close()
        random.setstate(py_rng)
        np.random.set_state(np_rng)
        torch.random.set_rng_state(torch_rng)
    x = np.asarray(scores)
    return dict(mean_pipes=float(x.mean()), std_pipes=float(x.std()), median_pipes=float(np.median(x)),
                max_pipes=int(x.max()), min_pipes=int(x.min()),
                **{f'success_rate_{k}': float(np.mean(x >= k)) for k in (1,3,5,10)},
                mean_raw_reward=float(np.mean(rewards)), mean_episode_steps=float(np.mean(lengths)),
                capped_episodes=sum(capped), scores=scores, rewards=rewards, lengths=lengths, capped=capped)


def run_tag(reward, smoke=False):
    return f"v3_frozen_{reward}" + ("_smoke" if smoke else "")


def train(model, seed, smoke=False, reward="default"):
    # Smoke runs are deliberately isolated and never used as research results.
    tag = run_tag(reward, smoke)
    steps = 1200 if smoke else STEPS
    pretrain_updates = 2 if smoke else PRETRAIN_UPDATES
    eval_every = 600 if smoke else EVAL_EVERY
    eval_episodes = 2 if smoke else EVAL_EPISODES
    prefix = f'{model}_seed{seed}'
    cp = Path('checkpoints') / tag
    out = Path('results') / tag
    cp.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    best_path, last_path = cp / f'{prefix}_best.pt', cp / f'{prefix}_last.pt'
    log_path = out / f'{prefix}_train.csv'
    if any(p.exists() for p in (best_path,last_path,log_path)):
        raise FileExistsError(f'Existing run {prefix} in {tag}; archive its files before rerunning')
    set_seed(seed)
    env = make_env()
    try:
        state, reset_info = env.reset(seed=seed)
        shaper = make_reward(reward)
        shaper.on_episode_start(state, reset_info)
        previous_pipes = 0
        if np.shape(state) != (12,) or env.action_space.n != 2:
            raise ValueError('Expected 12 observations and 2 actions')
        use_demos, strategy = MODEL_CONFIGS[model]
        agent = DQNAgent(12, 2, replay_strategy=strategy)
        metadata = dict(model=model, seed=seed, run_tag=tag, reward_mode=reward, reward_config=shaper.config(), reward_source_sha256=hashlib.sha256(Path(__file__).with_name("rewards.py").read_bytes()).hexdigest(), replay_strategy=strategy,
                        buffer_capacity=BUFFER_SIZE, epsilon_steps=EPSILON_STEPS, epsilon_values=EPSILON_VALUES,
                        batch_size=BATCH_SIZE, gamma=GAMMA, learning_rate=LEARNING_RATE, target_update=TARGET_UPDATE,
                        random_flap_probability=RANDOM_FLAP_PROBABILITY, train_steps_requested=steps,
                        warmup=WARMUP, learn_every=LEARN_EVERY, eval_every=eval_every, eval_episodes=eval_episodes,
                        validation_seed=VALIDATION_SEED, max_episode_steps=MAX_EPISODE_STEPS,
                        pretrain_updates=pretrain_updates if use_demos else 0, demo_path=str(DEMO_PATH) if use_demos else '',
                        success_sample_fraction=SUCCESS_SAMPLE_FRACTION, priority_beta=PRIORITY_BETA,
                        margin=MARGIN, margin_weight=MARGIN_WEIGHT, gradient_clip=GRADIENT_CLIP, hidden_size=HIDDEN_SIZE,
                        gymnasium_version=version('gymnasium'), flappy_bird_version=version('flappy-bird-gymnasium'),
                        torch_version=str(torch.__version__), numpy_version=str(np.__version__), smoke=smoke)
        if use_demos:
            demos = load_demonstrations()
            metadata.update(demo_transitions=len(demos), demo_sha256=hashlib.sha256(DEMO_PATH.read_bytes()).hexdigest())
            agent.pretrain_on_demos(demos, updates=pretrain_updates)
        fields = ['event','step','episode','episode_steps','episode_pipes','episode_raw_reward','episode_shaped_reward',
                  'epsilon','loss','buffer_size','flap_rate','eval_mean_pipes','eval_std_pipes','eval_median_pipes',
                  'eval_max_pipes','eval_success_rate_1','eval_success_rate_3','eval_success_rate_5','eval_success_rate_10',
                  'eval_capped_episodes','eval_scores','reward_diagnostics','elapsed_seconds']
        best_mean, best_step = float('-inf'), 0
        episode = episode_steps = 0
        episode_reward = episode_shaped_reward = 0.
        losses, recent_pipes = deque(maxlen=200), deque(maxlen=100)
        start = time.perf_counter()
        with log_path.open('x', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            for step in range(1, steps + 1):
                action = agent.select_action(state)
                next_state, raw_reward, terminated, truncated, info = env.step(action)
                episode_steps += 1
                pipes = get_score(info)
                done = terminated or truncated or episode_steps >= MAX_EPISODE_STEPS
                ctx = StepContext(state, next_state, action, float(raw_reward), terminated, truncated, done, previous_pipes, pipes, step, episode + 1, episode_steps, info)
                shaped_reward = shaper.shape(ctx)
                previous_pipes = pipes
                agent.store(state, action, shaped_reward, next_state, terminated)
                agent.step()
                episode_reward += float(raw_reward)
                episode_shaped_reward += shaped_reward
                if done:
                    agent.finish_episode(pipes)
                if step >= WARMUP and step % LEARN_EVERY == 0:
                    loss = agent.learn()
                    if loss is not None:
                        losses.append(loss)
                state = next_state
                common = dict(step=step, epsilon=agent.get_epsilon(), buffer_size=len(agent.memory), elapsed_seconds=time.perf_counter()-start)
                if done:
                    episode += 1
                    diagnostics = json.dumps(shaper.diagnostics(), sort_keys=True)
                    shaper.on_episode_end(EpisodeResult(episode, step, pipes, episode_steps, episode_reward, episode_shaped_reward))
                    recent_pipes.append(pipes)
                    writer.writerow(dict(event='episode', episode=episode, episode_steps=episode_steps, episode_pipes=pipes,
                                         episode_raw_reward=episode_reward, episode_shaped_reward=episode_shaped_reward, reward_diagnostics=diagnostics,
                                         loss=float(np.mean(losses)) if losses else '', flap_rate=agent.get_flap_rate(), **common))
                    if step < steps:
                        state, reset_info = env.reset(seed=seed + episode)
                        shaper.on_episode_start(state, reset_info)
                    previous_pipes = 0
                    episode_steps, episode_reward, episode_shaped_reward = 0, 0., 0.
                if step % eval_every == 0 or step == steps:
                    metrics = evaluate_agent(agent, eval_episodes, VALIDATION_SEED)
                    keys = ('mean_pipes','std_pipes','median_pipes','max_pipes','success_rate_1','success_rate_3','success_rate_5','success_rate_10','capped_episodes')
                    writer.writerow(dict(event='validation', episode=episode, eval_scores=str(metrics['scores']), reward_diagnostics=json.dumps(shaper.diagnostics(), sort_keys=True), **common, **{'eval_'+k:metrics[k] for k in keys}))
                    if metrics['mean_pipes'] > best_mean:
                        best_mean, best_step = metrics['mean_pipes'], step
                        agent.save(best_path, dict(metadata, reward_diagnostics=shaper.diagnostics(), checkpoint_type='best', checkpoint_step=step, validation_mean=best_mean))
                    handle.flush()
                    print(f'{prefix}: {step}/{steps}, eps={agent.get_epsilon():.3f}, validation={metrics["mean_pipes"]:.2f}, first pipe={metrics["success_rate_1"]:.1%}', flush=True)
                    print(f'Scores: {metrics["scores"]}', flush=True)
            agent.save(last_path, dict(metadata, reward_diagnostics=shaper.diagnostics(), checkpoint_type='last', checkpoint_step=steps, best_validation_step=best_step, best_validation_mean=best_mean))
        print(f'Complete: {prefix}; best step={best_step}; best validation={best_mean:.2f}', flush=True)
    finally:
        env.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', required=True, choices=MODEL_CONFIGS)
    p.add_argument('--seed', type=int, choices=TRAIN_SEEDS, default=123)
    p.add_argument('--smoke', action='store_true')
    p.add_argument('--reward', choices=REWARD_MODES, default='default')
    a = p.parse_args()
    train(a.model, a.seed, a.smoke, a.reward)


if __name__ == '__main__':
    main()
