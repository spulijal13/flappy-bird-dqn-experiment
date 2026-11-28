"""Frozen V2 Double DQN mechanics, restricted to four models."""
from pathlib import Path
import random
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

GAMMA = 0.99
LEARNING_RATE = 1e-4
BATCH_SIZE = 64
BUFFER_SIZE = 225_000
TARGET_UPDATE = 500
HIDDEN_SIZE = 128
EPSILON_STEPS = [0, 10_000, 25_000, 50_000, 100_000, 150_000, 200_000]
EPSILON_VALUES = [1., .60, .30, .15, .10, .075, .05]
RANDOM_FLAP_PROBABILITY = .10
PRIORITY_BETA = .4
SUCCESS_SAMPLE_FRACTION = .5
MARGIN = .8
MARGIN_WEIGHT = 1.
GRADIENT_CLIP = 10.
DEVICE = torch.device('cpu')
MODEL_CONFIGS = {'baseline': (False, 'uniform'), 'demos': (True, 'uniform'),
                 'success': (False, 'success'), 'success_combined': (True, 'success')}


def success_priority(pipes):
    return 10. if pipes >= 10 else 8. if pipes >= 5 else 5. if pipes >= 2 else 3. if pipes >= 1 else 1.


class DQN(nn.Module):
    def __init__(self, state_size, action_size=2):
        super().__init__()
        self.network = nn.Sequential(nn.Linear(state_size, HIDDEN_SIZE), nn.ReLU(),
                                     nn.Linear(HIDDEN_SIZE, HIDDEN_SIZE), nn.ReLU(),
                                     nn.Linear(HIDDEN_SIZE, action_size))

    def forward(self, state):
        return self.network(state)


class FenwickTree:
    def __init__(self, capacity):
        self.capacity = capacity
        self.tree = np.zeros(capacity + 1, dtype=np.float64)
        self.values = np.zeros(capacity, dtype=np.float64)

    def update(self, index, value):
        delta = float(value) - self.values[index]
        self.values[index] = value
        index += 1
        while index <= self.capacity:
            self.tree[index] += delta
            index += index & -index

    def total(self):
        index, result = self.capacity, 0.
        while index:
            result += self.tree[index]
            index -= index & -index
        return result

    def sample_index(self, mass):
        index = 0
        bit = 1 << (self.capacity.bit_length() - 1)
        while bit:
            nxt = index + bit
            if nxt <= self.capacity and self.tree[nxt] <= mass:
                mass -= self.tree[nxt]
                index = nxt
            bit >>= 1
        return min(index, self.capacity - 1)


class ReplayBuffer:
    def __init__(self, capacity=BUFFER_SIZE, strategy='uniform'):
        if strategy not in ('uniform', 'success'):
            raise ValueError(f'Unknown replay strategy: {strategy}')
        self.capacity, self.strategy = capacity, strategy
        self.prioritized = strategy == 'success'
        self.buffer = []
        self.next_index = self.total_added = 0
        self.transition_ids = np.full(capacity, -1, dtype=np.int64)
        self.current_episode_indices = []
        self.tree = FenwickTree(capacity) if self.prioritized else None

    def __len__(self):
        return len(self.buffer)

    def add(self, state, action, reward, next_state, done):
        transition = (np.asarray(state, dtype=np.float32).copy(), int(action), float(reward),
                      np.asarray(next_state, dtype=np.float32).copy(), bool(done))
        index = self.next_index
        if len(self.buffer) < self.capacity:
            self.buffer.append(transition)
        else:
            self.buffer[index] = transition
        tid = self.total_added
        self.transition_ids[index] = tid
        self.total_added += 1
        if self.prioritized:
            self.tree.update(index, 1.)
            self.current_episode_indices.append((index, tid))
        self.next_index = (index + 1) % self.capacity

    def finish_episode(self, pipes):
        if not self.prioritized:
            return
        for index, tid in self.current_episode_indices:
            if self.transition_ids[index] == tid:
                self.tree.update(index, success_priority(pipes))
        self.current_episode_indices.clear()

    def sample(self, batch_size=BATCH_SIZE):
        n = len(self.buffer)
        if n < batch_size:
            raise ValueError('Insufficient replay transitions')
        if not self.prioritized:
            indices = random.sample(range(n), batch_size)
            weights = np.ones(batch_size, dtype=np.float32)
        else:
            count = int(batch_size * SUCCESS_SAMPLE_FRACTION)
            total = self.tree.total()
            indices = [self.tree.sample_index(random.random() * total) for _ in range(count)]
            indices += random.sample(range(n), batch_size - count)
            random.shuffle(indices)
            fraction = count / batch_size
            probs = fraction * self.tree.values[indices] / total + (1 - fraction) / n
            weights = (n * probs) ** (-PRIORITY_BETA)
            weights = (weights / weights.max()).astype(np.float32)
        s, a, r, ns, d = zip(*(self.buffer[i] for i in indices))
        return np.stack(s), np.asarray(a, dtype=np.int64), np.asarray(r, dtype=np.float32), np.stack(ns), np.asarray(d, dtype=np.float32), weights


class DQNAgent:
    def __init__(self, state_size, action_size=2, replay_strategy='uniform'):
        self.state_size, self.action_size = state_size, action_size
        self.replay_strategy = replay_strategy
        self.policy_net = DQN(state_size, action_size).to(DEVICE)
        self.target_net = DQN(state_size, action_size).to(DEVICE)
        self.update_target()
        self.optimizer = torch.optim.Adam(self.policy_net.parameters(), lr=LEARNING_RATE)
        self.memory = ReplayBuffer(strategy=replay_strategy)
        self.training_steps = self.gradient_steps = self.total_actions = self.total_flaps = 0

    def update_target(self):
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

    def get_epsilon(self):
        return float(np.interp(self.training_steps, EPSILON_STEPS, EPSILON_VALUES))

    def select_action(self, state, training=True):
        if training and random.random() < self.get_epsilon():
            action = int(random.random() < RANDOM_FLAP_PROBABILITY) if self.action_size == 2 else random.randrange(self.action_size)
        else:
            with torch.no_grad():
                x = torch.as_tensor(np.asarray(state, dtype=np.float32), device=DEVICE).unsqueeze(0)
                action = int(self.policy_net(x).argmax(dim=1).item())
        if training:
            self.total_actions += 1
            self.total_flaps += int(action == 1)
        return action

    def get_flap_rate(self):
        return self.total_flaps / self.total_actions if self.total_actions else 0.

    def store(self, *transition):
        self.memory.add(*transition)

    def finish_episode(self, pipes):
        self.memory.finish_episode(pipes)

    def step(self):
        self.training_steps += 1

    def _td_loss(self, states, actions, rewards, next_states, dones, weights=None):
        s, r, ns, d = [torch.as_tensor(x, dtype=torch.float32, device=DEVICE) for x in (states, rewards, next_states, dones)]
        a = torch.as_tensor(actions, dtype=torch.long, device=DEVICE)
        all_q = self.policy_net(s)
        chosen_q = all_q.gather(1, a[:, None]).squeeze(1)
        with torch.no_grad():
            next_actions = self.policy_net(ns).argmax(dim=1, keepdim=True)
            next_q = self.target_net(ns).gather(1, next_actions).squeeze(1)
            target = r + GAMMA * (1. - d) * next_q
        loss = F.smooth_l1_loss(chosen_q, target, reduction='none')
        if weights is not None:
            loss = loss * torch.as_tensor(weights, dtype=torch.float32, device=DEVICE)
        return loss.mean(), all_q, chosen_q

    def _optimize(self, loss):
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.policy_net.parameters(), GRADIENT_CLIP)
        self.optimizer.step()
        self.gradient_steps += 1
        if self.gradient_steps % TARGET_UPDATE == 0:
            self.update_target()
        return float(loss.item())

    def learn(self):
        if len(self.memory) < BATCH_SIZE:
            return None
        return self._optimize(self._td_loss(*self.memory.sample())[0])

    def pretrain_on_demos(self, demonstrations, updates=2000, reward_transform=None):
        if len(demonstrations) < BATCH_SIZE:
            raise ValueError('Not enough demonstration transitions')
        for update in range(1, updates + 1):
            sampled = random.sample(demonstrations, BATCH_SIZE)
            if reward_transform is not None:
                sampled = [(s,a,reward_transform(s,r,ns,d),ns,d) for s,a,r,ns,d in sampled]
            s,a,r,ns,d = zip(*sampled)
            td, all_q, chosen_q = self._td_loss(np.stack(s), np.asarray(a), np.asarray(r), np.stack(ns), np.asarray(d))
            actions = torch.as_tensor(a, dtype=torch.long, device=DEVICE)
            margins = torch.full_like(all_q, MARGIN)
            margins.scatter_(1, actions[:, None], 0.)
            margin_loss = ((all_q + margins).max(dim=1).values - chosen_q).mean()
            value = self._optimize(td + MARGIN_WEIGHT * margin_loss)
            if update % 200 == 0 or update == updates:
                print(f'Pretrain {update}/{updates}: loss={value:.4f}', flush=True)
        self.update_target()

    def save(self, path, metadata=None):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(dict(policy_net=self.policy_net.state_dict(), target_net=self.target_net.state_dict(),
                        optimizer=self.optimizer.state_dict(), training_steps=self.training_steps,
                        gradient_steps=self.gradient_steps, state_size=self.state_size, action_size=self.action_size,
                        replay_strategy=self.replay_strategy, prioritized_replay=self.memory.prioritized,
                        buffer_capacity=BUFFER_SIZE, epsilon_steps=EPSILON_STEPS, epsilon_values=EPSILON_VALUES,
                        total_actions=self.total_actions, total_flaps=self.total_flaps, metadata=metadata or {}), path)

    @classmethod
    def from_checkpoint(cls, path):
        c = torch.load(path, map_location=DEVICE, weights_only=False)
        agent = cls(c['state_size'], c['action_size'], c['replay_strategy'])
        agent.policy_net.load_state_dict(c['policy_net'])
        agent.target_net.load_state_dict(c['target_net'])
        agent.optimizer.load_state_dict(c['optimizer'])
        for key in ('training_steps','gradient_steps','total_actions','total_flaps'):
            setattr(agent, key, int(c.get(key, 0)))
        agent.policy_net.eval()
        agent.target_net.eval()
        return agent, c.get('metadata', {})
