"""Fast unit tests: no Flappy Bird window needed. Run: python test_dqn.py"""
import tempfile
from pathlib import Path

import numpy as np

from dqn import DQNAgent, ReplayBuffer
from train import gap_fraction, shaped_reward


def main():
    s = np.zeros(12, dtype=np.float32)
    s[4], s[5], s[9] = 0.2, 0.6, 0.5  # 75% of the gap
    assert abs(gap_fraction(s) - 0.75) < 1e-6
    reward_at_target = shaped_reward(s, 1.0, s, False)
    s2 = s.copy()
    s2[9] = 0.4  # 50% of the gap
    assert reward_at_target > shaped_reward(s2, 1.0, s2, False)
    assert shaped_reward(s, -1.0, s, True) < -1.0
    assert shaped_reward(s, 0.1, s, False) == 0.1
    assert shaped_reward(s, 1.0, s, False, mode="default") == 1.0
    print("PASS: reward shaping")

    for prioritized in (False, True):
        agent = DQNAgent(state_size=12, prioritized_replay=prioritized)
        for i in range(100):
            agent.store(s, i % 2, 1.0 if i % 10 == 0 else 0.1, s2, i % 20 == 0)
        batch = agent.memory.sample()
        assert batch[0].shape == (64, 12)
        assert batch[-1].shape == (64,)
        assert np.isfinite(agent.learn())
        agent.step()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "agent.pt"
            agent.save(path, {"test": True})
            restored, meta = DQNAgent.from_checkpoint(path)
            assert restored.training_steps == agent.training_steps
            assert meta["test"]
            assert restored.select_action(s, training=False) in (0, 1)
        print(f"PASS: {'prioritized' if prioritized else 'uniform'} replay, learning, checkpoint")

    demos = [(s, i % 2, 0.1, s2, False) for i in range(80)]
    agent = DQNAgent(12)
    agent.pretrain_on_demos(demos, updates=2,
                            reward_transform=lambda a, r, b, d: shaped_reward(a, r, b, d))
    print("PASS: demonstration pretraining")
    print("ALL UNIT TESTS PASSED")


if __name__ == "__main__":
    main()
