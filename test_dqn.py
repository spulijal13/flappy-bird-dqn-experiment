"""Regression tests for frozen DQN; no game environment required."""
import tempfile
from pathlib import Path
import unittest
import numpy as np
import torch
from dqn import DQNAgent, ReplayBuffer, success_priority

class DQNTests(unittest.TestCase):
    def test_replay_learning_checkpoint(self):
        torch.set_num_threads(1)
        s=np.zeros(12,dtype=np.float32); ns=np.ones(12,dtype=np.float32)
        for strategy in ('uniform','success'):
            agent=DQNAgent(12,replay_strategy=strategy)
            for i in range(100):
                agent.store(s,i%2,.1,ns,i%20==19)
                if i%20==19: agent.finish_episode(i//20)
            batch=agent.memory.sample(); self.assertEqual(batch[0].shape,(64,12)); self.assertEqual(batch[-1].shape,(64,)); self.assertTrue(np.isfinite(agent.learn()))
            agent.step()
            with tempfile.TemporaryDirectory() as folder:
                path=Path(folder)/'agent.pt'; agent.save(path,{'test':True}); restored,meta=DQNAgent.from_checkpoint(path)
                self.assertEqual(restored.training_steps,1); self.assertTrue(meta['test']); self.assertEqual(restored.replay_strategy,strategy)
                self.assertEqual(restored.select_action(s,False),agent.select_action(s,False))
    def test_priority(self):
        self.assertEqual([success_priority(n) for n in (0,1,2,4,5,9,10)],[1,3,5,5,8,8,10])
        b=ReplayBuffer(capacity=3,strategy='success'); s=np.zeros(12)
        for _ in range(5): b.add(s,0,.1,s,False)
        b.finish_episode(5); self.assertEqual(b.tree.total(),24)
    def test_pretraining(self):
        s=np.zeros(12,dtype=np.float32); a=DQNAgent(12); a.pretrain_on_demos([(s,i%2,.1,s,False) for i in range(80)],updates=2)
        self.assertEqual(a.gradient_steps,2); self.assertEqual(a.training_steps,0); self.assertEqual(len(a.memory),0)

if __name__=='__main__': unittest.main()
