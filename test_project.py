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



"""Reward regression and adaptive controller tests; standard library only."""
import unittest
from dataclasses import replace
from math import exp
import json
from rewards import *

class RewardTests(unittest.TestCase):
    def setUp(self):
        self.state=[.4,.4-NORMALIZED_PIPE_GAP/2,.4+NORMALIZED_PIPE_GAP/2,1,0,1,1,0,1,.4-PLAYER_CENTER_OFFSET,0,0]
        self.ctx=StepContext(self.state,self.state,0,.1,False,False,False,0,0,1,1,100,{})
    def test_individual_formulas(self):
        s=make_reward('survival_exponential_w0025'); a=make_reward('alignment_linear'); p=make_reward('pipe_quadratic_w0005')
        for t in (1,10,100,1000,10000): self.assertAlmostEqual(s.bonus(replace(self.ctx,episode_steps=t)),.025*(1-exp(-t/100)))
        for d in (-1.5,-.5,0,.5,1,1.5):
            state=self.state.copy(); state[9]+=d*NORMALIZED_PIPE_GAP/2
            self.assertAlmostEqual(a.bonus(replace(self.ctx,next_state=state)),.02*max(0,1-abs(d)))
        for n in range(1,21): self.assertAlmostEqual(p.bonus(replace(self.ctx,previous_pipes=n-1,pipes=n)),.005*min(n,10)**2)
        self.assertAlmostEqual(p.bonus(replace(self.ctx,previous_pipes=2,pipes=5)),.25)
        self.assertEqual(p.bonus(self.ctx),0)
        for raw in (.1,1,-.5,-1): self.assertEqual(make_reward('default').shape(replace(self.ctx,raw_reward=raw)),raw)
    def test_geometry(self):
        self.assertAlmostEqual(normalized_distance(self.state),0)
        state=self.state.copy(); state[:3]=[1,0,1]; self.assertIsNone(upcoming_pipe(state))
        state=self.state.copy(); state[0]=-.1; state[3:6]=[.5,.3,.3+NORMALIZED_PIPE_GAP]; self.assertEqual(upcoming_pipe(state).x,.5)
    def test_fixed_and_initial(self):
        f=make_reward('combined_fixed'); a=make_reward('combined_adaptive')
        for ctx in (self.ctx,replace(self.ctx,pipes=1,raw_reward=1),replace(self.ctx,episode_done=True,terminated=True,raw_reward=-1),replace(self.ctx,episode_done=True,truncated=True,pipes=1,raw_reward=1)):
            expected=ctx.raw_reward+sum(make_reward(m).bonus(ctx) for m in REWARD_MODES[1:4])
            self.assertAlmostEqual(f.shape(ctx),expected); self.assertAlmostEqual(a.shape(ctx),expected)
        self.assertAlmostEqual(f.shape(replace(self.ctx,episode_done=True,pipes=1,raw_reward=1)),1.005)
        before=f.totals.copy(); f.bonus(self.ctx); self.assertEqual(before,f.totals)
        f.on_episode_start(self.state,{}); self.assertEqual(f.episode_totals,[0,0,0]); self.assertEqual(before,f.totals)
    def feed(self,a,length,pipes,count,start=0):
        for i in range(count): a.on_episode_end(EpisodeResult(i+1,start+(i+1)*length,pipes,length,0,0))
    def test_warmup_interval_smoothing(self):
        a=AdaptiveCombinedReward(); self.feed(a,50,0,199); self.assertEqual(a.multipliers,INITIAL_MULTIPLIERS)
        self.feed(a,50,0,1,9950); self.assertEqual(a.adaptation_updates,1)
        for actual,target in zip(a.multipliers,ANCHORS[0]): self.assertAlmostEqual(actual,1+.3*(target-1))
        self.feed(a,50,0,19,10000); self.assertEqual(a.adaptation_updates,1)
        self.feed(a,50,0,1,10950); self.assertEqual(a.adaptation_updates,2)
    def test_pure_outcomes_and_regression(self):
        a=AdaptiveCombinedReward(); step=0
        for length,pipes,index in [(40,0,0),(55,0,1),(85,1,2),(160,3,3),(40,0,0)]:
            self.feed(a,length,pipes,600,step); step+=length*600
            self.assertEqual(a.target,ANCHORS[index]); self.assertLess(max(abs(x-y) for x,y in zip(a.multipliers,a.target)),.02)
            self.assertAlmostEqual(sum(a.multipliers),3); self.assertTrue(all(.5-1e-12<=x<=1.75+1e-12 for x in a.multipliers))
        old=a.multipliers; a.on_episode_start(self.state,{}); self.assertEqual(old,a.multipliers)
        self.assertEqual(AdaptiveCombinedReward().multipliers,INITIAL_MULTIPLIERS)
        json.dumps(a.diagnostics(),allow_nan=False)
    def test_mixed_outcomes(self):
        a=AdaptiveCombinedReward(); step=0
        for length,pipes,count in [(40,0,160),(55,0,30),(85,1,8),(160,3,2)]:
            self.feed(a,length,pipes,count,step); step+=length*count
        for actual,expected in zip(a.target,(1.3475,1.11,.5425)): self.assertAlmostEqual(actual,expected)
    def test_registry(self):
        self.assertEqual(len(REWARD_MODES),6)
        for mode in ('default','combined_fixed','combined_adaptive'): self.assertEqual(default_models(mode),ALL_MODELS)
        for mode in REWARD_MODES[1:4]: self.assertEqual(default_models(mode),BASELINE_ONLY)

if __name__=='__main__': unittest.main()
