"""Frozen individual rewards and fixed/outcome-adaptive combinations."""
from dataclasses import dataclass
from collections import deque
from math import isfinite, exp
from typing import Any, Mapping, Sequence

SURVIVAL_WEIGHT = 0.025
SURVIVAL_REFERENCE_STEPS = 100
ALIGNMENT_WEIGHT = 0.02
PIPE_QUADRATIC_WEIGHT = 0.005
PIPE_PROGRESSIVE_CAP = 10
SCREEN_WIDTH = 288
SCREEN_HEIGHT = 512
PLAYER_HEIGHT = 24
PLAYER_X = int(SCREEN_WIDTH * 0.2)
PIPE_WIDTH = 52
PIPE_GAP = 100
PIPE_VEL_X = -4
PLAYER_CENTER_OFFSET = PLAYER_HEIGHT / 2 / SCREEN_HEIGHT
NORMALIZED_PIPE_WIDTH = PIPE_WIDTH / SCREEN_WIDTH
NORMALIZED_PIPE_GAP = PIPE_GAP / SCREEN_HEIGHT
NORMALIZED_PLAYER_X = PLAYER_X / SCREEN_WIDTH
NORMALIZED_PIPE_VEL_X = PIPE_VEL_X / SCREEN_WIDTH
ADAPTATION_WINDOW = 200
ADAPTATION_INTERVAL = 1000
ADAPTATION_ALPHA = 0.3
MIN_MULTIPLIER = 0.5
MAX_MULTIPLIER = 1.75
SURVIVAL_STEP_THRESHOLD = 50
INITIAL_MULTIPLIERS = (1., 1., 1.)
ANCHORS = ((1.5,1.,.5),(.75,1.75,.5),(.75,1.,1.25),(.5,.75,1.75))
COMPONENTS = ('survival','alignment','pipe')

@dataclass(frozen=True)
class StepContext:
    state: Sequence[float]
    next_state: Sequence[float]
    action: int
    raw_reward: float
    terminated: bool
    truncated: bool
    episode_done: bool
    previous_pipes: int
    pipes: int
    step: int
    episode: int
    episode_steps: int
    info: Mapping[str, Any]

@dataclass(frozen=True)
class EpisodeResult:
    episode: int
    step: int
    pipes: int
    steps: int
    raw_reward: float
    shaped_reward: float

@dataclass(frozen=True)
class PipeGap:
    x: float
    top: float
    bottom: float
    @property
    def center(self): return (self.top + self.bottom) / 2
    @property
    def half_height(self): return (self.bottom - self.top) / 2

def visible_pipes(state):
    if len(state) != 12: raise ValueError('Alignment requires 12 non-LIDAR observations')
    pipes = []
    for i in (0,3,6):
        x, top, bottom = map(float,state[i:i+3])
        if not all(isfinite(v) for v in (x,top,bottom)): raise ValueError('Nonfinite pipe observation')
        if abs(bottom-top-NORMALIZED_PIPE_GAP)>1e-5: continue
        pipes.append(PipeGap(x,top,bottom))
    return sorted(pipes,key=lambda pipe:pipe.x)

def upcoming_pipe(state):
    return next((p for p in visible_pipes(state) if p.x+NORMALIZED_PIPE_WIDTH>NORMALIZED_PLAYER_X),None)

def bird_center(state):
    y=float(state[9])+PLAYER_CENTER_OFFSET
    if not isfinite(y): raise ValueError('Nonfinite bird position')
    return y

def normalized_distance(state,pipe=None):
    if pipe is None: pipe=upcoming_pipe(state)
    return None if pipe is None else abs(bird_center(state)-pipe.center)/pipe.half_height

class RewardStrategy:
    def __init__(self): self.history=deque(maxlen=100)
    def on_episode_start(self,state,info): pass
    def bonus(self,ctx): return 0.
    def shape(self,ctx):
        value=float(ctx.raw_reward)+float(self.bonus(ctx))
        if not isfinite(value): raise ValueError('Nonfinite shaped reward')
        return value
    def on_episode_end(self,result): self.history.append(result)
    def config(self): return {'type':type(self).__name__}
    def diagnostics(self): return {}

class ExponentialSurvivalW0025(RewardStrategy):
    weight=SURVIVAL_WEIGHT
    reference_steps=SURVIVAL_REFERENCE_STEPS
    def survival_bonus(self,t): return self.weight*(1.-exp(-max(1,t)/self.reference_steps))
    def bonus(self,ctx): return 0. if ctx.episode_done else self.survival_bonus(ctx.episode_steps)
    def diagnostics(self): return dict(survival_bonus=self.weight,survival_reference_steps=self.reference_steps)
    def config(self): return dict(super().config(),**self.diagnostics())

class LinearAlignmentReward(RewardStrategy):
    weight=ALIGNMENT_WEIGHT
    def bonus(self,ctx):
        if ctx.episode_done: return 0.
        distance=normalized_distance(ctx.next_state)
        return 0. if distance is None else self.weight*max(0.,1.-distance)
    def diagnostics(self): return dict(alignment_weight=self.weight)
    def config(self):
        return dict(super().config(),alignment_weight=self.weight,screen_width=SCREEN_WIDTH,screen_height=SCREEN_HEIGHT,player_height=PLAYER_HEIGHT,player_x=PLAYER_X,pipe_width=PIPE_WIDTH,pipe_gap=PIPE_GAP,pipe_velocity=PIPE_VEL_X)

class QuadraticPipeW0005(RewardStrategy):
    weight=PIPE_QUADRATIC_WEIGHT
    cap=PIPE_PROGRESSIVE_CAP
    def pipe_bonus(self,n): return self.weight*min(n,self.cap)**2
    def bonus(self,ctx): return sum(self.pipe_bonus(n) for n in range(ctx.previous_pipes+1,ctx.pipes+1)) if ctx.pipes>ctx.previous_pipes else 0.
    def diagnostics(self): return dict(pipe_weight=self.weight,pipe_cap=self.cap)
    def config(self): return dict(super().config(),**self.diagnostics())

class FixedCombinedReward(RewardStrategy):
    def __init__(self):
        super().__init__()
        self.parts=(ExponentialSurvivalW0025(),LinearAlignmentReward(),QuadraticPipeW0005())
        self.multipliers=INITIAL_MULTIPLIERS
        self.totals=[0.,0.,0.]
        self.episode_totals=[0.,0.,0.]
    def on_episode_start(self,state,info): self.episode_totals=[0.,0.,0.]
    def contributions(self,ctx): return tuple(w*p.bonus(ctx) for w,p in zip(self.multipliers,self.parts))
    def bonus(self,ctx): return sum(self.contributions(ctx))
    def shape(self,ctx):
        parts=self.contributions(ctx)
        value=float(ctx.raw_reward)+sum(parts)
        if not isfinite(value): raise ValueError('Nonfinite shaped reward')
        for i,v in enumerate(parts):
            self.totals[i]+=v
            self.episode_totals[i]+=v
        return value
    def config(self): return dict(super().config(),components=[p.config() for p in self.parts],initial_multipliers=INITIAL_MULTIPLIERS)
    def diagnostics(self):
        return {**{f'{k}_multiplier':v for k,v in zip(COMPONENTS,self.multipliers)},**{f'{k}_bonus_total':v for k,v in zip(COMPONENTS,self.totals)},**{f'{k}_episode_bonus':v for k,v in zip(COMPONENTS,self.episode_totals)}}

class AdaptiveCombinedReward(FixedCombinedReward):
    def __init__(self):
        super().__init__()
        self.history=deque(maxlen=ADAPTATION_WINDOW)
        self.last_update_step=0
        self.adaptation_updates=0
        self.target=INITIAL_MULTIPLIERS
    @staticmethod
    def outcome(result):
        if result.pipes>=2: return 3
        if result.pipes==1: return 2
        return 0 if result.steps<=SURVIVAL_STEP_THRESHOLD else 1
    def fractions(self):
        counts=[0]*4
        for result in self.history: counts[self.outcome(result)]+=1
        return tuple(c/len(self.history) for c in counts) if self.history else (0.,)*4
    def on_episode_end(self,result):
        super().on_episode_end(result)
        if len(self.history)<ADAPTATION_WINDOW or result.step-self.last_update_step<ADAPTATION_INTERVAL: return
        fractions=self.fractions()
        self.target=tuple(sum(f*a[i] for f,a in zip(fractions,ANCHORS)) for i in range(3))
        self.multipliers=tuple(w+ADAPTATION_ALPHA*(t-w) for w,t in zip(self.multipliers,self.target))
        self.last_update_step=result.step
        self.adaptation_updates+=1
    def config(self):
        return dict(super().config(),method='outcome',window=ADAPTATION_WINDOW,interval=ADAPTATION_INTERVAL,alpha=ADAPTATION_ALPHA,min_multiplier=MIN_MULTIPLIER,max_multiplier=MAX_MULTIPLIER,survival_threshold=SURVIVAL_STEP_THRESHOLD,anchors=ANCHORS)
    def diagnostics(self):
        return dict(super().diagnostics(),adaptation_updates=self.adaptation_updates,last_update_step=self.last_update_step,history_size=len(self.history),outcome_fractions=self.fractions(),target_multipliers=self.target)

@dataclass(frozen=True)
class RewardSpec:
    factory: type
    models: tuple[str,...]
ALL_MODELS=('baseline','demos','success','success_combined')
BASELINE_ONLY=('baseline',)
REGISTRY={
    'default':RewardSpec(RewardStrategy,ALL_MODELS),
    'survival_exponential_w0025':RewardSpec(ExponentialSurvivalW0025,BASELINE_ONLY),
    'alignment_linear':RewardSpec(LinearAlignmentReward,BASELINE_ONLY),
    'pipe_quadratic_w0005':RewardSpec(QuadraticPipeW0005,BASELINE_ONLY),
    'combined_fixed':RewardSpec(FixedCombinedReward,ALL_MODELS),
    'combined_adaptive':RewardSpec(AdaptiveCombinedReward,ALL_MODELS),
}
REWARD_MODES=tuple(REGISTRY)
def make_reward(mode): return REGISTRY[mode].factory()
def default_models(mode): return REGISTRY[mode].models
