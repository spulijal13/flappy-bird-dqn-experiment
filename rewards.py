"""Selected reward strategies for Flappy Bird DQN experiments."""

from dataclasses import dataclass
from collections import deque
from math import isfinite, exp
from typing import Any, Mapping, Sequence


# ============================================================
# FROZEN REWARD CONFIGURATION
# ============================================================

SURVIVAL_WEIGHT = 0.025
SURVIVAL_REFERENCE_STEPS = 100

ALIGNMENT_WEIGHT = 0.02

PIPE_QUADRATIC_WEIGHT = 0.005
PIPE_PROGRESSIVE_CAP = 10


# ============================================================
# ENVIRONMENT GEOMETRY
# ============================================================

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


# ============================================================
# REWARD CONTEXT
# ============================================================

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


# ============================================================
# ALIGNMENT GEOMETRY
# ============================================================

@dataclass(frozen=True)
class PipeGap:
    x: float
    top: float
    bottom: float

    @property
    def center(self):
        return (self.top + self.bottom) / 2

    @property
    def half_height(self):
        return (self.bottom - self.top) / 2


def visible_pipes(state):

    if len(state) != 12:
        raise ValueError(
            "Alignment requires 12 non-LIDAR observations"
        )

    pipes = []

    for i in (0, 3, 6):

        x = float(state[i])
        top = float(state[i + 1])
        bottom = float(state[i + 2])

        if not all(isfinite(v) for v in (x, top, bottom)):
            raise ValueError("Nonfinite pipe observation")

        gap_height = bottom - top

        if abs(gap_height - NORMALIZED_PIPE_GAP) > 1e-5:
            continue

        pipes.append(PipeGap(x, top, bottom))

    return sorted(pipes, key=lambda pipe: pipe.x)


def upcoming_pipe(state):

    for pipe in visible_pipes(state):

        right_edge = pipe.x + NORMALIZED_PIPE_WIDTH

        if right_edge > NORMALIZED_PLAYER_X:
            return pipe

    return None


def bird_center(state):

    y = float(state[9]) + PLAYER_CENTER_OFFSET

    if not isfinite(y):
        raise ValueError("Nonfinite bird position")

    return y


def normalized_distance(state, pipe=None):

    if pipe is None:
        pipe = upcoming_pipe(state)

    if pipe is None:
        return None

    return abs(
        bird_center(state) - pipe.center
    ) / pipe.half_height


# ============================================================
# DEFAULT REWARD STRATEGY
# ============================================================

class RewardStrategy:

    def __init__(self):
        self.history = deque(maxlen=100)

    def on_episode_start(self, state, info):
        pass

    def bonus(self, ctx: StepContext) -> float:
        return 0.0

    def shape(self, ctx: StepContext) -> float:

        value = (
            float(ctx.raw_reward)
            + float(self.bonus(ctx))
        )

        if not isfinite(value):
            raise ValueError("Nonfinite shaped reward")

        return value

    def on_episode_end(self, result: EpisodeResult):
        self.history.append(result)

    def config(self):
        return {
            "type": type(self).__name__
        }

    def diagnostics(self):
        return {}


# ============================================================
# SELECTED SURVIVAL REWARD
# ============================================================

class ExponentialSurvivalW0025(RewardStrategy):
    """
    Exponential increasing survival bonus.

    B(t) = 0.025 * (1 - exp(-t / 100))

    No additional bonus on episode-ending transitions.
    """

    weight = SURVIVAL_WEIGHT
    reference_steps = SURVIVAL_REFERENCE_STEPS

    def survival_bonus(self, t):

        t = max(1, t)

        return self.weight * (
            1.0 - exp(-t / self.reference_steps)
        )

    def bonus(self, ctx):

        if ctx.episode_done:
            return 0.0

        return self.survival_bonus(ctx.episode_steps)

    def config(self):

        return dict(
            super().config(),
            survival_bonus=self.weight,
            survival_reference_steps=self.reference_steps
        )

    def diagnostics(self):

        return {
            "survival_bonus": self.weight,
            "survival_reference_steps": self.reference_steps
        }


# ============================================================
# SELECTED CENTER ALIGNMENT REWARD
# ============================================================

class LinearAlignmentReward(RewardStrategy):
    """
    Linear center alignment bonus.

    B(d) = 0.02 * max(0, 1 - d)

    d is the normalized distance from the pipe gap center.
    """

    weight = ALIGNMENT_WEIGHT

    def bonus(self, ctx):

        if ctx.episode_done:
            return 0.0

        distance = normalized_distance(ctx.next_state)

        if distance is None:
            return 0.0

        return self.weight * max(
            0.0, 1.0 - distance
        )

    def config(self):

        return dict(
            super().config(),
            alignment_weight=self.weight,
            screen_width=SCREEN_WIDTH,
            screen_height=SCREEN_HEIGHT,
            player_height=PLAYER_HEIGHT,
            player_x=PLAYER_X,
            pipe_width=PIPE_WIDTH,
            pipe_gap=PIPE_GAP,
            pipe_velocity=PIPE_VEL_X
        )

    def diagnostics(self):

        return {
            "alignment_weight": self.weight
        }


# ============================================================
# SELECTED PIPE COMPLETION REWARD
# ============================================================

class QuadraticPipeW0005(RewardStrategy):
    """
    Capped quadratic pipe completion bonus.

    B(n) = 0.005 * min(n, 10)^2

    n is the cumulative number of pipes passed.
    """

    weight = PIPE_QUADRATIC_WEIGHT
    cap = PIPE_PROGRESSIVE_CAP

    def pipe_bonus(self, n):

        return self.weight * min(n, self.cap) ** 2

    def bonus(self, ctx):

        if ctx.pipes <= ctx.previous_pipes:
            return 0.0

        return sum(
            self.pipe_bonus(n)
            for n in range(
                ctx.previous_pipes + 1,
                ctx.pipes + 1
            )
        )

    def config(self):

        return dict(
            super().config(),
            pipe_weight=self.weight,
            pipe_cap=self.cap
        )

    def diagnostics(self):

        return {
            "pipe_weight": self.weight,
            "pipe_cap": self.cap
        }


# ============================================================
# EXPERIMENT REGISTRY
# ============================================================

@dataclass(frozen=True)
class RewardSpec:
    factory: type
    models: tuple[str, ...]


ALL_MODELS = (
    "baseline",
    "demos",
    "success",
    "success_combined"
)

BASELINE_ONLY = ("baseline",)


REGISTRY = {

    "default": RewardSpec(
        RewardStrategy,
        ALL_MODELS
    ),

    "survival_exponential_w0025": RewardSpec(
        ExponentialSurvivalW0025,
        BASELINE_ONLY
    ),

    "alignment_linear": RewardSpec(
        LinearAlignmentReward,
        BASELINE_ONLY
    ),

    "pipe_quadratic_w0005": RewardSpec(
        QuadraticPipeW0005,
        BASELINE_ONLY
    ),
}


REWARD_MODES = tuple(REGISTRY)


def make_reward(mode):
    return REGISTRY[mode].factory()


def default_models(mode):
    return REGISTRY[mode].models