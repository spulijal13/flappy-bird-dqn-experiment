"""Training-only reward strategies.

Add new experiments to REGISTRY below.
Never change a registered experiment after collecting results.
Register a new name instead.
"""

from dataclasses import dataclass
from collections import deque
from math import isfinite
from typing import Any, Mapping, Sequence


# ============================================================
# REWARD CONFIGURATION
# ============================================================

SURVIVAL_BONUS = 0.05

ALIGNMENT_WEIGHT = 0.02

GAMMA = 0.99


# ============================================================
# ENVIRONMENT GEOMETRY
# ============================================================

SCREEN_WIDTH = 288
SCREEN_HEIGHT = 512

PLAYER_WIDTH = 34
PLAYER_HEIGHT = 24

PIPE_WIDTH = 52
PIPE_GAP = 100
PIPE_VEL_X = -4

PLAYER_X = int(SCREEN_WIDTH * 0.2)

PLAYER_CENTER_OFFSET = (
    PLAYER_HEIGHT / 2 / SCREEN_HEIGHT
)

NORMALIZED_PIPE_WIDTH = PIPE_WIDTH / SCREEN_WIDTH
NORMALIZED_PIPE_GAP = PIPE_GAP / SCREEN_HEIGHT
NORMALIZED_PLAYER_X = PLAYER_X / SCREEN_WIDTH
NORMALIZED_PIPE_VEL_X = PIPE_VEL_X / SCREEN_WIDTH


# ============================================================
# CONTEXT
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
# ALIGNMENT HELPERS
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
    """Extract valid visible pipe gaps from observations."""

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

        # Ignore placeholder pipes outside the screen.
        # Real pipe gaps have a known normalized height.

        if abs(gap_height - NORMALIZED_PIPE_GAP) > 1e-5:
            continue

        pipes.append(PipeGap(x, top, bottom))

    return sorted(pipes, key=lambda pipe: pipe.x)


def upcoming_pipe(state):
    """Find the first pipe not fully cleared by the bird."""

    for pipe in visible_pipes(state):

        right_edge = pipe.x + NORMALIZED_PIPE_WIDTH

        if right_edge > NORMALIZED_PLAYER_X:
            return pipe

    return None


def bird_center(state):
    """Convert the bird's top position to its center."""

    y = float(state[9]) + PLAYER_CENTER_OFFSET

    if not isfinite(y):
        raise ValueError("Nonfinite bird position")

    return y


def normalized_distance(state, pipe=None):
    """Distance from bird center to pipe gap center."""

    if pipe is None:
        pipe = upcoming_pipe(state)

    if pipe is None:
        return None

    return abs(
        bird_center(state) - pipe.center
    ) / pipe.half_height


def clipped_distance(state, pipe=None):

    distance = normalized_distance(state, pipe)

    if distance is None:
        return None

    return min(distance, 1.0)


def alignment_quality(state):
    """Return alignment quality between zero and one."""

    distance = clipped_distance(state)

    if distance is None:
        return 0.0

    return 1.0 - distance


def same_pipe(previous_pipe, current_pipe):
    """Determine whether two observations target the same pipe."""

    if previous_pipe is None or current_pipe is None:
        return False

    expected_x = (
        previous_pipe.x + NORMALIZED_PIPE_VEL_X
    )

    return (
        abs(current_pipe.x - expected_x) < 1e-5
        and abs(current_pipe.top - previous_pipe.top) < 1e-5
        and abs(current_pipe.bottom - previous_pipe.bottom) < 1e-5
    )


# ============================================================
# BASE REWARD STRATEGY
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
# SURVIVAL REWARD
# ============================================================

class SurvivalReward(RewardStrategy):

    def bonus(self, ctx):

        if ctx.episode_done:
            return 0.0

        return SURVIVAL_BONUS

    def config(self):
        return dict(
            super().config(),
            survival_bonus=SURVIVAL_BONUS
        )

    def diagnostics(self):
        return {
            "survival_bonus": SURVIVAL_BONUS
        }


# ============================================================
# COMMON ALIGNMENT STRATEGY
# ============================================================

class AlignmentReward(RewardStrategy):

    weight = ALIGNMENT_WEIGHT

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
# 1. LINEAR ALIGNMENT
# ============================================================

class LinearAlignmentReward(AlignmentReward):

    def bonus(self, ctx):

        if ctx.episode_done:
            return 0.0

        distance = normalized_distance(ctx.next_state)

        if distance is None:
            return 0.0

        return self.weight * max(
            0.0, 1.0 - distance
        )


# ============================================================
# 2. QUADRATIC ALIGNMENT
# ============================================================

class QuadraticAlignmentReward(AlignmentReward):

    def bonus(self, ctx):

        if ctx.episode_done:
            return 0.0

        distance = normalized_distance(ctx.next_state)

        if distance is None:
            return 0.0

        return self.weight * max(
            0.0, 1.0 - distance ** 2
        )


# ============================================================
# 3. ALIGNMENT PENALTY
# ============================================================

class PenaltyAlignmentReward(AlignmentReward):

    def bonus(self, ctx):

        if ctx.episode_done:
            return 0.0

        distance = clipped_distance(ctx.next_state)

        if distance is None:
            return 0.0

        return -self.weight * distance


# ============================================================
# 4. ALIGNMENT PROGRESS
# ============================================================

class ProgressAlignmentReward(AlignmentReward):

    def bonus(self, ctx):

        if ctx.episode_done:
            return 0.0

        previous_pipe = upcoming_pipe(ctx.state)
        current_pipe = upcoming_pipe(ctx.next_state)

        # Do not compare distances to different pipes.

        if not same_pipe(previous_pipe, current_pipe):
            return 0.0

        previous_distance = clipped_distance(
            ctx.state,
            previous_pipe
        )

        current_distance = clipped_distance(
            ctx.next_state,
            current_pipe
        )

        return self.weight * (
            previous_distance - current_distance
        )


# ============================================================
# 5. POTENTIAL-BASED ALIGNMENT
# ============================================================

class PotentialAlignmentReward(AlignmentReward):

    def potential(self, state):

        return self.weight * alignment_quality(state)

    def bonus(self, ctx):

        previous_potential = self.potential(ctx.state)

        # A true terminal state has zero potential.
        # Truncated transitions retain their next-state
        # potential because our DQN bootstraps on truncation.

        if ctx.terminated:
            current_potential = 0.0
        else:
            current_potential = self.potential(
                ctx.next_state
            )

        return (
            GAMMA * current_potential
            - previous_potential
        )

    def config(self):

        return dict(
            super().config(),
            gamma=GAMMA
        )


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


REGISTRY = {

    "default": RewardSpec(
        RewardStrategy,
        ALL_MODELS
    ),

    "survival": RewardSpec(
        SurvivalReward,
        ("baseline",)
    ),

    "alignment_linear": RewardSpec(
        LinearAlignmentReward,
        ("baseline",)
    ),

    "alignment_quadratic": RewardSpec(
        QuadraticAlignmentReward,
        ("baseline",)
    ),

    "alignment_penalty": RewardSpec(
        PenaltyAlignmentReward,
        ("baseline",)
    ),

    "alignment_progress": RewardSpec(
        ProgressAlignmentReward,
        ("baseline",)
    ),

    "alignment_potential": RewardSpec(
        PotentialAlignmentReward,
        ("baseline",)
    ),
}


# ============================================================
# ALIGNMENT WEIGHT SENSITIVITY
# ============================================================

class LinearAlignmentW001(LinearAlignmentReward):
    weight = 0.01


class LinearAlignmentW005(LinearAlignmentReward):
    weight = 0.05


class QuadraticAlignmentW001(QuadraticAlignmentReward):
    weight = 0.01


class QuadraticAlignmentW005(QuadraticAlignmentReward):
    weight = 0.05


REGISTRY.update({
    "alignment_linear_w001": RewardSpec(
        LinearAlignmentW001,
        ("baseline",)
    ),

    "alignment_linear_w005": RewardSpec(
        LinearAlignmentW005,
        ("baseline",)
    ),

    "alignment_quadratic_w001": RewardSpec(
        QuadraticAlignmentW001,
        ("baseline",)
    ),

    "alignment_quadratic_w005": RewardSpec(
        QuadraticAlignmentW005,
        ("baseline",)
    ),
})


REWARD_MODES = tuple(REGISTRY)


def make_reward(mode):
    return REGISTRY[mode].factory()


def default_models(mode):
    return REGISTRY[mode].models