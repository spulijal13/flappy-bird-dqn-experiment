"""Unit tests for the frozen reward strategies."""

import unittest

from dataclasses import replace
from math import exp, isfinite

from rewards import (
    StepContext,
    EpisodeResult,
    make_reward,
    default_models,
    upcoming_pipe,
    normalized_distance,
    PLAYER_CENTER_OFFSET,
    NORMALIZED_PIPE_GAP,
    NORMALIZED_PIPE_VEL_X,
    SURVIVAL_WEIGHT,
    SURVIVAL_REFERENCE_STEPS,
    ALIGNMENT_WEIGHT,
    PIPE_QUADRATIC_WEIGHT,
    PIPE_PROGRESSIVE_CAP,
    REWARD_MODES,
)


# ============================================================
# TEST CONFIGURATION
# ============================================================

SURVIVAL_MODE = "survival_exponential_w0025"
ALIGNMENT_MODE = "alignment_linear"
PIPE_MODE = "pipe_quadratic_w0005"


# ============================================================
# SYNTHETIC OBSERVATION
# ============================================================

def make_state(distance=0.0, x=0.4, center=0.4):

    half_gap = NORMALIZED_PIPE_GAP / 2

    top = center - half_gap
    bottom = center + half_gap

    bird_y = (
        center
        + distance * half_gap
        - PLAYER_CENTER_OFFSET
    )

    return [
        x, top, bottom,

        1.0, 0.0, 1.0,
        1.0, 0.0, 1.0,

        bird_y,
        0.0,
        0.0
    ]


# ============================================================
# EXPECTED SURVIVAL FORMULA
# ============================================================

def expected_survival(t):

    return 0.025 * (
        1.0 - exp(-max(1, t) / 100)
    )


# ============================================================
# UNIT TESTS
# ============================================================

class RewardTests(unittest.TestCase):

    def setUp(self):

        self.ctx = StepContext(
            state=make_state(),
            next_state=make_state(
                x=0.4 + NORMALIZED_PIPE_VEL_X
            ),
            action=0,
            raw_reward=0.1,
            terminated=False,
            truncated=False,
            episode_done=False,
            previous_pipes=0,
            pipes=0,
            step=1,
            episode=1,
            episode_steps=1,
            info={}
        )

    def transition(self, previous, current):

        return replace(
            self.ctx,
            state=make_state(previous),
            next_state=make_state(
                current,
                x=0.4 + NORMALIZED_PIPE_VEL_X
            )
        )

    def pipe_transition(self, n):

        return replace(
            self.ctx,
            raw_reward=1.0,
            previous_pipes=n - 1,
            pipes=n
        )

    def survival_transition(self, t):

        return replace(
            self.ctx,
            episode_steps=t
        )

    # ========================================================
    # DEFAULT REWARD
    # ========================================================

    def test_default_reward(self):

        reward = make_reward("default")

        for raw in (0.1, 1.0, -0.5, -1.0):

            with self.subTest(raw=raw):

                ctx = replace(
                    self.ctx,
                    raw_reward=raw
                )

                self.assertEqual(
                    reward.bonus(ctx),
                    0.0
                )

                self.assertEqual(
                    reward.shape(ctx),
                    raw
                )

    # ========================================================
    # SURVIVAL CONFIGURATION
    # ========================================================

    def test_survival_configuration(self):

        reward = make_reward(SURVIVAL_MODE)

        self.assertEqual(SURVIVAL_WEIGHT, 0.025)
        self.assertEqual(SURVIVAL_REFERENCE_STEPS, 100)

        self.assertEqual(reward.weight, 0.025)
        self.assertEqual(reward.reference_steps, 100)

        for metadata in (
            reward.config(),
            reward.diagnostics()
        ):

            self.assertEqual(
                metadata["survival_bonus"],
                0.025
            )

            self.assertEqual(
                metadata["survival_reference_steps"],
                100
            )

    # ========================================================
    # SURVIVAL FORMULA
    # ========================================================

    def test_survival_formula(self):

        reward = make_reward(SURVIVAL_MODE)

        for t in (
            1, 2, 10, 25, 50, 75,
            99, 100, 101, 200, 500, 1000
        ):

            with self.subTest(t=t):

                ctx = self.survival_transition(t)

                expected = expected_survival(t)

                self.assertAlmostEqual(
                    reward.bonus(ctx),
                    expected
                )

                self.assertAlmostEqual(
                    reward.shape(ctx),
                    0.1 + expected
                )

    def test_survival_bounds(self):

        reward = make_reward(SURVIVAL_MODE)

        for t in (
            1, 10, 100, 1000, 10000
        ):

            with self.subTest(t=t):

                bonus = reward.bonus(
                    self.survival_transition(t)
                )

                self.assertTrue(isfinite(bonus))
                self.assertGreaterEqual(bonus, 0.0)
                self.assertLessEqual(bonus, 0.025)

    def test_survival_monotonicity(self):

        reward = make_reward(SURVIVAL_MODE)

        bonuses = [
            reward.bonus(
                self.survival_transition(t)
            )
            for t in (
                1, 10, 25, 50, 100, 200, 500
            )
        ]

        for a, b in zip(bonuses, bonuses[1:]):

            self.assertLess(a, b)

    def test_survival_asymptote(self):

        reward = make_reward(SURVIVAL_MODE)

        self.assertAlmostEqual(
            reward.survival_bonus(10000),
            0.025
        )

    # ========================================================
    # SURVIVAL TERMINAL CONDITIONS
    # ========================================================

    def test_survival_collision(self):

        ctx = replace(
            self.ctx,
            episode_steps=100,
            raw_reward=-1.0,
            terminated=True,
            episode_done=True
        )

        reward = make_reward(SURVIVAL_MODE)

        self.assertEqual(reward.bonus(ctx), 0.0)
        self.assertEqual(reward.shape(ctx), -1.0)

    def test_survival_truncation(self):

        ctx = replace(
            self.ctx,
            episode_steps=100,
            truncated=True,
            episode_done=True
        )

        reward = make_reward(SURVIVAL_MODE)

        self.assertEqual(reward.bonus(ctx), 0.0)
        self.assertEqual(reward.shape(ctx), 0.1)

    def test_survival_manual_cap(self):

        ctx = replace(
            self.ctx,
            episode_steps=10000,
            episode_done=True
        )

        self.assertEqual(
            make_reward(SURVIVAL_MODE).bonus(ctx),
            0.0
        )

    def test_survival_above_screen(self):

        ctx = replace(
            self.ctx,
            episode_steps=50,
            raw_reward=-0.5
        )

        self.assertAlmostEqual(
            make_reward(SURVIVAL_MODE).shape(ctx),
            -0.5 + expected_survival(50)
        )

    def test_survival_pipe_completion(self):

        ctx = replace(
            self.pipe_transition(5),
            episode_steps=100
        )

        self.assertAlmostEqual(
            make_reward(SURVIVAL_MODE).shape(ctx),
            1.0 + expected_survival(100)
        )

    # ========================================================
    # SURVIVAL INDEPENDENCE AND RESET
    # ========================================================

    def test_survival_independent_of_alignment(self):

        reward = make_reward(SURVIVAL_MODE)

        centered = replace(
            self.survival_transition(50),
            next_state=make_state(0)
        )

        off_center = replace(
            self.survival_transition(50),
            next_state=make_state(1.5)
        )

        self.assertEqual(
            reward.bonus(centered),
            reward.bonus(off_center)
        )

    def test_survival_independent_of_pipe_score(self):

        reward = make_reward(SURVIVAL_MODE)

        a = replace(
            self.survival_transition(50),
            previous_pipes=0,
            pipes=0
        )

        b = replace(
            self.survival_transition(50),
            previous_pipes=4,
            pipes=5
        )

        self.assertEqual(
            reward.bonus(a),
            reward.bonus(b)
        )

    def test_survival_episode_reset(self):

        reward = make_reward(SURVIVAL_MODE)

        first_bonus = reward.bonus(
            self.survival_transition(1)
        )

        reward.bonus(
            self.survival_transition(200)
        )

        reward.on_episode_end(
            EpisodeResult(
                1, 200, 3, 200, 20.0, 25.0
            )
        )

        reward.on_episode_start(make_state(), {})

        self.assertAlmostEqual(
            reward.bonus(
                self.survival_transition(1)
            ),
            first_bonus
        )

    def test_survival_episode_reward_total(self):

        reward = make_reward(SURVIVAL_MODE)

        for length in (10, 50, 100, 200):

            actual = 0.0

            for t in range(1, length + 1):

                ctx = replace(
                    self.survival_transition(t),
                    episode_done=(t == length),
                    terminated=(t == length)
                )

                actual += reward.bonus(ctx)

            expected = sum(
                expected_survival(t)
                for t in range(1, length)
            )

            with self.subTest(length=length):

                self.assertAlmostEqual(
                    actual,
                    expected
                )

    # ========================================================
    # ALIGNMENT GEOMETRY
    # ========================================================

    def test_center_distance(self):

        self.assertAlmostEqual(
            normalized_distance(make_state(0)),
            0.0
        )

    def test_halfway_distance(self):

        self.assertAlmostEqual(
            normalized_distance(make_state(0.5)),
            0.5
        )

    def test_gap_edge_distance(self):

        self.assertAlmostEqual(
            normalized_distance(make_state(1)),
            1.0
        )

    def test_alignment_symmetry(self):

        self.assertAlmostEqual(
            normalized_distance(make_state(-0.5)),
            normalized_distance(make_state(0.5))
        )

    def test_ignore_placeholder(self):

        state = make_state()

        state[0:3] = [1.0, 0.0, 1.0]

        self.assertIsNone(
            upcoming_pipe(state)
        )

    def test_ignore_passed_pipe(self):

        state = make_state(x=-0.1)

        state[3:6] = [
            0.5,
            0.3,
            0.3 + NORMALIZED_PIPE_GAP
        ]

        self.assertAlmostEqual(
            upcoming_pipe(state).x,
            0.5
        )

    # ========================================================
    # ALIGNMENT CONFIGURATION AND FORMULA
    # ========================================================

    def test_alignment_weight(self):

        reward = make_reward(ALIGNMENT_MODE)

        self.assertEqual(ALIGNMENT_WEIGHT, 0.02)
        self.assertEqual(reward.weight, 0.02)

        for metadata in (
            reward.config(),
            reward.diagnostics()
        ):

            self.assertEqual(
                metadata["alignment_weight"],
                0.02
            )

    def test_alignment_formula(self):

        reward = make_reward(ALIGNMENT_MODE)

        for distance in (
            -1.5, -1.0, -0.5,
            0, 0.25, 0.5, 0.75, 1, 1.5
        ):

            with self.subTest(distance=distance):

                expected = 0.02 * max(
                    0.0, 1.0 - abs(distance)
                )

                self.assertAlmostEqual(
                    reward.bonus(
                        self.transition(0, distance)
                    ),
                    expected
                )

    def test_alignment_survival(self):

        self.assertAlmostEqual(
            make_reward(ALIGNMENT_MODE).shape(self.ctx),
            0.12
        )

    def test_alignment_pipe(self):

        self.assertAlmostEqual(
            make_reward(ALIGNMENT_MODE).shape(
                self.pipe_transition(1)
            ),
            1.02
        )

    # ========================================================
    # ALIGNMENT TERMINAL CONDITIONS
    # ========================================================

    def test_alignment_terminal(self):

        ctx = replace(
            self.ctx,
            raw_reward=-1.0,
            terminated=True,
            episode_done=True
        )

        self.assertEqual(
            make_reward(ALIGNMENT_MODE).shape(ctx),
            -1.0
        )

    def test_alignment_truncated(self):

        ctx = replace(
            self.ctx,
            truncated=True,
            episode_done=True
        )

        self.assertEqual(
            make_reward(ALIGNMENT_MODE).shape(ctx),
            0.1
        )

    def test_alignment_manual_cap(self):

        ctx = replace(
            self.ctx,
            episode_done=True
        )

        self.assertEqual(
            make_reward(ALIGNMENT_MODE).shape(ctx),
            0.1
        )

    def test_alignment_no_visible_pipe(self):

        state = [
            1.0, 0.0, 1.0,
            1.0, 0.0, 1.0,
            1.0, 0.0, 1.0,
            0.4, 0.0, 0.0
        ]

        ctx = replace(
            self.ctx,
            state=state,
            next_state=state
        )

        self.assertEqual(
            make_reward(ALIGNMENT_MODE).bonus(ctx),
            0.0
        )

    # ========================================================
    # PIPE CONFIGURATION AND FORMULA
    # ========================================================

    def test_pipe_configuration(self):

        reward = make_reward(PIPE_MODE)

        self.assertEqual(PIPE_QUADRATIC_WEIGHT, 0.005)
        self.assertEqual(PIPE_PROGRESSIVE_CAP, 10)

        self.assertEqual(reward.weight, 0.005)
        self.assertEqual(reward.cap, 10)

        for metadata in (
            reward.config(),
            reward.diagnostics()
        ):

            self.assertEqual(
                metadata["pipe_weight"],
                0.005
            )

            self.assertEqual(
                metadata["pipe_cap"],
                10
            )

    def test_pipe_formula(self):

        reward = make_reward(PIPE_MODE)

        expected = {
            1: 0.005,
            2: 0.020,
            3: 0.045,
            4: 0.080,
            5: 0.125,
            6: 0.180,
            7: 0.245,
            8: 0.320,
            9: 0.405,
            10: 0.500,
            11: 0.500,
            20: 0.500,
            100: 0.500
        }

        for n, bonus in expected.items():

            with self.subTest(pipe=n):

                ctx = self.pipe_transition(n)

                self.assertAlmostEqual(
                    reward.bonus(ctx),
                    bonus
                )

                self.assertAlmostEqual(
                    reward.shape(ctx),
                    1.0 + bonus
                )

    def test_pipe_cap(self):

        reward = make_reward(PIPE_MODE)

        for n in (10, 11, 20, 100, 1000):

            with self.subTest(pipe=n):

                self.assertAlmostEqual(
                    reward.pipe_bonus(n),
                    0.5
                )

    def test_pipe_no_completion(self):

        reward = make_reward(PIPE_MODE)

        self.assertEqual(reward.bonus(self.ctx), 0.0)
        self.assertEqual(reward.shape(self.ctx), 0.1)

    def test_pipe_no_duplicate(self):

        ctx = replace(
            self.ctx,
            previous_pipes=5,
            pipes=5
        )

        self.assertEqual(
            make_reward(PIPE_MODE).bonus(ctx),
            0.0
        )

    # ========================================================
    # PIPE TERMINAL CONDITIONS
    # ========================================================

    def test_pipe_collision(self):

        ctx = replace(
            self.ctx,
            previous_pipes=3,
            pipes=3,
            raw_reward=-1.0,
            terminated=True,
            episode_done=True
        )

        self.assertEqual(
            make_reward(PIPE_MODE).shape(ctx),
            -1.0
        )

    def test_pipe_above_screen(self):

        ctx = replace(
            self.ctx,
            raw_reward=-0.5
        )

        self.assertEqual(
            make_reward(PIPE_MODE).shape(ctx),
            -0.5
        )

    def test_pipe_truncated_without_completion(self):

        ctx = replace(
            self.ctx,
            truncated=True,
            episode_done=True
        )

        self.assertEqual(
            make_reward(PIPE_MODE).shape(ctx),
            0.1
        )

    def test_pipe_completion_at_episode_end(self):

        ctx = replace(
            self.pipe_transition(1),
            truncated=True,
            episode_done=True
        )

        self.assertAlmostEqual(
            make_reward(PIPE_MODE).shape(ctx),
            1.005
        )

    def test_pipe_multiple_completions(self):

        ctx = replace(
            self.ctx,
            previous_pipes=2,
            pipes=5
        )

        self.assertAlmostEqual(
            make_reward(PIPE_MODE).bonus(ctx),
            0.25
        )

    # ========================================================
    # PIPE INDEPENDENCE AND RESET
    # ========================================================

    def test_pipe_independent_of_alignment(self):

        reward = make_reward(PIPE_MODE)

        centered = replace(
            self.pipe_transition(5),
            next_state=make_state(0)
        )

        off_center = replace(
            self.pipe_transition(5),
            next_state=make_state(1.5)
        )

        self.assertAlmostEqual(
            reward.bonus(centered),
            0.125
        )

        self.assertEqual(
            reward.bonus(centered),
            reward.bonus(off_center)
        )

    def test_pipe_independent_of_survival_time(self):

        reward = make_reward(PIPE_MODE)

        a = replace(
            self.pipe_transition(5),
            episode_steps=100
        )

        b = replace(
            self.pipe_transition(5),
            episode_steps=500
        )

        self.assertEqual(
            reward.bonus(a),
            reward.bonus(b)
        )

    def test_pipe_episode_reset(self):

        reward = make_reward(PIPE_MODE)

        reward.on_episode_end(
            EpisodeResult(
                1, 100, 20, 100, 20.0, 25.0
            )
        )

        reward.on_episode_start(make_state(), {})

        self.assertAlmostEqual(
            reward.bonus(self.pipe_transition(1)),
            0.005
        )

    # ========================================================
    # HISTORY AND REGISTRY
    # ========================================================

    def test_history_isolation(self):

        for mode in REWARD_MODES:

            with self.subTest(mode=mode):

                a = make_reward(mode)
                b = make_reward(mode)

                a.on_episode_end(
                    EpisodeResult(
                        1, 10, 1, 10, 1.0, 1.0
                    )
                )

                self.assertEqual(len(a.history), 1)
                self.assertEqual(len(b.history), 0)

    def test_registry(self):

        self.assertEqual(
            REWARD_MODES,
            (
                "default",
                SURVIVAL_MODE,
                ALIGNMENT_MODE,
                PIPE_MODE
            )
        )

        self.assertEqual(
            default_models("default"),
            (
                "baseline",
                "demos",
                "success",
                "success_combined"
            )
        )

        for mode in (
            SURVIVAL_MODE,
            ALIGNMENT_MODE,
            PIPE_MODE
        ):

            with self.subTest(mode=mode):

                self.assertEqual(
                    default_models(mode),
                    ("baseline",)
                )


if __name__ == "__main__":
    unittest.main()