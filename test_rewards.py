import unittest

from dataclasses import replace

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
    ALIGNMENT_WEIGHT,
    GAMMA,
)


ALIGNMENT_MODES = (
    "alignment_linear",
    "alignment_quadratic",
    "alignment_penalty",
    "alignment_progress",
    "alignment_potential",
)

WEIGHT_MODES = (
    "alignment_linear_w001",
    "alignment_linear_w005",
    "alignment_quadratic_w001",
    "alignment_quadratic_w005",
)

ALL_ALIGNMENT_MODES = ALIGNMENT_MODES + WEIGHT_MODES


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

        # Placeholder pipes
        1.0, 0.0, 1.0,
        1.0, 0.0, 1.0,

        bird_y,
        0.0,
        0.0
    ]


# ============================================================
# TESTS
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

    # ========================================================
    # DEFAULT AND SURVIVAL
    # ========================================================

    def test_default(self):

        reward = make_reward("default")

        for raw in (0.1, 1.0, -0.5, -1.0):

            ctx = replace(
                self.ctx,
                raw_reward=raw
            )

            self.assertEqual(
                reward.shape(ctx),
                raw
            )

    def test_survival(self):

        reward = make_reward("survival")

        self.assertAlmostEqual(
            reward.shape(self.ctx),
            0.15
        )

        ctx = replace(
            self.ctx,
            raw_reward=1.0,
            pipes=1
        )

        self.assertAlmostEqual(
            reward.shape(ctx),
            1.05
        )

    def test_survival_terminal(self):

        ctx = replace(
            self.ctx,
            raw_reward=-1.0,
            terminated=True,
            episode_done=True
        )

        self.assertEqual(
            make_reward("survival").shape(ctx),
            -1.0
        )

    def test_survival_truncated(self):

        ctx = replace(
            self.ctx,
            truncated=True,
            episode_done=True
        )

        self.assertEqual(
            make_reward("survival").shape(ctx),
            0.1
        )

    def test_survival_manual_cap(self):

        ctx = replace(
            self.ctx,
            episode_done=True
        )

        self.assertEqual(
            make_reward("survival").shape(ctx),
            0.1
        )

    # ========================================================
    # GEOMETRY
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
            normalized_distance(make_state(1.0)),
            1.0
        )

    def test_above_and_below_center(self):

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

        pipe = upcoming_pipe(state)

        self.assertAlmostEqual(
            pipe.x,
            0.5
        )

    # ========================================================
    # LINEAR ALIGNMENT
    # ========================================================

    def test_linear_center(self):

        reward = make_reward("alignment_linear")

        self.assertAlmostEqual(
            reward.bonus(self.transition(0, 0)),
            0.02
        )

    def test_linear_halfway(self):

        reward = make_reward("alignment_linear")

        self.assertAlmostEqual(
            reward.bonus(self.transition(0, 0.5)),
            0.01
        )

    def test_linear_outside(self):

        reward = make_reward("alignment_linear")

        self.assertAlmostEqual(
            reward.bonus(self.transition(0, 1.5)),
            0.0
        )

    # ========================================================
    # QUADRATIC ALIGNMENT
    # ========================================================

    def test_quadratic_center(self):

        reward = make_reward("alignment_quadratic")

        self.assertAlmostEqual(
            reward.bonus(self.transition(0, 0)),
            0.02
        )

    def test_quadratic_halfway(self):

        reward = make_reward("alignment_quadratic")

        self.assertAlmostEqual(
            reward.bonus(self.transition(0, 0.5)),
            0.015
        )

    def test_quadratic_outside(self):

        reward = make_reward("alignment_quadratic")

        self.assertAlmostEqual(
            reward.bonus(self.transition(0, 1.5)),
            0.0
        )

    # ========================================================
    # ALIGNMENT PENALTY
    # ========================================================

    def test_penalty_center(self):

        reward = make_reward("alignment_penalty")

        self.assertAlmostEqual(
            reward.bonus(self.transition(0, 0)),
            0.0
        )

    def test_penalty_halfway(self):

        reward = make_reward("alignment_penalty")

        self.assertAlmostEqual(
            reward.bonus(self.transition(0, 0.5)),
            -0.01
        )

    def test_penalty_outside(self):

        reward = make_reward("alignment_penalty")

        self.assertAlmostEqual(
            reward.bonus(self.transition(0, 1.5)),
            -0.02
        )

    # ========================================================
    # ALIGNMENT PROGRESS
    # ========================================================

    def test_progress_improving(self):

        reward = make_reward("alignment_progress")

        self.assertAlmostEqual(
            reward.bonus(self.transition(0.8, 0.4)),
            0.008
        )

    def test_progress_worsening(self):

        reward = make_reward("alignment_progress")

        self.assertAlmostEqual(
            reward.bonus(self.transition(0.4, 0.8)),
            -0.008
        )

    def test_progress_unchanged(self):

        reward = make_reward("alignment_progress")

        self.assertAlmostEqual(
            reward.bonus(self.transition(0.4, 0.4)),
            0.0
        )

    def test_progress_pipe_switch(self):

        ctx = replace(
            self.ctx,
            state=make_state(0.8, x=0.4),
            next_state=make_state(0.2, x=0.8)
        )

        reward = make_reward("alignment_progress")

        self.assertEqual(
            reward.bonus(ctx),
            0.0
        )

    # ========================================================
    # POTENTIAL-BASED ALIGNMENT
    # ========================================================

    def test_potential_improving(self):

        reward = make_reward("alignment_potential")

        expected = (
            GAMMA * ALIGNMENT_WEIGHT * 0.6
            - ALIGNMENT_WEIGHT * 0.2
        )

        self.assertAlmostEqual(
            reward.bonus(self.transition(0.8, 0.4)),
            expected
        )

    def test_potential_terminal(self):

        reward = make_reward("alignment_potential")

        ctx = replace(
            self.transition(0.0, 0.5),
            terminated=True,
            episode_done=True,
            raw_reward=-1.0
        )

        self.assertAlmostEqual(
            reward.bonus(ctx),
            -0.02
        )

        self.assertAlmostEqual(
            reward.shape(ctx),
            -1.02
        )

    def test_potential_truncated(self):

        reward = make_reward("alignment_potential")

        ctx = replace(
            self.transition(0.8, 0.4),
            truncated=True,
            episode_done=True
        )

        expected = (
            GAMMA * ALIGNMENT_WEIGHT * 0.6
            - ALIGNMENT_WEIGHT * 0.2
        )

        self.assertAlmostEqual(
            reward.bonus(ctx),
            expected
        )

    def test_potential_telescoping(self):

        reward = make_reward("alignment_potential")

        states = [
            make_state(0.8),
            make_state(0.5),
            make_state(0.0),
            make_state(0.3)
        ]

        total = 0.0

        for t in range(len(states) - 1):

            ctx = replace(
                self.ctx,
                state=states[t],
                next_state=states[t + 1]
            )

            total += GAMMA ** t * reward.bonus(ctx)

        expected = (
            GAMMA ** (len(states) - 1)
            * reward.potential(states[-1])
            - reward.potential(states[0])
        )

        self.assertAlmostEqual(total, expected)

    # ========================================================
    # ALIGNMENT WEIGHT SENSITIVITY
    # ========================================================

    def test_alignment_weights(self):

        expected_weights = {
            "alignment_linear_w001": 0.01,
            "alignment_linear": 0.02,
            "alignment_linear_w005": 0.05,

            "alignment_quadratic_w001": 0.01,
            "alignment_quadratic": 0.02,
            "alignment_quadratic_w005": 0.05,
        }

        for mode, weight in expected_weights.items():

            with self.subTest(mode=mode):

                reward = make_reward(mode)

                self.assertAlmostEqual(
                    reward.weight,
                    weight
                )

                self.assertAlmostEqual(
                    reward.bonus(self.transition(0, 0)),
                    weight
                )

                self.assertEqual(
                    default_models(mode),
                    ("baseline",)
                )

                self.assertAlmostEqual(
                    reward.config()["alignment_weight"],
                    weight
                )

                self.assertAlmostEqual(
                    reward.diagnostics()["alignment_weight"],
                    weight
                )

    def test_linear_weight_sensitivity(self):

        modes = {
            "alignment_linear_w001": 0.01,
            "alignment_linear": 0.02,
            "alignment_linear_w005": 0.05,
        }

        for mode, weight in modes.items():

            with self.subTest(mode=mode):

                reward = make_reward(mode)

                for distance in (
                    0, 0.25, 0.5, 0.75, 1, 1.5
                ):

                    expected = weight * max(
                        0.0, 1.0 - distance
                    )

                    self.assertAlmostEqual(
                        reward.bonus(
                            self.transition(0, distance)
                        ),
                        expected
                    )

    def test_quadratic_weight_sensitivity(self):

        modes = {
            "alignment_quadratic_w001": 0.01,
            "alignment_quadratic": 0.02,
            "alignment_quadratic_w005": 0.05,
        }

        for mode, weight in modes.items():

            with self.subTest(mode=mode):

                reward = make_reward(mode)

                for distance in (
                    0, 0.25, 0.5, 0.75, 1, 1.5
                ):

                    expected = weight * max(
                        0.0, 1.0 - distance ** 2
                    )

                    self.assertAlmostEqual(
                        reward.bonus(
                            self.transition(0, distance)
                        ),
                        expected
                    )

    def test_weight_variants_terminal(self):

        ctx = replace(
            self.ctx,
            terminated=True,
            episode_done=True,
            raw_reward=-1.0
        )

        for mode in WEIGHT_MODES:

            with self.subTest(mode=mode):

                self.assertEqual(
                    make_reward(mode).shape(ctx),
                    -1.0
                )

    # ========================================================
    # COMMON ALIGNMENT TESTS
    # ========================================================

    def test_terminal_handling(self):

        ctx = replace(
            self.ctx,
            terminated=True,
            episode_done=True,
            raw_reward=-1.0
        )

        for mode in ALL_ALIGNMENT_MODES:

            if mode == "alignment_potential":
                continue

            with self.subTest(mode=mode):

                self.assertEqual(
                    make_reward(mode).shape(ctx),
                    -1.0
                )

    def test_no_visible_pipe(self):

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

        for mode in ALL_ALIGNMENT_MODES:

            with self.subTest(mode=mode):

                self.assertEqual(
                    make_reward(mode).bonus(ctx),
                    0.0
                )

    # ========================================================
    # HISTORY AND REGISTRY
    # ========================================================

    def test_history_isolation(self):

        a = make_reward("default")
        b = make_reward("default")

        a.on_episode_end(
            EpisodeResult(
                1, 10, 1, 10, 1.0, 1.0
            )
        )

        self.assertEqual(len(a.history), 1)
        self.assertEqual(len(b.history), 0)

    def test_registry(self):

        self.assertEqual(
            len(default_models("default")),
            4
        )

        self.assertEqual(
            default_models("survival"),
            ("baseline",)
        )

        for mode in ALL_ALIGNMENT_MODES:

            self.assertEqual(
                default_models(mode),
                ("baseline",)
            )


if __name__ == "__main__":
    unittest.main()