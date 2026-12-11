import unittest
import warnings
from tempfile import TemporaryDirectory

import gymnasium as gym
import numpy as np

from bettermdptools.algorithms.planner import Planner
from bettermdptools.algorithms.rl import RL
from bettermdptools.envs.acrobot_wrapper import AcrobotWrapper
from bettermdptools.envs.blackjack_wrapper import BlackjackWrapper
from bettermdptools.envs.cartpole_wrapper import CartpoleWrapper
from bettermdptools.envs.pendulum_wrapper import PendulumWrapper
from bettermdptools.utils.test_env import TestEnv


class TestEnvs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        base_env = gym.make("Blackjack-v1", render_mode=None)
        cls.blackjack = BlackjackWrapper(base_env)
        base_env = gym.make("CartPole-v1", render_mode=None)
        cls.cartpole = CartpoleWrapper(base_env)
        cls.frozen_lake = gym.make("FrozenLake8x8-v1", render_mode=None)
        cls.taxi = gym.make("Taxi-v4", render_mode=None)

        base_env = gym.make("Pendulum-v1", render_mode=None)
        cls.pendulum_cache = TemporaryDirectory(dir=".")
        cls.pendulum = PendulumWrapper(
            base_env,
            cache_dir=cls.pendulum_cache.name,
        )

        warnings.filterwarnings("ignore")
        warnings.filterwarnings("ignore")

    @classmethod
    def tearDownClass(cls):
        for env in (
            cls.blackjack,
            cls.cartpole,
            cls.frozen_lake,
            cls.taxi,
            cls.pendulum,
        ):
            env.close()
        cls.pendulum_cache.cleanup()

    def test_acrobot_value_iteration(self):
        # instantiate here so setup isn't slow every test
        base_env = gym.make("Acrobot-v1", render_mode=None)
        acrobot = AcrobotWrapper(base_env, angle_bins=2, velocity_bins=2)
        V, V_track, pi = Planner(acrobot.P).value_iteration(n_iters=2)
        self.assertIsNotNone(V, "Value function should not be None")
        self.assertIsNotNone(pi, "Policy should not be None")

        test_scores = TestEnv.test_env(env=acrobot, n_iters=1, pi=pi)
        mean_score = np.mean(test_scores)
        self.assertIsNotNone(mean_score, "Mean test score should not be None")

    def test_blackjack_value_iteration(self):
        V, V_track, pi = Planner(self.blackjack.P).value_iteration(n_iters=2)
        self.assertIsNotNone(V, "Value function should not be None")
        self.assertIsNotNone(pi, "Policy should not be None")

        test_scores = TestEnv.test_env(env=self.blackjack, n_iters=1, pi=pi)
        mean_score = np.mean(test_scores)
        self.assertIsNotNone(mean_score, "Mean test score should not be None")

    def test_cartpole_value_iteration(self):
        values, _, policy = Planner(self.cartpole.P).value_iteration_vectorized(
            gamma=0.99, n_iters=1001, theta=1e-6, dtype=np.float64
        )
        self.assertEqual(values.shape, (324,))
        self.assertEqual(set(policy), set(range(324)))
        for seed in range(950000, 950008):
            state, _ = self.cartpole.reset(seed=seed)
            for step in range(1, 501):
                state, reward, terminated, truncated, _ = self.cartpole.step(
                    policy[state]
                )
                self.assertEqual(reward, 1.0)
                self.assertFalse(terminated)
                if truncated:
                    break
            self.assertTrue(truncated)
            self.assertEqual(step, 500)

    def test_fl_value_iteration(self):
        V, V_track, pi = Planner(self.frozen_lake.unwrapped.P).value_iteration(
            n_iters=2
        )
        self.assertIsNotNone(V, "Value function should not be None")
        self.assertIsNotNone(pi, "Policy should not be None")

        test_scores = TestEnv.test_env(env=self.frozen_lake, n_iters=1, pi=pi)
        mean_score = np.mean(test_scores)
        self.assertIsNotNone(mean_score, "Mean test score should not be None")

    def test_taxi_value_iteration(self):
        V, V_track, pi = Planner(self.taxi.unwrapped.P).value_iteration(n_iters=2)
        self.assertIsNotNone(V, "Value function should not be None")
        self.assertIsNotNone(pi, "Policy should not be None")

        test_scores = TestEnv.test_env(env=self.taxi, n_iters=1, pi=pi)
        mean_score = np.mean(test_scores)
        self.assertIsNotNone(mean_score, "Mean test score should not be None")

    def test_pendulum_value_iteration(self):
        V, _, pi = Planner(self.pendulum.P).value_iteration(n_iters=2)
        self.assertIsNotNone(V, "Value function should not be None")
        self.assertIsNotNone(pi, "Policy should not be None")

        test_scores = TestEnv.test_env(env=self.pendulum, n_iters=1, pi=pi)
        mean_score = np.mean(test_scores)
        self.assertIsNotNone(mean_score, "Mean test score should not be None")

    # def test_acrobot_policy_iteration(self):
    #     # CURRENTLY TOO SLOW TO RUN
    #     V, V_track, pi = Planner(acrobot.P).policy_iteration(n_iters=1)
    #     self.assertIsNotNone(V, "Value function should not be None")
    #     self.assertIsNotNone(pi, "Policy should not be None")

    #     test_scores = TestEnv.test_env(env=acrobot, n_iters=1, pi=pi)
    #     mean_score = np.mean(test_scores)
    #     self.assertIsNotNone(mean_score, "Mean test score should not be None")

    def test_blackjack_policy_iteration(self):
        V, V_track, pi = Planner(self.blackjack.P).policy_iteration(n_iters=2)
        self.assertIsNotNone(V, "Value function should not be None")
        self.assertIsNotNone(pi, "Policy should not be None")

        test_scores = TestEnv.test_env(env=self.blackjack, n_iters=1, pi=pi)
        mean_score = np.mean(test_scores)
        self.assertIsNotNone(mean_score, "Mean test score should not be None")

    # def test_cartpole_policy_iteration(self):
    #     # TOO SLOW TO RUN RIGHT NOW
    #     V, V_track, pi = Planner(self.cartpole.P).policy_iteration(n_iters=1)
    #     self.assertIsNotNone(V, "Value function should not be None")
    #     self.assertIsNotNone(pi, "Policy should not be None")

    #     test_scores = TestEnv.test_env(env=self.cartpole, n_iters=1, pi=pi)
    #     mean_score = np.mean(test_scores)
    #     self.assertIsNotNone(mean_score, "Mean test score should not be None")

    def test_fl_policy_iteration(self):
        V, V_track, pi = Planner(self.frozen_lake.unwrapped.P).policy_iteration(
            n_iters=2
        )
        self.assertIsNotNone(V, "Value function should not be None")
        self.assertIsNotNone(pi, "Policy should not be None")

        test_scores = TestEnv.test_env(env=self.frozen_lake, n_iters=1, pi=pi)
        mean_score = np.mean(test_scores)
        self.assertIsNotNone(mean_score, "Mean test score should not be None")

    # def test_taxi_policy_iteration(self):
    #     # VERY SLOW TO RUN
    #     V, V_track, pi = Planner(self.taxi.unwrapped.P).policy_iteration(
    #         n_iters=1
    #     )
    #     self.assertIsNotNone(V, "Value function should not be None")
    #     self.assertIsNotNone(pi, "Policy should not be None")

    #     test_scores = TestEnv.test_env(env=self.taxi, n_iters=1, pi=pi)
    #     mean_score = np.mean(test_scores)
    #     self.assertIsNotNone(mean_score, "Mean test score should not be None")

    def test_acrobot_q_learning(self):
        # instantiate here so setup isn't slow every test
        base_env = gym.make("Acrobot-v1", render_mode=None)
        acrobot = AcrobotWrapper(base_env, angle_bins=2, velocity_bins=2)
        Q, V, pi, Q_track, pi_track, rewards = RL(acrobot).q_learning(n_episodes=2)
        self.assertIsNotNone(Q, "Q-table should not be None")
        self.assertIsNotNone(V, "Value function should not be None")
        self.assertIsNotNone(pi, "Policy should not be None")

        test_scores = TestEnv.test_env(env=acrobot, n_iters=1, pi=pi)
        mean_score = np.mean(test_scores)
        self.assertIsNotNone(mean_score, "Mean test score should not be None")

    # probably runs too long for CI
    # def test_pendulum_policy_iteration(self):
    #     V, _, pi = Planner(self.pendulum.P).policy_iteration(n_iters=2)
    #     self.assertIsNotNone(V, "Value function should not be None")
    #     self.assertIsNotNone(pi, "Policy should not be None")

    #     test_scores = TestEnv.test_env(env=self.pendulum, n_iters=1, pi=pi)
    #     mean_score = np.mean(test_scores)
    #     self.assertIsNotNone(mean_score, "Mean test score should not be None")

    def test_blackjack_q_learning(self):
        Q, V, pi, Q_track, pi_track, rewards = RL(self.blackjack).q_learning(
            n_episodes=2
        )
        self.assertIsNotNone(Q, "Q-table should not be None")
        self.assertIsNotNone(V, "Value function should not be None")
        self.assertIsNotNone(pi, "Policy should not be None")

        test_scores = TestEnv.test_env(env=self.blackjack, n_iters=1, pi=pi)
        mean_score = np.mean(test_scores)
        self.assertIsNotNone(mean_score, "Mean test score should not be None")

    def test_cartpole_q_learning(self):
        Q, V, pi, Q_track, pi_track, rewards = RL(self.cartpole).q_learning(
            n_episodes=2
        )
        self.assertIsNotNone(Q, "Q-table should not be None")
        self.assertIsNotNone(V, "Value function should not be None")
        self.assertIsNotNone(pi, "Policy should not be None")

        test_scores = TestEnv.test_env(env=self.cartpole, n_iters=1, pi=pi)
        mean_score = np.mean(test_scores)
        self.assertIsNotNone(mean_score, "Mean test score should not be None")

    def test_fl_q_learning(self):
        Q, V, pi, Q_track, pi_track, rewards = RL(self.frozen_lake).q_learning(
            n_episodes=2
        )
        self.assertIsNotNone(Q, "Q-table should not be None")
        self.assertIsNotNone(V, "Value function should not be None")
        self.assertIsNotNone(pi, "Policy should not be None")

        test_scores = TestEnv.test_env(env=self.frozen_lake, n_iters=1, pi=pi)
        mean_score = np.mean(test_scores)
        self.assertIsNotNone(mean_score, "Mean test score should not be None")

    def test_taxi_q_learning(self):
        Q, V, pi, Q_track, pi_track, rewards = RL(self.taxi).q_learning(n_episodes=2)
        self.assertIsNotNone(Q, "Q-table should not be None")
        self.assertIsNotNone(V, "Value function should not be None")
        self.assertIsNotNone(pi, "Policy should not be None")

        test_scores = TestEnv.test_env(env=self.taxi, n_iters=1, pi=pi)
        mean_score = np.mean(test_scores)
        self.assertIsNotNone(mean_score, "Mean test score should not be None")

    def test_pendulum_q_learning(self):
        Q, V, pi, Q_track, pi_track, rewards = RL(self.pendulum).q_learning(
            n_episodes=2
        )
        self.assertIsNotNone(Q, "Q-table should not be None")
        self.assertIsNotNone(V, "Value function should not be None")
        self.assertIsNotNone(pi, "Policy should not be None")

        test_scores = TestEnv.test_env(env=self.pendulum, n_iters=1, pi=pi)
        mean_score = np.mean(test_scores)
        self.assertIsNotNone(mean_score, "Mean test score should not be None")

    # def test_fail_on_purpose(self):
    #     self.assertTrue(False, "This test should fail")


if __name__ == "__main__":
    unittest.main()
