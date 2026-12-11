"""Validation for the default CartPole interval model."""

import sys
from collections import defaultdict
from itertools import product
from math import sqrt
from types import ModuleType

import gymnasium as gym
import numpy as np
import pytest

from bettermdptools.envs.cartpole_model import DiscretizedCartPole, _CartPolePhysics
from bettermdptools.envs.cartpole_wrapper import CartpoleWrapper
from bettermdptools.experiments import run
from bettermdptools.experiments.env_factory import EnvFactory

SHAPE = (3, 3, 12, 3)


def test_default_model_probabilities_and_encoder():
    bundle = EnvFactory().make("CartPole-v1")
    try:
        assert bundle.nS == 324 and bundle.nA == 2
        assert list(bundle.P) == list(range(bundle.nS))
        assert bundle.env.P is bundle.P
        encoder = bundle.env.transform_obs
        base = bundle.env.unwrapped
        bounds = (base.x_threshold, 3.0, base.theta_threshold_radians, 1.5)
        edges = tuple(
            np.linspace(-bound, bound, bins + 1) for bound, bins in zip(bounds, SHAPE)
        )
        centers = np.array(
            list(product(*[(axis[1:] + axis[:-1]) / 2 for axis in edges]))
        )
        np.testing.assert_array_equal(
            [encoder(center) for center in centers], np.arange(bundle.nS)
        )
        assert encoder([-100] * 4) == 0
        assert encoder([100] * 4) == bundle.nS - 1
        assert encoder(np.array([-4.8, -np.inf, -0.42, -np.inf])) == 0
        assert encoder(np.array([4.8, np.inf, 0.42, np.inf])) == bundle.nS - 1
        for dim, axis in enumerate(edges):
            for cell, edge in enumerate(axis[1:-1], start=1):
                point = centers[0].copy()
                point[dim] = edge
                assert np.unravel_index(encoder(point), SHAPE)[dim] == cell
                point[dim] = np.nextafter(edge, -np.inf)
                assert np.unravel_index(encoder(point), SHAPE)[dim] == cell - 1
        for actions in bundle.P.values():
            assert list(actions) == [0, 1]
            for row in actions.values():
                assert row
                assert len(row) == len({(s, done) for _, s, _, done in row})
                assert sum(p for p, *_ in row) == pytest.approx(1.0, abs=1e-14)
                for probability, state, reward, done in row:
                    assert 0 < probability <= 1
                    assert bundle.env.observation_space.contains(state)
                    assert reward == 1.0 and isinstance(done, bool)
    finally:
        bundle.env.close()


def test_direct_model_matches_wrapper():
    base = gym.make("CartPole-v1")
    try:
        model = DiscretizedCartPole(base)
        env = CartpoleWrapper(base)
        assert model.n_states == env.observation_space.n == 324
        assert model.P == env.P
        obs, _ = base.reset(seed=990501)
        assert model.transform_obs(obs) == env.transform_obs(obs)
        for encode in (model.transform_obs, env.transform_obs):
            with pytest.raises(ValueError, match="single CartPole observation"):
                encode([obs, obs])
        model.edges = tuple(np.array([0.0, 100.0, 200.0]) for _ in SHAPE)
        assert model.transform_obs([0.0] * 4) == env.transform_obs([0.0] * 4)
    finally:
        base.close()


@pytest.mark.parametrize("human_rendering", [False, True])
def test_model_supports_rendering_wrappers(tmp_path, monkeypatch, human_rendering):
    monkeypatch.setitem(sys.modules, "moviepy", ModuleType("moviepy"))
    recorded = gym.make("CartPole-v1", render_mode="rgb_array", max_episode_steps=1)
    reference = gym.make("CartPole-v1", max_episode_steps=1)
    try:
        recorded = gym.wrappers.RecordVideo(
            recorded, str(tmp_path / "videos"), episode_trigger=lambda _: False
        )
        if human_rendering:
            recorded = gym.wrappers.HumanRendering(recorded)
            monkeypatch.setattr(recorded, "_render_frame", lambda: None)
        model = DiscretizedCartPole(recorded)
        wrapped = CartpoleWrapper(recorded)
        expected = CartpoleWrapper(reference)
        assert model.P == wrapped.P == expected.P
        assert wrapped.reset(seed=990501) == expected.reset(seed=990501)
        assert wrapped.step(1) == expected.step(1)
    finally:
        reference.close()
        recorded.close()


@pytest.mark.parametrize(
    "physics_overrides",
    [
        pytest.param({}, id="standard"),
        pytest.param({"gravity": 0.0}, id="zero-gravity"),
        pytest.param({"force_mag": 0.0}, id="zero-force"),
        pytest.param({"polemass_length": 0.0}, id="zero-polemass-length"),
        pytest.param(
            {"masspole": 0.0, "polemass_length": 0.0, "total_mass": 1.0},
            id="massless-pole",
        ),
        pytest.param({"tau": 0.0}, id="frozen-state"),
        pytest.param(
            {
                "masscart": 0.0,
                "masspole": 0.1,
                "total_mass": 0.1,
                "polemass_length": 0.05,
            },
            id="massless-cart",
        ),
    ],
)
@pytest.mark.parametrize(
    ("integrator", "sutton_barto"),
    list(product(("euler", "semi-implicit euler"), (False, True))),
)
def test_quadrature_matches_real_step(integrator, sutton_barto, physics_overrides):
    env = gym.make("CartPole-v1", sutton_barto_reward=sutton_barto)
    try:
        base = env.unwrapped
        base.kinematics_integrator = integrator
        if integrator != "euler":
            base.gravity = 8.0
            base.total_mass = 1.3
            base.masspole = 0.2
            base.length = 0.4
            base.polemass_length = 0.08
            base.force_mag = 8.0
            base.tau = 0.026
            base.x_threshold = 1.3
            base.theta_threshold_radians = 0.23
        for name, value in physics_overrides.items():
            setattr(base, name, value)
        wrapped = CartpoleWrapper(env)
        edges = [
            np.linspace(-bound, bound, count + 1)
            for bound, count in zip(
                (base.x_threshold, 3.0, base.theta_threshold_radians, 1.5), SHAPE
            )
        ]
        snapshot = _CartPolePhysics.from_env(env)
        wrapped.reset(seed=990501)
        abscissae = ((1 - sqrt(3 / 5)) / 2, 0.5, (1 + sqrt(3 / 5)) / 2)
        weights = (5 / 18, 4 / 9, 5 / 18)
        for cell in [(0, 0, 0, 0), (0, 1, 9, 1), (1, 1, 5, 1), (2, 2, 11, 2)]:
            state = np.ravel_multi_index(cell, SHAPE)
            lower = np.array([a[i] for a, i in zip(edges, cell)])
            upper = np.array([a[i + 1] for a, i in zip(edges, cell)])
            for action in (0, 1):
                expected = defaultdict(float)
                for node in product(range(3), repeat=4):
                    fraction = np.array([abscissae[i] for i in node])
                    point = lower + fraction * (upper - lower)
                    base.state = point.copy()
                    base.steps_beyond_terminated = None
                    observation, reward, terminated, truncated, _ = base.step(action)
                    simulated, done = snapshot.step(point, action)
                    np.testing.assert_allclose(
                        simulated, base.state, rtol=0, atol=1e-14
                    )
                    assert done == terminated and not truncated
                    key = (wrapped.transform_obs(observation), reward, terminated)
                    expected[key] += np.prod([weights[i] for i in node])
                actual = {(s, r, d): p for p, s, r, d in wrapped.P[state][action]}
                assert actual == pytest.approx(expected, abs=1e-14)
    finally:
        env.close()


def test_wrapper_preserves_reset_and_episode_flags():
    base = gym.make("CartPole-v1", max_episode_steps=1, sutton_barto_reward=True)
    try:
        env = CartpoleWrapper(base)
        state, info = env.reset(seed=990511, options={"low": 0.0, "high": 0.0})
        assert state == env.transform_obs([0] * 4) and info == {}
        assert env.observation_space.contains(state)
        state, reward, terminated, truncated, info = env.step(0)
        assert reward == 0 and not terminated and truncated and info == {}
        assert env.observation_space.contains(state)
        env.reset(seed=990511)
        base.unwrapped.state = np.array([2.39, 2.0, 0.0, 0.0])
        state, reward, terminated, truncated, _ = env.step(1)
        assert terminated and truncated and reward == -1
        assert env.observation_space.contains(state)
    finally:
        base.close()


def test_model_rejects_transformed_rewards():
    env = gym.make("CartPole-v1")
    transformed = gym.wrappers.TransformReward(env, lambda reward: -reward)
    try:
        with pytest.raises(TypeError, match="supported wrappers"):
            CartpoleWrapper(transformed)
    finally:
        transformed.close()


@pytest.mark.parametrize(
    ("field", "message"),
    [("total_mass", "nonzero total mass"), ("length", "nonzero angular divisors")],
)
def test_model_rejects_zero_dynamics_divisors(field, message):
    env = gym.make("CartPole-v1")
    try:
        setattr(env.unwrapped, field, 0.0)
        with pytest.raises(ValueError, match=message):
            DiscretizedCartPole(env)
    finally:
        env.close()


@pytest.mark.parametrize(
    ("algorithm", "wrapper"),
    [
        ("vi", None),
        ("pi", CartpoleWrapper),
        ("q_learning", "bettermdptools.envs.cartpole_wrapper:CartpoleWrapper"),
        ("sarsa", None),
    ],
)
def test_public_experiment_runs_all_algorithms(algorithm, wrapper):
    algo_kwargs = (
        {"n_episodes": 2}
        if algorithm in ("q_learning", "sarsa")
        else {"gamma": 0.9, "theta": 0.5}
    )
    result = run(
        algorithm,
        "CartPole-v1",
        seed=990551,
        env_kwargs={"max_episode_steps": 3},
        wrapper=wrapper,
        algo_kwargs=algo_kwargs,
        eval_kwargs={"n_iters": 2},
    )
    assert result.meta["env"]["wrapper"] == "CartpoleWrapper"
    assert set(result.train["pi"]) == set(range(324))
    np.testing.assert_array_equal(result.eval["scores"], [3, 3])
