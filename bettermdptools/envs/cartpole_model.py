"""Interval transition model for Gymnasium CartPole."""

from dataclasses import dataclass, fields
from itertools import product
from math import prod

import gymnasium as gym
import numpy as np
from gymnasium.envs.classic_control.cartpole import CartPoleEnv

_SHAPE = (3, 3, 12, 3)
_VELOCITY_BOUNDS = (3.0, 1.5)
_ORDER = 3


@dataclass(frozen=True)
class _CartPolePhysics:
    """Snapshot the quantities and reward mode used by Gymnasium's step."""

    gravity: float
    total_mass: float
    masspole: float
    length: float
    polemass_length: float
    force_mag: float
    tau: float
    kinematics_integrator: str
    x_threshold: float
    theta_threshold_radians: float
    _sutton_barto_reward: bool

    @classmethod
    def from_env(cls, env):
        # These wrappers preserve CartPole's observation, action, and reward
        # semantics. TimeLimit adds truncation outside the modeled dynamics.
        supported_wrappers = (
            gym.wrappers.HumanRendering,
            gym.wrappers.TimeLimit,
            gym.wrappers.OrderEnforcing,
            gym.wrappers.PassiveEnvChecker,
            gym.wrappers.RecordEpisodeStatistics,
            gym.wrappers.RecordVideo,
            gym.wrappers.RenderCollection,
        )
        while type(env) in supported_wrappers:
            env = env.env
        if type(env) is not CartPoleEnv:
            raise TypeError(
                "CartPole model requires Gymnasium CartPoleEnv with supported wrappers"
            )
        return cls(**{field.name: getattr(env, field.name) for field in fields(cls)})

    def __post_init__(self):
        numeric = (
            self.gravity,
            self.total_mass,
            self.masspole,
            self.length,
            self.polemass_length,
            self.force_mag,
            self.tau,
            self.x_threshold,
            self.theta_threshold_radians,
        )
        if not all(np.isfinite(numeric)):
            raise ValueError("CartPole model requires finite physics parameters")
        if min(self.x_threshold, self.theta_threshold_radians) <= 0:
            raise ValueError("CartPole model requires positive termination thresholds")
        if self.total_mass == 0:
            raise ValueError("CartPole model requires nonzero total mass")

    def step(self, observations, action):
        x, velocity, angle, angular_velocity = np.moveaxis(observations, -1, 0)
        force = self.force_mag if action == 1 else -self.force_mag
        sine, cosine = np.sin(angle), np.cos(angle)
        temp = (
            force + self.polemass_length * np.square(angular_velocity) * sine
        ) / self.total_mass
        angular_divisor = self.length * (
            4 / 3 - self.masspole * np.square(cosine) / self.total_mass
        )
        if np.any(angular_divisor == 0) or not np.all(np.isfinite(angular_divisor)):
            raise ValueError("CartPole model requires finite, nonzero angular divisors")
        angle_acceleration = (self.gravity * sine - cosine * temp) / angular_divisor
        acceleration = temp - (
            self.polemass_length * angle_acceleration * cosine / self.total_mass
        )
        next_velocity = velocity + self.tau * acceleration
        next_angular_velocity = angular_velocity + self.tau * angle_acceleration
        if self.kinematics_integrator != "euler":
            velocity, angular_velocity = next_velocity, next_angular_velocity
        next_x = x + self.tau * velocity
        next_angle = angle + self.tau * angular_velocity
        terminated = (np.abs(next_x) > self.x_threshold) | (
            np.abs(next_angle) > self.theta_threshold_radians
        )
        successor = np.stack(
            (next_x, next_velocity, next_angle, next_angular_velocity), axis=-1
        )
        return successor, terminated


class DiscretizedCartPole:
    """Build a 324-state tabular model from a supplied Gymnasium CartPole.

    The uniform grid has (3, 3, 12, 3) cells along cart position, cart velocity,
    pole angle, and angular velocity. Position and angle use the instance's
    termination thresholds. Velocity bounds are ±3 m/s and ±1.5 rad/s.

    Each row of `P` aggregates the weighted successors of 81 Gauss-Legendre
    quadrature points under a uniform distribution within the cell. Termination
    uses the continuous successor, and the next state uses the same float32
    observation precision as Gymnasium. Time-limit truncation is handled by the
    live environment.

    The model snapshots dynamics and reward settings at construction. Rebuild
    it after changing either. Supported environments are Gymnasium's
    `CartPoleEnv` with Euler or semi-implicit integration, optionally wrapped by
    `TimeLimit`, `OrderEnforcing`, `PassiveEnvChecker`,
    `RecordEpisodeStatistics`, `RecordVideo`, `RenderCollection`, or
    `HumanRendering`.
    """

    def __init__(self, env: gym.Env):
        physics = _CartPolePhysics.from_env(env)
        self.n_states = prod(_SHAPE)
        limits = (
            physics.x_threshold,
            _VELOCITY_BOUNDS[0],
            physics.theta_threshold_radians,
            _VELOCITY_BOUNDS[1],
        )
        self._edges = tuple(
            np.linspace(-limit, limit, count + 1)
            for limit, count in zip(limits, _SHAPE)
        )
        for axis in self._edges:
            axis.setflags(write=False)
        self.P = self._build(physics)

    def transform_obs(self, observation):
        """Encode one CartPole observation as a C-order state index.

        Supply the four CartPole coordinates in a single vector. Interior
        edges belong to the cell on their right. Overflow maps to the outer
        cells.
        """
        observation = np.asarray(observation)
        if observation.shape != (len(_SHAPE),):
            raise ValueError(
                "Expected a single CartPole observation with four coordinates"
            )
        return self._encode(observation)

    def _encode(self, observations):
        indices = tuple(
            np.searchsorted(axis[1:-1], observations[..., i], side="right")
            for i, axis in enumerate(self._edges)
        )
        return np.ravel_multi_index(indices, _SHAPE)

    def _build(self, physics):
        cells = tuple(np.indices(_SHAPE).reshape(len(_SHAPE), -1))
        lower = np.column_stack([axis[i] for axis, i in zip(self._edges, cells)])
        upper = np.column_stack([axis[i + 1] for axis, i in zip(self._edges, cells)])
        nodes, weights = np.polynomial.legendre.leggauss(_ORDER)
        node_indices = np.array(list(product(range(_ORDER), repeat=len(_SHAPE))))
        fractions = (nodes[node_indices] + 1) / 2
        weights = np.prod(weights[node_indices] / 2, axis=1)
        points = lower[:, None, :] + (upper - lower)[:, None, :] * fractions
        model = {state: {} for state in range(self.n_states)}
        for action in (0, 1):
            successor, terminated = physics.step(points, action)
            # Gymnasium tests termination at float64, then emits float32.
            indices = self._encode(successor.astype(np.float32))
            for state, row in enumerate(2 * indices + terminated):
                outcomes, inverse = np.unique(row, return_inverse=True)
                probabilities = np.bincount(inverse, weights=weights)
                probabilities /= probabilities.sum()
                transitions = []
                for outcome, probability in zip(outcomes, probabilities):
                    next_state, done = divmod(int(outcome), 2)
                    reward = -float(done) if physics._sutton_barto_reward else 1.0
                    transitions.append(
                        (float(probability), next_state, reward, bool(done))
                    )
                model[state][action] = transitions
        return model
