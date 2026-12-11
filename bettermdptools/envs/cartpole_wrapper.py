"""
Author: John Mansfield
BSD 3-Clause License
"""

import gymnasium as gym

from bettermdptools.envs.cartpole_model import DiscretizedCartPole


class CustomTransformObservation(gym.wrappers.TransformObservation):
    """Transform observations while declaring the transformed space."""

    def __init__(self, env, func, observation_space):
        """
        Transform observations while declaring the transformed observation space.

        Parameters
        ----------
        env : gymnasium.Env
            Base environment to be wrapped.
        func : lambda
            Function that converts the observation.
        observation_space : gymnasium.spaces.Space
            New observation space.
        """
        super().__init__(env=env, func=func, observation_space=observation_space)


class CartpoleWrapper(gym.Wrapper):
    """Expose discrete CartPole observations and a tabular transition model.

    See `DiscretizedCartPole` for supported environments and model geometry.
    The wrapped environment supplies rewards and both episode flags at runtime.
    """

    def __init__(self, env: gym.Env):
        dpole = DiscretizedCartPole(env)
        self._P = dpole.P
        self._transform_obs = dpole.transform_obs
        env = CustomTransformObservation(
            env, self._transform_obs, gym.spaces.Discrete(dpole.n_states)
        )
        super().__init__(env)

    @property
    def P(self):
        """Transitions keyed by state then action.

        Each entry is a list of (probability, next state, reward, terminated)
        tuples. The termination flag covers physical failure.
        """
        return self._P

    @property
    def transform_obs(self):
        """Encode one raw CartPole observation using the model's grid."""
        return self._transform_obs
