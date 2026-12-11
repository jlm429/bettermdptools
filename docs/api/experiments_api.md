# Experiments Entrypoint API

The experiments package provides a high-level entry point for running one
environment and algorithm experiment with a consistent return shape.

This layer is intended for quick iteration, demos, and light experimentation.
It is not required when using bettermdptools algorithms directly.

Primary entry point:
- `bettermdptools.experiments.run(...)`

## Typical workflow

A complete run usually follows this pattern:

1. Choose an environment ID.
2. Choose an algorithm name.
3. Optionally provide algorithm and environment keyword arguments.
4. Optionally evaluate the learned policy.

Example:

```python
from bettermdptools.experiments import run

out = run(
    algo="vi",
    env_id="FrozenLake-v1",
    seed=0,
    env_kwargs={"is_slippery": False},
    algo_kwargs={"gamma": 0.99, "n_iters": 2000, "theta": 1e-10},
    eval_kwargs={"n_iters": 200, "render": False},
)

print(out.algo, out.env_id, out.seed)
print(out.train.keys())
print(out.eval["scores"][:5])
```

## Responsibilities

### What this layer handles

- Environment creation via `gymnasium.make`
- Obtaining a Gymnasium-style transition dictionary `P` as described in
  [Notes on wrappers and `P`](#notes-on-wrappers-and-p)
  - Applies a wrapper when a usable native tabular model is unavailable
- Dispatching to Planner algorithms (`vi`, `pi`) or tabular RL algorithms (`q_learning`, `sarsa`)
- Returning a consistent `RunResult` object
- Optional evaluation via `TestEnv.test_env` when `eval_kwargs` is provided

## Public entrypoint

### `run(...)`

```python
from bettermdptools.experiments import run
out = run(algo="q_learning", env_id="Taxi-v4")
```

#### Parameters

- `algo: str`  
  Supported names include "vi", "pi", "q_learning" (or "q"), and "sarsa".

- `env_id: str`  
  Gymnasium environment id string.

- `seed: Optional[int]`  
  Seeds global random number generators. It is also the default for the first
  model-free training reset and the first evaluation reset. Explicit seeds in
  `algo_kwargs` or `eval_kwargs` take precedence.

- `env_kwargs: Optional[Dict[str, Any]]`  
  Forwarded to `gymnasium.make`.

- `wrapper: Optional[Callable | str]`  
  Optional environment wrapper applied when a usable native tabular model is
  not exposed.

- `wrapper_kwargs: Optional[Dict[str, Any]]`  
  Forwarded to the wrapper constructor.

- `algo_kwargs: Optional[Dict[str, Any]]`  
  Forwarded to the selected algorithm call.

- `eval_kwargs: Optional[Dict[str, Any]]`  
  If nonempty, evaluates the learned policy. Evaluation does not require a
  rendering backend when `render` is omitted or false. For local or CI
  rendering, install `bettermdptools[rendering]`, which uses `pygame-ce`
  through its compatible `pygame` import namespace. Classic `pygame` is not
  supported.

> **Important:** Rendering is not supported on Google Colab. Non-rendering
> planning, training, evaluation, plotting, and experiment workflows work
> normally there.

#### Returns

`RunResult`, exported from `bettermdptools.experiments`, containing:

- `algo`
- `env_id`
- `seed`
- `train`
- `eval`
- `meta`

Common training keys:

- Planner algorithms (`vi`, `pi`)
  - `V`, `V_track`, `pi`

- Tabular RL algorithms (`q_learning`, `sarsa`)
  - `Q`, `V`, `pi`, `Q_track`, `pi_track`, `rewards`

## Notes on wrappers and `P`

Many planning and tabular RL methods require a Gymnasium-style transition
dictionary `P` and discrete state and action spaces.

- Built-in discrete models are read from `env.unwrapped.P` when both spaces are
  discrete.
- Explicit wrapper models are read from the wrapper's `env.P` property.
- Otherwise, a wrapper can be provided to adapt the environment.
- The internal registry includes Blackjack, CartPole, Acrobot, and Pendulum.

If `P` cannot be obtained, `run(...)` raises an error.

### CartPole

The registry automatically wraps `CartPole-v1` with `CartpoleWrapper`. For
example, this runs discounted value iteration and evaluates the policy with a
seeded reset sequence.

```python
import numpy as np
from bettermdptools.experiments import run

out = run(
    "vi",
    "CartPole-v1",
    seed=950000,
    algo_kwargs={"gamma": 0.99, "n_iters": 1001, "theta": 1e-6, "dtype": np.float64},
    eval_kwargs={"n_iters": 32},
)
```

The model uses 324 uniform cells in a `(3, 3, 12, 3)` grid over cart position,
cart velocity, pole angle, and angular velocity. Position and angle limits
come from the instance's physical thresholds. The velocity limits are
±3 m/s and ±1.5 rad/s. Interior edges belong to the cell on their right, and
observations beyond the grid map to the outer cells. States are numbered in
C order, with angular velocity varying fastest.

Each state-action row uses order-3 Gauss-Legendre quadrature along each of the
four axes to approximate a uniform distribution of starting points within the
cell. The model follows Gymnasium's integrator selection. The setting
`"euler"` selects Euler integration, and other values select semi-implicit
integration. The continuous successor determines physical termination before
its coordinates are converted to float32 for encoding.

Both constructors accept Gymnasium's `CartPoleEnv` and the exact Gymnasium
wrapper classes `TimeLimit`, `OrderEnforcing`, `PassiveEnvChecker`,
`RecordEpisodeStatistics`, `RecordVideo`, `RenderCollection`, and
`HumanRendering`. Recreate the model or wrapper after changing the instance's
physics or reward settings.

Pass Gymnasium options such as `sutton_barto_reward` or `max_episode_steps`
through `env_kwargs` in `run`, or through `gym_kwargs` in `EnvFactory.make`.
The model uses +1 per step in the default reward mode, including the terminal
step. In Sutton-Barto mode it uses 0 until physical termination and −1 on
termination. Model `P` records physical termination. The live environment
reports time-limit truncation separately, and can return both flags together.

#### Migrating existing CartPole code

- Use `CartpoleWrapper(env)` or omit CartPole `wrapper_kwargs` in experiments.
  The legacy arguments `position_bins`, `velocity_bins`,
  `angular_velocity_bins`, `threshold_bins`, `angular_center_resolution` and
  `angular_outer_resolution` have no equivalent in the fixed grid. Remove
  them from calls, including positional arguments.
- Use `DiscretizedCartPole(env)` for direct construction. This replaces the
  legacy bin and reward constructor arguments and per-bin model methods.
  Use `model.transform_obs(observation)` to encode a single four-coordinate
  observation and `model.P` for transitions. Size tables with `model.n_states`
  for the state count and `env.action_space.n` for the action count.
- Pass a Gymnasium CartPole environment with only the supported wrappers
  listed above. Both constructors reject transforming wrappers such as
  `TransformReward` with `TypeError`.
- Regenerate planning policies and retrain learned policies and Q tables for
  the new encoder. To keep using a legacy table, use the package version that
  generated it, such as `bettermdptools==0.11.0` for a table built with that
  release, and restore the original CartPole configuration. Tables rely on
  the original state numbering and cell membership.

## Stability notes

This entrypoint is intended to be helpful and lightweight.

The most stable contract is:

- `run(...)` returns a `RunResult`
- `RunResult.train` and `RunResult.eval` are dictionaries
- The presence of `pi` in `train` is required for evaluation

## Examples

[`../../examples/experiments_demo.ipynb`](../../examples/experiments_demo.ipynb)
