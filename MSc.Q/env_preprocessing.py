"""Environment dispatch, mirroring MR.Q's `env_preprocessing.Env`.

MR.Q resolves a benchmark from the env-name prefix via `globals()[f'{prefix}Preprocessing']`. MSc.Q
keeps that exactly, and adds three prefixes:

    Mol-<objective>        fragment-addition molecular design      (discrete, terminal reward)
    Retro-default          retrosynthetic expansion                (discrete, sparse success)
    Cond-default           reaction-condition optimization         (continuous, dense reward)

The Gym prefix is kept so the same code path can be sanity-checked against a known benchmark.

Beyond MR.Q's surface, `Env` also exposes `action_features`, `action_mask()` and
`structured_actions`, which are what the phase-2 action encoder and masked policy consume.
"""

from typing import Dict

import gymnasium as gym
import numpy as np

from cond_env import CondPreprocessing  # noqa: F401  (resolved by name)
from mol_env import MolPreprocessing  # noqa: F401
from retro_env import RetroPreprocessing  # noqa: F401


class GymPreprocessing:
    """Unchanged from MR.Q; present so MSc.Q can be validated on a standard benchmark."""

    def __init__(self, env_name: str, seed: int = 0, eval_env: bool = False, hp: Dict = {},
                 oracle_budget: int = -1, oracle: object = None, library: object = None):
        self.env = gym.make(env_name.replace('Gym-', ''))
        self.env.reset(seed=seed)
        self.offline = False
        self.pixel_obs = False
        self.obs_shape = self.env.observation_space.shape
        self.history = 1
        self.max_ep_timesteps = self.env.spec.max_episode_steps
        self.action_space = self.env.action_space
        self.structured_actions = False
        self.action_features = None
        self.action_feature_dim = 0
        self.aux_indices = np.zeros(0, dtype=int)
        self.oracles = {}
        self.n_oracle_calls = 0
        self.oracle_exhausted = False

    def action_mask(self):
        return None

    def step(self, action):
        return self.env.step(action)

    def reset(self):
        return self.env.reset()


class Env:
    """Thin wrapper: unifies attributes, tracks episode statistics, forwards the MSc.Q extensions."""

    def __init__(self, env_name: str, seed: int = 0, eval_env: bool = False, remove_info: bool = False,
                 hp: Dict = {}, oracle_budget: int = -1, oracle: object = None, library: object = None):
        env_type = env_name.split('-', 1)[0]
        cls = globals().get(f'{env_type}Preprocessing')
        if cls is None:
            raise ValueError(f'unknown env prefix {env_type!r} in {env_name!r}; '
                             f'expected one of Mol, Retro, Cond, Gym')
        self.env = cls(env_name, seed, eval_env, hp=hp, oracle_budget=oracle_budget,
                       oracle=oracle, library=library)

        for k in ['offline', 'pixel_obs', 'obs_shape', 'history', 'max_ep_timesteps',
                  'action_space', 'structured_actions', 'action_features', 'action_feature_dim',
                  'aux_indices']:
            self.__dict__[k] = self.env.__dict__[k]

        self.env_name = env_name
        self.seed = seed
        self.eval_env = eval_env

        self.action_space.seed(seed)
        self.discrete = self.action_space.__class__.__name__ == 'Discrete'
        self.action_dim = self.action_space.n if self.discrete else self.action_space.shape[0]
        self.max_action = 1 if self.discrete else float(self.action_space.high[0])

        self.remove_info = remove_info
        self.ep_total_reward = 0.0
        self.ep_timesteps = 0
        self.ep_num = 1
        self.last_info: dict = {}

    # -- MSc.Q extensions ----------------------------------------------------------------------

    def action_mask(self):
        return self.env.action_mask()

    def n_parents(self) -> int:
        """|parents(s)| for the GFlowNet baseline; 1 when the env's construction order is unique."""
        fn = getattr(self.env, 'n_parents', None)
        return fn() if fn is not None else 1

    @property
    def n_oracle_calls(self) -> int:
        return self.env.n_oracle_calls

    @property
    def oracle_exhausted(self) -> bool:
        return self.env.oracle_exhausted

    @property
    def oracles(self) -> dict:
        return self.env.oracles

    # -- MR.Q surface --------------------------------------------------------------------------

    def reset(self):
        self.ep_total_reward = 0.0
        self.ep_timesteps = 0
        self.ep_num += 1
        state, info = self.env.reset()
        self.last_info = info
        return state if self.remove_info else (state, info)

    def step(self, action):
        next_state, reward, terminated, truncated, info = self.env.step(action)
        self.ep_total_reward += reward
        self.ep_timesteps += 1
        self.last_info = info
        if self.remove_info:
            return next_state, reward, terminated, truncated
        return next_state, reward, terminated, truncated, info

    def sample_action(self, mask: np.ndarray | None = None):
        """Uniform random action, restricted to valid actions when a mask is given.

        Used for the warmup phase. Masked sampling matters here: with ~800 composite actions and
        only a few valid sites, unmasked random warmup would spend most of its transitions on
        penalized no-ops and the buffer would teach the agent almost nothing about chemistry.
        """
        if mask is None or not self.discrete:
            return self.action_space.sample()
        valid = np.flatnonzero(mask)
        if valid.size == 0:
            return self.action_space.sample()
        return int(np.random.choice(valid))
