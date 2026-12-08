"""Reaction-condition optimization MDP: the continuous-action member of the task suite.

    state      the substrate's descriptors plus the outcome of the experiments run so far
    action     continuous conditions in [-1, 1]^5 (temperature, time, catalyst loading,
               equivalents of base, solvent polarity)
    transition run the experiment; the campaign advances by one
    reward     the observed yield (dense -- every experiment returns a number)
    terminal   the campaign's experiment budget is spent

Two reasons this task is in the suite:

1. It is the continuous-action, dense-reward, *contextual* corner of the space, so running it
   alongside `Mol-*` (discrete, terminal-reward) and `Retro-*` (discrete, structured) is what makes
   "one hyperparameter set across chemistry tasks" a claim with content rather than a slogan.

2. The substrate is resampled each episode, so a policy cannot memorize one optimum: it has to map
   substrate descriptors to conditions. That is the actual industrial problem.

The response surface is SYNTHETIC. It is built from Arrhenius-style kinetics with a competing
decomposition pathway and a substrate-dependent optimum, which reproduces the qualitative shape of
real condition landscapes (a yield ridge, a hot side where product decomposes, diminishing returns
in loading). It is not fitted to experimental data and no result from this environment should be
read as a claim about real chemistry.
"""

import dataclasses
from typing import Dict

import gymnasium as gym
import numpy as np

import utils

ACTION_NAMES = ['temperature', 'time', 'catalyst_loading', 'base_equivalents', 'solvent_polarity']
# Physical ranges the normalized action maps onto, for logging and interpretability.
ACTION_RANGES = [(20.0, 160.0), (0.25, 24.0), (0.1, 10.0), (0.5, 4.0), (0.0, 1.0)]


@dataclasses.dataclass
class CondHyperparameters:
    n_experiments: int = 6        # experiments per campaign (episode length)
    n_substrate_feats: int = 6    # latent substrate descriptors shown to the agent
    noise: float = 0.02           # measurement noise on the observed yield
    reward_mode: str = 'dense'    # dense (yield each experiment) | terminal (best yield)
    observe_history: int = 2      # how many past (action, yield) pairs enter the observation

    def __post_init__(self): utils.enforce_dataclass_type(self)


class CondPreprocessing:
    """Env name: `Cond-default`."""

    def __init__(self, env_name: str, seed: int = 0, eval_env: bool = False, hp: Dict = {},
                 oracle_budget: int = -1, oracle: object = None, library: object = None):
        self.hp = CondHyperparameters(**hp)
        utils.set_instance_vars(self.hp, self)

        self.rng = np.random.default_rng(seed)
        self.eval_env = eval_env
        self.budget = int(oracle_budget)
        self.n_calls = 0  # Every experiment is an oracle call: this task has no cheap simulator.

        self.offline = False
        self.pixel_obs = False
        self.history = 1
        self.max_ep_timesteps = self.n_experiments
        self.action_dim = len(ACTION_NAMES)
        self.obs_dim = (self.n_substrate_feats
                        + self.observe_history * (self.action_dim + 1)
                        + 3)
        self.obs_shape = (self.obs_dim,)
        self.action_space = gym.spaces.Box(low=-np.ones(self.action_dim, dtype=np.float32),
                                           high=np.ones(self.action_dim, dtype=np.float32),
                                           dtype=np.float32)

        # Continuous actions: there is no composite action table, so the agent uses MR.Q's
        # continuous path unchanged and `structured_actions` is False.
        self.structured_actions = False
        self.action_features = None
        self.action_feature_dim = 0
        # D2 auxiliary target: the substrate descriptors. Predicting the substrate from zs is the
        # condition-optimization analogue of predicting molecular descriptors.
        self.aux_indices = np.arange(self.n_substrate_feats)
        self.oracles = {}

        self.substrate = np.zeros(self.n_substrate_feats, dtype=np.float32)
        self.t = 0
        self.best = 0.0
        self.recent: list[np.ndarray] = []

    @property
    def n_oracle_calls(self) -> int:
        return self.n_calls

    @property
    def oracle_exhausted(self) -> bool:
        return self.budget >= 0 and self.n_calls >= self.budget

    def action_mask(self) -> np.ndarray | None:
        return None  # Continuous: nothing to mask.

    # -- the synthetic response surface ---------------------------------------------------------

    def _yield_of(self, a: np.ndarray) -> float:
        """Observed yield in [0, 1] for normalized conditions `a` on the current substrate.

        Structure: an Arrhenius-like conversion term that rises with temperature and time, a
        competing decomposition term that rises faster at high temperature, saturating returns in
        catalyst loading, a substrate-dependent optimal base loading and solvent polarity, and a
        mild interaction between loading and polarity. All coefficients are substrate-dependent, so
        the optimum moves with the substrate.
        """
        s = self.substrate
        temp, time, cat, base, solv = np.clip(a, -1.0, 1.0)

        # Substrate-dependent activation barrier and sensitivity.
        barrier = 0.35 + 0.45 * s[0]                      # higher -> needs more heat
        lability = 0.25 + 0.5 * s[1]                      # higher -> decomposes sooner
        opt_base = np.tanh(1.5 * s[2])                     # optimal base equivalents
        opt_solv = np.tanh(1.5 * s[3])                     # optimal solvent polarity
        cat_eff = 0.5 + 0.5 * s[4]                         # catalyst responsiveness

        drive = (temp - (2 * barrier - 1)) * 2.0
        conversion = 1.0 / (1.0 + np.exp(-drive - 0.8 * time))
        decomposition = 1.0 / (1.0 + np.exp(-(temp - (1.0 - lability)) * 4.0 - 0.5 * time))
        loading = cat_eff * (1.0 - np.exp(-2.5 * (cat + 1.0) / 2.0))
        base_term = np.exp(-2.0 * (base - opt_base) ** 2)
        solv_term = np.exp(-2.0 * (solv - opt_solv) ** 2)
        interaction = 1.0 + 0.15 * loading * solv_term

        y = conversion * (1.0 - 0.85 * decomposition) * (0.35 + 0.65 * loading) \
            * base_term * solv_term * interaction
        y = float(np.clip(y * (0.8 + 0.2 * s[5]), 0.0, 1.0))
        if self.noise > 0:
            y = float(np.clip(y + self.rng.normal(0.0, self.noise), 0.0, 1.0))
        return y

    # -- episode -------------------------------------------------------------------------------

    def _obs(self) -> np.ndarray:
        hist = np.zeros(self.observe_history * (self.action_dim + 1), dtype=np.float32)
        for i, rec in enumerate(self.recent[-self.observe_history:][::-1]):
            hist[i * (self.action_dim + 1):(i + 1) * (self.action_dim + 1)] = rec
        extra = np.array([self.t / self.n_experiments, self.best,
                          float(len(self.recent) > 0)], dtype=np.float32)
        return np.concatenate([self.substrate, hist, extra]).astype(np.float32)

    def reset(self):
        self.substrate = self.rng.uniform(-1.0, 1.0, self.n_substrate_feats).astype(np.float32)
        self.t = 0
        self.best = 0.0
        self.recent = []
        return self._obs(), {'substrate': self.substrate.tolist()}

    def step(self, action):
        a = np.clip(np.asarray(action, dtype=np.float32).reshape(-1)[:self.action_dim], -1.0, 1.0)
        self.t += 1
        if self.oracle_exhausted:
            y = 0.0
        else:
            y = self._yield_of(a)
            self.n_calls += 1
        self.recent.append(np.concatenate([a, [y]]).astype(np.float32))
        prev_best = self.best
        self.best = max(self.best, y)

        terminated = self.t >= self.n_experiments
        if self.reward_mode == 'dense':
            reward = y
        else:
            # Terminal-only: credit the improvement in the campaign's best yield.
            reward = (self.best - prev_best) if terminated else 0.0
            if terminated:
                reward = self.best

        info = {'yield': y, 'best_yield': self.best, 'oracle_calls': self.n_calls,
                'conditions': {n: float(lo + (hi - lo) * (v + 1) / 2)
                               for n, (lo, hi), v in zip(ACTION_NAMES, ACTION_RANGES, a)}}
        if terminated:
            info['final_score'] = self.best
        return self._obs(), float(reward), terminated, False, info
