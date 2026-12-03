"""Fragment-addition molecular design MDP.

    state      a partially built molecule (observation: folded Morgan FP + descriptors + progress)
    action     composite (fragment, attachment site), or STOP at index 0
    transition deterministic: attach the fragment, sanitize, canonicalize
    reward     terminal-only by default -- the oracle score of the finished molecule
    terminal   STOP, the step budget, the heavy-atom budget, or no attachable site left

Three choices here are deliberate and are discussed in the phase-1 diagnostics:

1. Reaching the step/atom budget is a *termination*, not a truncation. MR.Q's buffer masks out the
   last `horizon` transitions of a truncated episode (buffer.py, `terminal`), which with 8-step
   episodes and a 5-step encoder horizon would discard most of every episode -- including the only
   transition that carries reward. Chemically the budget-limited molecule really is finished, so
   terminated=True is also the honest label.

2. Reward is terminal-only. A dense variant exists (`--reward_mode dense`) but it calls the oracle
   once per step, multiplying oracle cost by episode length; in chemistry that is a real cost, not a
   free shaping trick.

3. Invalid actions become penalized no-ops instead of being rejected, so the action space stays a
   fixed-size discrete set and MR.Q's discrete path works unmodified (phase 0).
"""

import dataclasses
from typing import Dict

import gymnasium as gym
import numpy as np
from rdkit import Chem

import chem
import oracles
import utils


@dataclasses.dataclass
class MolHyperparameters:
    n_bits: int = 1024              # folded FP width in the observation
    frag_bits: int = 128            # folded FP width in the action features
    max_sites: int = 8              # attachment sites exposed per state
    max_steps: int = 8              # fragment additions per episode
    max_heavy: int = 38             # heavy-atom budget (~ MW 520 ceiling)
    min_heavy: int = 8              # below this, STOP scores 0 (stops degenerate 1-step episodes)
    reward_mode: str = 'terminal'   # terminal | dense
    invalid_penalty: float = 0.0    # subtracted on an action that fails to build
    step_penalty: float = 0.0       # subtracted per step (pressure toward smaller molecules)
    start_smiles: str = ''          # '' = sample from START_POOL
    diversity_weight: float = 0.0   # D4: subtract w * max Tanimoto to the current top set
    diversity_top_k: int = 100
    holdout_frac: float = 0.0       # D1: fraction of the vocabulary hidden during training only

    def __post_init__(self): utils.enforce_dataclass_type(self)


# Small, chemically unremarkable seeds. Sampling the start adds state diversity without biasing the
# search toward any particular scaffold.
START_POOL = ['c1ccccc1', 'C1CCCCC1', 'c1ccncc1', 'C1CCNCC1', 'C1CCOCC1', 'CC', 'c1cc[nH]c1']


class DiversityTracker:
    """Keeps fingerprints of the best molecules seen, for the similarity penalty in D4.

    Only the top-k are kept: penalizing similarity to *everything* seen quickly penalizes all of
    chemical space, whereas penalizing similarity to the current leaders is what actually pushes the
    agent off a mode it has already exploited.
    """

    def __init__(self, top_k: int = 100):
        self.top_k = top_k
        self.entries: list[tuple[float, str, object]] = []

    def add(self, smiles: str, score: float, mol: Chem.Mol):
        if any(s == smiles for _, s, _ in self.entries):
            return
        self.entries.append((score, smiles, chem.fingerprint(mol)))
        self.entries.sort(key=lambda e: -e[0])
        del self.entries[self.top_k:]

    def max_similarity(self, mol: Chem.Mol) -> float:
        if not self.entries:
            return 0.0
        from rdkit import DataStructs
        fp = chem.fingerprint(mol)
        sims = DataStructs.BulkTanimotoSimilarity(fp, [e[2] for e in self.entries])
        return float(max(sims)) if sims else 0.0


class MolPreprocessing:
    """Exposes the fragment MDP through the same surface MR.Q's `*Preprocessing` classes use.

    Env name grammar:
        Mol-<objective>                 e.g. Mol-qed, Mol-osimertinib_mpo
        Mol-multi-<obj1>,<obj2>,...     multi-task; a task is sampled per episode and appended to
                                        the observation as a one-hot (D5)
        Mol-multi-all                   the full MULTITASK_SUITE
    """

    def __init__(self, env_name: str, seed: int = 0, eval_env: bool = False, hp: Dict = {},
                 oracle_budget: int = -1, oracle: object = None, library: object = None):
        self.hp = MolHyperparameters(**hp)
        utils.set_instance_vars(self.hp, self)

        spec = env_name.split('-', 1)[1]
        if spec.startswith('multi-'):
            names = spec[len('multi-'):]
            self.tasks = oracles.MULTITASK_SUITE if names == 'all' else names.split(',')
        else:
            self.tasks = [spec]
        self.multitask = len(self.tasks) > 1

        # One oracle per task, each with its own budget and cache. On an eval env the oracles are
        # *shared* with the training env (passed in) so evaluation does not get a free budget.
        if oracle is not None:
            self.oracles = oracle
        else:
            self.oracles = {t: oracles.Oracle(t, oracle_budget) for t in self.tasks}

        self.library = library if library is not None else chem.FragmentLibrary(
            n_bits=self.frag_bits, max_sites=self.max_sites, verbose=not eval_env)

        self.rng = np.random.default_rng(seed)
        self.eval_env = eval_env
        self.diversity = DiversityTracker(self.diversity_top_k)

        # Fragment holdout (D1). A fixed, seed-independent slice of the vocabulary is hidden from
        # the training environment and revealed at evaluation. A lookup-table action embedding has
        # no way to score a held-out fragment -- its column was never trained -- so this isolates
        # whether the feature encoder actually generalizes over chemistry or just memorizes indices.
        self.held_out = np.zeros(self.library.n_frags, dtype=bool)
        if self.holdout_frac > 0:
            n_hold = max(1, int(round(self.holdout_frac * self.library.n_frags)))
            stride = max(1, self.library.n_frags // n_hold)
            self.held_out[::stride] = True   # deterministic, spread across the vocabulary
        self.hide_held_out = (self.holdout_frac > 0) and not eval_env

        # MR.Q-compatible attributes.
        self.offline = False
        self.pixel_obs = False
        self.history = 1
        self.max_ep_timesteps = self.max_steps + 1
        self.obs_dim = (self.n_bits + chem.N_DESCRIPTORS + 4
                        + (len(self.tasks) if self.multitask else 0))
        self.obs_shape = (self.obs_dim,)
        self.action_space = gym.spaces.Discrete(self.library.n_actions)

        # MSc.Q extensions consumed by the agent.
        self.structured_actions = True
        self.action_features = self.library.action_features
        self.action_feature_dim = self.library.feature_dim
        # Observation dimensions the agent's auxiliary head predicts (D2): the descriptor block.
        self.aux_indices = np.arange(self.n_bits, self.n_bits + chem.N_DESCRIPTORS)

        # Episode state. `smiles` is kept in step with `mol` so the canonical form is computed
        # once per transition rather than once per use.
        self.mol = None
        self.smiles = ''
        self.sites: list[int] = []
        self.t = 0
        self.task_idx = 0
        self.last_score = 0.0
        self.n_invalid = 0
        self.episode_molecules: list[str] = []

        # Fragment assembly tree. Molecules here are always built by single bonds from a seed, so
        # the fragments form a tree: `frag_parent[k]` is the fragment index owning the atom that
        # fragment k attached to (-1 = the seed), and `atom_owner[i]` is the fragment owning atom i.
        # The number of leaf fragments is exactly |parents(s)| in the construction DAG, which the
        # GFlowNet baseline needs for an exact backward policy rather than a hand-waved one.
        self.frag_parent: list[int] = []
        self.atom_owner: list[int] = []

    # -- oracle plumbing -----------------------------------------------------------------------

    @property
    def oracle(self) -> oracles.Oracle:
        return self.oracles[self.tasks[self.task_idx]]

    @property
    def n_oracle_calls(self) -> int:
        return sum(o.n_calls for o in self.oracles.values())

    @property
    def oracle_exhausted(self) -> bool:
        return all(o.exhausted for o in self.oracles.values())

    # -- observation ---------------------------------------------------------------------------

    def _obs(self) -> np.ndarray:
        fp, desc = chem.cached_features(self.mol, self.smiles, self.n_bits)
        parts = [
            fp,
            desc,
            np.array([
                self.t / self.max_steps,
                len(self.sites) / self.max_sites,
                max(0.0, (self.max_heavy - self.mol.GetNumHeavyAtoms()) / self.max_heavy),
                float(self.mol.GetNumHeavyAtoms() >= self.min_heavy),
            ], dtype=np.float32),
        ]
        if self.multitask:
            onehot = np.zeros(len(self.tasks), dtype=np.float32)
            onehot[self.task_idx] = 1.0
            parts.append(onehot)
        return np.concatenate(parts).astype(np.float32)

    def action_mask(self) -> np.ndarray:
        """Validity mask for the *current* state, used by the masked policy in phase 2."""
        allow_stop = self.mol.GetNumHeavyAtoms() >= self.min_heavy
        mask = self.library.valid_mask(self.mol, self.sites, self.max_heavy, allow_stop)
        if self.hide_held_out:
            mask[1:].reshape(self.library.n_frags, self.max_sites)[self.held_out] = False
        return mask

    def n_parents(self) -> int:
        """|parents(s)| in the construction DAG: the number of removable leaf fragments.

        Exact, because fragment assembly here is a tree (every attachment is one new bond to one
        new fragment, and fragments are never fused to each other). Used by the GFlowNet baseline's
        backward policy P_B(s' -> s) = 1/|parents(s')|; without this the trajectory-balance
        objective would be optimizing a different distribution than the one it claims to.
        """
        if not self.frag_parent:
            return 1  # The seed state has one (empty) parent by convention.
        has_child = set(p for p in self.frag_parent if p >= 0)
        return max(1, sum(1 for k in range(len(self.frag_parent)) if k not in has_child))

    # -- episode -------------------------------------------------------------------------------

    def reset(self):
        start = self.start_smiles or START_POOL[int(self.rng.integers(len(START_POOL)))]
        self.mol = Chem.MolFromSmiles(start)
        if self.mol is None:
            raise ValueError(f'bad start SMILES {start!r}')
        self.smiles = chem.canonical(self.mol)
        self.sites = chem.attachable_sites(self.mol, self.max_sites)
        self.t = 0
        self.n_invalid = 0
        self.episode_molecules = []
        self.frag_parent = []
        self.atom_owner = [-1] * self.mol.GetNumAtoms()
        if self.multitask:
            self.task_idx = int(self.rng.integers(len(self.tasks)))
        self.last_score = 0.0
        return self._obs(), {'smiles': self.smiles, 'task': self.tasks[self.task_idx]}

    def _score(self, mol: Chem.Mol, smi: str) -> float:
        """Oracle score with the optional diversity penalty folded in (D4)."""
        if mol.GetNumHeavyAtoms() < self.min_heavy:
            return 0.0
        score = self.oracle(mol)
        if not self.eval_env:
            self.diversity.add(smi, score, mol)
        if self.diversity_weight > 0:
            score -= self.diversity_weight * self.diversity.max_similarity(mol)
        return score

    def step(self, action: int):
        action = int(action)
        self.t += 1
        reward = -self.step_penalty
        terminated = False
        info = {}

        if action == 0 and self.mol.GetNumHeavyAtoms() >= self.min_heavy:
            terminated = True
        else:
            new_mol = self.library.apply(self.mol, action, self.sites)
            if new_mol is None:
                # Invalid or masked-out action: penalized no-op. The state is unchanged, so the
                # agent can recover within the same episode.
                self.n_invalid += 1
                reward -= self.invalid_penalty
            else:
                prev_score = self.last_score
                # Record the new fragment's place in the assembly tree before the atom list grows.
                site_atom = self.sites[self.library.decode(action)[1]]
                self.frag_parent.append(self.atom_owner[site_atom])
                new_frag = len(self.frag_parent) - 1
                self.atom_owner += [new_frag] * (new_mol.GetNumAtoms() - self.mol.GetNumAtoms())
                self.mol = new_mol
                self.smiles = chem.canonical(self.mol)
                self.sites = chem.attachable_sites(self.mol, self.max_sites)
                self.episode_molecules.append(self.smiles)
                if self.reward_mode == 'dense':
                    self.last_score = self._score(self.mol, self.smiles)
                    reward += self.last_score - prev_score
                # Nothing left to attach, or the atom budget is spent: the molecule is finished.
                if not self.sites or self.mol.GetNumHeavyAtoms() >= self.max_heavy:
                    terminated = True

        if self.t >= self.max_steps:
            # Budget reached. Terminated, not truncated -- see the module docstring.
            terminated = True

        if terminated and self.reward_mode != 'dense':
            reward += self._score(self.mol, self.smiles)

        smi = self.smiles
        info.update(smiles=smi, task=self.tasks[self.task_idx], n_invalid=self.n_invalid,
                    oracle_calls=self.n_oracle_calls)
        if terminated:
            info['final_smiles'] = smi
            info['final_score'] = self.oracle.cache.get(smi, 0.0)
        return self._obs(), float(reward), terminated, False, info
