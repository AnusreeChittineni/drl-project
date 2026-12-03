"""Single-step-expansion retrosynthesis MDP, used for the multi-task ("one config") experiment.

    state      a frontier of molecules still to be made
    action     composite (retro template, frontier slot)
    transition apply the template to that molecule, replacing it with its precursors
    reward     +1 when every frontier molecule is purchasable, minus a per-step cost
    terminal   all purchasable (success), depth budget spent, or the frontier overflows

This environment exists mainly because it is the one place where MR.Q's termination head carries
real information: "is this branch finished" is exactly what the `done` prediction learns, and unlike
the molecular-design env the termination is not agent-chosen. It also closes a loop with
`mol_env`: the purchasable set is the same fragment vocabulary the forward environment assembles
from, so the two tasks share building blocks.

The template library is small and hand-written. Validated at import: a template that fails to parse,
or that never fires on the test molecules, is dropped with a warning rather than silently kept.
"""

import dataclasses
from typing import Dict

import gymnasium as gym
import numpy as np
from rdkit import Chem
from rdkit.Chem import rdChemReactions

import chem
import utils

# Retro templates, written product >> precursors. Chosen for coverage of the bonds that dominate
# medicinal-chemistry routes (amide, ester, ether, biaryl, C-N) rather than for breadth.
RETRO_TEMPLATES = [
    ('amide',          '[C:1](=[O:2])[NX3;H1,H2:3]>>[C:1](=[O:2])[OH].[N:3]'),
    ('amide_tert',     '[C:1](=[O:2])[NX3;H0:3]>>[C:1](=[O:2])[OH].[N:3]'),
    ('ester',          '[C:1](=[O:2])[O;H0:3][C:4]>>[C:1](=[O:2])[OH].[O:3][C:4]'),
    ('sulfonamide',    '[S:1](=[O:2])(=[O:3])[NX3:4]>>[S:1](=[O:2])(=[O:3])[Cl].[N:4]'),
    ('urea',           '[NX3:1][C:2](=[O:3])[NX3:4]>>[N:1].[N:4][C:2](=[O:3])[Cl]'),
    ('suzuki',         '[c:1]-[c:2]>>[c:1][Br].[c:2][B](-[OH])-[OH]'),
    ('buchwald',       '[c:1][NX3:2]>>[c:1][Br].[N:2]'),
    ('ether_aryl',     '[c:1][O:2][CX4:3]>>[c:1][OH:2].[C:3][Br]'),
    ('ether_alkyl',    '[CX4:1][O:2][CX4:3]>>[C:1][OH:2].[C:3][Br]'),
    ('red_amination',  '[CX4;H1,H2:1][NX3;H1,H2:2]>>[C:1]=[O].[N:2]'),
    ('sn_ar',          '[c:1][S:2][C:3]>>[c:1][F].[S:2][C:3]'),
    ('nitro_red',      '[c:1][NX3;H2:2]>>[c:1][N+](=[O])[O-]'),
]

# Molecules used to check that each template actually fires.
_TEMPLATE_TEST_SMILES = [
    'CC(=O)Nc1ccccc1', 'CC(=O)N(C)C', 'CC(=O)OCC', 'CS(=O)(=O)NC', 'CNC(=O)NC',
    'c1ccc(-c2ccccc2)cc1', 'Nc1ccccc1', 'COc1ccccc1', 'CCOCC', 'CNCC', 'CSc1ccccc1',
]


@dataclasses.dataclass
class RetroHyperparameters:
    n_bits: int = 1024
    max_frontier: int = 6        # frontier slots exposed as actions
    max_depth: int = 6           # template applications per episode
    purchasable_heavy: int = 10  # anything this small counts as a building block (verified: all
                                 # TARGET_POOL targets are solvable in 1-3 steps at this threshold)
    step_cost: float = 0.02
    success_reward: float = 1.0
    overflow_penalty: float = 0.0
    targets: tuple = ()          # '' -> sample from TARGET_POOL

    def __post_init__(self): utils.enforce_dataclass_type(self)


# Targets assembled from the same bond types the templates break, so a route exists in principle.
TARGET_POOL = [
    'CC(=O)Nc1ccc(-c2ccccc2)cc1',
    'COc1ccc(C(=O)NCc2ccccc2)cc1',
    'CS(=O)(=O)Nc1ccc(OC)cc1',
    'CCOC(=O)c1ccc(Nc2ccccc2)cc1',
    'Cc1ccc(C(=O)NC2CCN(C)CC2)cc1',
    'Nc1ccc(-c2ccc(C(=O)NC)cc2)cc1',
    'COc1ccc(CNc2ccccc2)cc1',
    'CC(=O)N(C)c1ccc(SC)cc1',
    'O=C(NCc1ccccc1)c1ccc(OCc2ccccc2)cc1',
    'CNC(=O)Nc1ccc(-c2ccncc2)cc1',
]


def _compile_templates(verbose: bool = True):
    out = []
    for name, smarts in RETRO_TEMPLATES:
        try:
            rxn = rdChemReactions.ReactionFromSmarts(smarts)
            rxn.Initialize()
        except Exception:
            if verbose:
                print(f'[retro_env] dropped unparseable template {name}')
            continue
        fired = False
        for smi in _TEMPLATE_TEST_SMILES:
            m = Chem.MolFromSmiles(smi)
            if m is None:
                continue
            try:
                if rxn.RunReactants((m,)):
                    fired = True
                    break
            except Exception:
                pass
        if not fired:
            if verbose:
                print(f'[retro_env] dropped never-firing template {name}')
            continue
        out.append((name, rxn))
    if not out:
        raise ValueError('retro_env: no usable templates')
    return out


class RetroPreprocessing:
    """Env name: `Retro-default`, or `Retro-<smiles>` for a single fixed target."""

    def __init__(self, env_name: str, seed: int = 0, eval_env: bool = False, hp: Dict = {},
                 oracle_budget: int = -1, oracle: object = None, library: object = None):
        self.hp = RetroHyperparameters(**hp)
        utils.set_instance_vars(self.hp, self)

        spec = env_name.split('-', 1)[1]
        if spec in ('default', 'all', ''):
            self.target_pool = list(TARGET_POOL)
        else:
            self.target_pool = [spec]
        bad = [s for s in self.target_pool if Chem.MolFromSmiles(s) is None]
        if bad:
            raise ValueError(f'retro_env: bad target SMILES {bad}')

        self.templates = _compile_templates(verbose=not eval_env)
        self.n_templates = len(self.templates)

        # Building blocks: the forward environment's fragments (dummy stripped) plus anything small.
        lib = library if library is not None else chem.FragmentLibrary(verbose=False)
        self.purchasable = {chem.canonical(f) for f in lib.frags}
        self.purchasable |= {'Br', 'Cl', 'O', 'OB(O)O'}

        self.rng = np.random.default_rng(seed)
        self.eval_env = eval_env

        self.offline = False
        self.pixel_obs = False
        self.history = 1
        self.max_ep_timesteps = self.max_depth + 1
        self.obs_dim = self.n_bits + chem.N_DESCRIPTORS + 6
        self.obs_shape = (self.obs_dim,)
        self.n_actions = self.n_templates * self.max_frontier
        self.action_space = gym.spaces.Discrete(self.n_actions)

        self.structured_actions = True
        self.action_features = self._build_features()
        self.action_feature_dim = self.action_features.shape[1]
        self.aux_indices = np.arange(self.n_bits, self.n_bits + chem.N_DESCRIPTORS)

        # Episode state.
        self.frontier: list[Chem.Mol] = []
        self.depth = 0
        self.n_invalid = 0
        # So `main.py` can log the same fields for every environment.
        self.oracles = {}
        # Template application is cheap here, but every task in the suite needs the *same* stopping
        # criterion or the single-configuration comparison is not like-for-like. A successful
        # expansion is this task's unit of expense -- in a real planner it is the single-step
        # retrosynthesis model call, which is the expensive part.
        self.budget = int(oracle_budget)
        self.n_expansions = 0

    @property
    def n_oracle_calls(self) -> int:
        return self.n_expansions

    @property
    def oracle_exhausted(self) -> bool:
        return self.budget > 0 and self.n_expansions >= self.budget

    def _build_features(self) -> np.ndarray:
        """Template identity enters through a one-hot plus coarse template statistics; a feature
        encoder over this table generalizes across slots, which is the point of phase 2."""
        dim = self.n_templates + 3 + self.max_frontier
        feats = np.zeros((self.n_actions, dim), dtype=np.float32)
        for t, (_, rxn) in enumerate(self.templates):
            stats = [rxn.GetNumProductTemplates() / 3.0,
                     rxn.GetNumReactantTemplates() / 2.0,
                     1.0]
            for s in range(self.max_frontier):
                a = t * self.max_frontier + s
                feats[a, t] = 1.0
                feats[a, self.n_templates:self.n_templates + 3] = stats
                feats[a, self.n_templates + 3 + s] = 1.0
        return feats

    def decode(self, action: int) -> tuple[int, int]:
        return action // self.max_frontier, action % self.max_frontier

    def _is_purchasable(self, mol: Chem.Mol) -> bool:
        return (mol.GetNumHeavyAtoms() <= self.purchasable_heavy
                or chem.canonical(mol) in self.purchasable)

    def _open_slots(self) -> list[int]:
        return [i for i, m in enumerate(self.frontier) if not self._is_purchasable(m)]

    def action_mask(self) -> np.ndarray:
        """Slots holding a not-yet-purchasable molecule are open; template validity is not checked
        here (that would mean running every template on every slot each step)."""
        mask = np.zeros(self.n_actions, dtype=bool)
        open_slots = self._open_slots()
        grid = mask.reshape(self.n_templates, self.max_frontier)
        for s in open_slots:
            grid[:, s] = True
        if not open_slots:
            mask[0] = True  # Terminal state: keep at least one legal action so sampling is defined.
        return mask

    def _obs(self) -> np.ndarray:
        open_slots = self._open_slots()
        # The hardest remaining molecule drives the decision, so it gets the descriptor block.
        focus = max((self.frontier[i] for i in open_slots),
                    key=lambda m: m.GetNumHeavyAtoms(), default=None)
        fp = np.zeros(self.n_bits, dtype=np.float32)
        for m in self.frontier:  # Frontier is a set: sum of member FPs is the natural encoding.
            fp += chem.morgan_bits(m, self.n_bits)
        fp = np.clip(fp, 0.0, 1.0)
        desc = chem.descriptor_block(focus) if focus is not None else np.zeros(chem.N_DESCRIPTORS,
                                                                              dtype=np.float32)
        extra = np.array([
            self.depth / self.max_depth,
            len(self.frontier) / self.max_frontier,
            len(open_slots) / self.max_frontier,
            (focus.GetNumHeavyAtoms() / 40.0) if focus is not None else 0.0,
            float(len(open_slots) == 0),
            len(self.frontier) / max(1, self.max_frontier),
        ], dtype=np.float32)
        return np.concatenate([fp, desc, extra]).astype(np.float32)

    def reset(self):
        target = self.target_pool[int(self.rng.integers(len(self.target_pool)))]
        self.frontier = [Chem.MolFromSmiles(target)]
        self.depth = 0
        self.n_invalid = 0
        return self._obs(), {'target': target}

    def step(self, action: int):
        action = int(action)
        self.depth += 1
        t, slot = self.decode(action)
        reward = -self.step_cost
        terminated = False
        info = {}

        if slot < len(self.frontier) and not self._is_purchasable(self.frontier[slot]):
            precursors = self._expand(t, self.frontier[slot])
            self.n_expansions += 1
            if precursors is None:
                self.n_invalid += 1
            else:
                rest = self.frontier[:slot] + self.frontier[slot + 1:]
                new_frontier = rest + precursors
                if len(new_frontier) > self.max_frontier:
                    reward -= self.overflow_penalty
                    terminated = True
                else:
                    self.frontier = new_frontier
        else:
            self.n_invalid += 1

        solved = not self._open_slots()
        if solved:
            reward += self.success_reward
            terminated = True
        if self.depth >= self.max_depth:
            terminated = True

        info.update(n_invalid=self.n_invalid, frontier=[chem.canonical(m) for m in self.frontier],
                    solved=bool(solved), depth=self.depth, oracle_calls=self.n_expansions)
        if terminated:
            info['final_score'] = float(solved)
        return self._obs(), float(reward), terminated, False, info

    def _expand(self, t: int, mol: Chem.Mol) -> list[Chem.Mol] | None:
        """Run one retro template; return sanitized precursors, or None if it does not apply."""
        _, rxn = self.templates[t]
        try:
            outcomes = rxn.RunReactants((mol,))
        except Exception:
            return None
        for outcome in outcomes:
            mols = []
            ok = True
            for m in outcome:
                try:
                    Chem.SanitizeMol(m)
                    m2 = Chem.MolFromSmiles(Chem.MolToSmiles(m))
                    if m2 is None:
                        ok = False
                        break
                    mols.append(m2)
                except Exception:
                    ok = False
                    break
            if ok and mols:
                return mols
        return None
