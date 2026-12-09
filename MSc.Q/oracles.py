"""Scoring functions ("oracles") and the oracle-call budget that defines the chemistry benchmark.

Why a budget object at all: in chemistry the sample-efficiency axis that matters is *oracle calls*,
not environment steps. A docking score or an assay costs seconds-to-weeks, while a fragment
attachment costs microseconds. Every number MSc.Q reports is therefore indexed by unique oracle
calls, which is also the convention in the PMO benchmark (Gao et al., 2022).

All oracles here are descriptor- or similarity-based, so they run offline with no trained property
models and no network access. The MPO objectives follow GuacaMol (Brown et al., 2019) in *form*
-- a geometric mean of modifier-transformed descriptors -- using the published target values where
those are descriptor-only. They are labelled `*_mpo` and should be described as GuacaMol-style, not
as exact reproductions of the GuacaMol suite.
"""

import os
import sys

import numpy as np
from rdkit import Chem, DataStructs
from rdkit.Chem import Crippen, Descriptors, QED, RDConfig, rdMolDescriptors

import chem

# RDKit ships the Ertl synthetic-accessibility scorer as a contrib module rather than a package.
sys.path.append(os.path.join(RDConfig.RDContribDir, 'SA_Score'))
import sascorer  # noqa: E402


# ---------------------------------------------------------------------------------------------
# Modifier functions: map a raw descriptor onto [0, 1] so objectives can be combined.
# ---------------------------------------------------------------------------------------------

def gauss(x: float, mu: float, sigma: float) -> float:
    """Peak at mu. Used when a descriptor has a target value."""
    return float(np.exp(-0.5 * ((x - mu) / sigma) ** 2))


def max_gauss(x: float, mu: float, sigma: float) -> float:
    """Gaussian below mu, flat 1.0 above. Used for "at least mu"."""
    return 1.0 if x >= mu else gauss(x, mu, sigma)


def min_gauss(x: float, mu: float, sigma: float) -> float:
    """Flat 1.0 below mu, Gaussian above. Used for "at most mu"."""
    return 1.0 if x <= mu else gauss(x, mu, sigma)


def clipped(x: float, lo: float, hi: float) -> float:
    """Linear ramp from 0 at lo to 1 at hi (or the reverse when hi < lo)."""
    if hi == lo:
        return float(x >= hi)
    return float(np.clip((x - lo) / (hi - lo), 0.0, 1.0))


def geo_mean(vals: list[float]) -> float:
    vals = np.clip(np.asarray(vals, dtype=np.float64), 1e-8, None)
    return float(np.exp(np.log(vals).mean()))


# ---------------------------------------------------------------------------------------------
# Reference molecules
# ---------------------------------------------------------------------------------------------

REFERENCES = {
    'celecoxib':    'Cc1ccc(-c2cc(C(F)(F)F)nn2-c2ccc(S(N)(=O)=O)cc2)cc1',
    'osimertinib':  'COc1cc(N(C)CCN(C)C)c(NC(=O)C=C)cc1Nc1nccc(-c2cn(C)c3ccccc23)n1',
    'fexofenadine': 'CC(C)(C(=O)O)c1ccc(C(O)CCCN2CCC(C(O)(c3ccccc3)c3ccccc3)CC2)cc1',
    'ranolazine':   'COc1ccccc1OCC(O)CN1CCN(CC(=O)Nc2c(C)cccc2C)CC1',
    'troglitazone': 'Cc1c(C)c2c(c(C)c1O)CCC(C)(COc1ccc(CC3SC(=O)NC3=O)cc1)O2',
    'albuterol':    'CC(C)(C)NCC(O)c1ccc(O)c(CO)c1',
    'thiothixene':  'CN(C)S(=O)(=O)c1ccc2sc3ccccc3c(=CCCN3CCN(C)CC3)c2c1',
    'aripiprazole': 'Clc1cccc(N2CCN(CCCCOc3ccc4c(c3)NC(=O)CC4)CC2)c1Cl',
}

_REF_FPS = {}


def ref_fp(name: str):
    if name not in _REF_FPS:
        mol = Chem.MolFromSmiles(REFERENCES[name])
        if mol is None:
            raise ValueError(f'bad reference SMILES for {name}')
        _REF_FPS[name] = chem.fingerprint(mol)
    return _REF_FPS[name]


def similarity(mol: Chem.Mol, name: str) -> float:
    return float(DataStructs.TanimotoSimilarity(chem.fingerprint(mol), ref_fp(name)))


# ---------------------------------------------------------------------------------------------
# Objectives. Each takes an RDKit mol and returns a scalar; `raw` objectives are rescaled to
# roughly [0, 1] by `NORMALIZE` so that one set of agent hyperparameters covers every task --
# this is the chemistry analogue of MR.Q's reward-scale handling, and it is applied *before* the
# agent ever sees a reward.
# ---------------------------------------------------------------------------------------------

def _qed(mol):
    return float(QED.qed(mol))


def _sa(mol):
    return float(sascorer.calculateScore(mol))


def _plogp(mol):
    """Penalized logP (Jin et al., 2018): logP - SA - ring penalty, normalized by /20 + 0.5.

    Kept because it is the most-reported single-objective molecular task, but note it is widely
    criticized as degenerate (it rewards long aliphatic chains). We include it to show the agent
    optimizes it, and do not treat a high score here as evidence of useful chemistry.
    """
    logp = Crippen.MolLogP(mol)
    sa = sascorer.calculateScore(mol)
    ring_penalty = sum(max(0, len(r) - 6) for r in mol.GetRingInfo().AtomRings())
    return float((logp - sa - ring_penalty) / 20.0 + 0.5)


def _sim_celecoxib(mol):
    return similarity(mol, 'celecoxib')


def _osimertinib_mpo(mol):
    """GuacaMol-style: stay similar to osimertinib on a coarse FP, move away on a fine one, with a
    TPSA floor and a logP ceiling."""
    sim = similarity(mol, 'osimertinib')
    return geo_mean([
        clipped(sim, 0.6, 0.85),
        1.0 - clipped(sim, 0.85, 1.0),
        max_gauss(rdMolDescriptors.CalcTPSA(mol), 100.0, 20.0),
        min_gauss(Crippen.MolLogP(mol), 1.0, 1.0),
    ])


def _fexofenadine_mpo(mol):
    return geo_mean([
        clipped(similarity(mol, 'fexofenadine'), 0.6, 0.9),
        max_gauss(rdMolDescriptors.CalcTPSA(mol), 90.0, 20.0),
        min_gauss(Crippen.MolLogP(mol), 4.0, 1.0),
    ])


def _ranolazine_mpo(mol):
    n_f = sum(a.GetSymbol() == 'F' for a in mol.GetAtoms())
    return geo_mean([
        clipped(similarity(mol, 'ranolazine'), 0.5, 0.8),
        max_gauss(Crippen.MolLogP(mol), 7.0, 1.0),
        max_gauss(rdMolDescriptors.CalcTPSA(mol), 95.0, 20.0),
        max_gauss(float(n_f), 1.0, 1.0),
    ])


def _albuterol_mpo(mol):
    return geo_mean([
        clipped(similarity(mol, 'albuterol'), 0.5, 0.85),
        gauss(rdMolDescriptors.CalcTPSA(mol), 70.0, 20.0),
        gauss(Descriptors.MolWt(mol), 240.0, 60.0),
    ])


def _druglike(mol):
    """A plain Lipinski-style window. Easy, dense, and useful as a sanity task: an agent that cannot
    solve this is broken rather than merely under-tuned."""
    return geo_mean([
        gauss(Descriptors.MolWt(mol), 350.0, 100.0),
        gauss(Crippen.MolLogP(mol), 2.5, 1.5),
        gauss(rdMolDescriptors.CalcTPSA(mol), 75.0, 35.0),
        min_gauss(float(rdMolDescriptors.CalcNumRotatableBonds(mol)), 7.0, 3.0),
        min_gauss(_sa(mol), 3.5, 1.0),
    ])


def _qed_sa(mol):
    """QED under a synthesizability constraint -- the combination a real program would optimize."""
    return geo_mean([_qed(mol), min_gauss(_sa(mol), 3.0, 1.0)])


OBJECTIVES = {
    'qed':              _qed,
    'qed_sa':           _qed_sa,
    'plogp':            _plogp,
    'druglike':         _druglike,
    'sim_celecoxib':    _sim_celecoxib,
    'osimertinib_mpo':  _osimertinib_mpo,
    'fexofenadine_mpo': _fexofenadine_mpo,
    'ranolazine_mpo':   _ranolazine_mpo,
    'albuterol_mpo':    _albuterol_mpo,
}

# Tasks used for the multi-task ("one config, many objectives") experiment.
MULTITASK_SUITE = ['qed', 'qed_sa', 'druglike', 'sim_celecoxib', 'osimertinib_mpo',
                   'fexofenadine_mpo', 'ranolazine_mpo', 'albuterol_mpo']


class Oracle:
    """A scoring function with a cache and a hard call budget.

    Caching by canonical SMILES and counting only *unique* molecules is the PMO convention: it stops
    an agent from inflating its call count by re-proposing the same molecule, and it means the budget
    measures genuinely new chemistry. `n_calls` is the x-axis of every learning curve we report.
    """

    def __init__(self, name: str, budget: int = -1):
        if name not in OBJECTIVES:
            raise ValueError(f'unknown objective {name}; choose from {sorted(OBJECTIVES)}')
        self.name = name
        self.fn = OBJECTIVES[name]
        self.budget = int(budget)
        self.cache: dict[str, float] = {}
        self.n_calls = 0          # unique molecules scored
        self.n_queries = 0        # total requests, cache hits included
        self.history: list[tuple[int, str, float]] = []  # (n_calls, smiles, score) for new molecules

    @property
    def exhausted(self) -> bool:
        return self.budget > 0 and self.n_calls >= self.budget

    def __call__(self, mol: Chem.Mol) -> float:
        self.n_queries += 1
        try:
            smi = chem.canonical(mol)
        except Exception:
            return 0.0
        if smi in self.cache:
            return self.cache[smi]
        if self.exhausted:
            # Budget spent: report 0 rather than raising, so an overrunning run degrades into a
            # no-signal run instead of crashing mid-episode.
            return 0.0
        try:
            score = float(self.fn(mol))
        except Exception:
            score = 0.0
        if not np.isfinite(score):
            score = 0.0
        self.cache[smi] = score
        self.n_calls += 1
        self.history.append((self.n_calls, smi, score))
        return score

    def top_k(self, k: int = 10) -> list[tuple[str, float]]:
        return sorted(self.cache.items(), key=lambda kv: -kv[1])[:k]

    def state_dict(self):
        return {'name': self.name, 'budget': self.budget, 'cache': self.cache,
                'n_calls': self.n_calls, 'n_queries': self.n_queries, 'history': self.history}

    def load_state_dict(self, d):
        self.name, self.budget = d['name'], d['budget']
        self.fn = OBJECTIVES[self.name]
        self.cache, self.n_calls = d['cache'], d['n_calls']
        self.n_queries, self.history = d['n_queries'], d['history']
