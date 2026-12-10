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
from rdkit.Chem import (Crippen, Descriptors, QED, RDConfig, rdFingerprintGenerator,
                        rdMolDescriptors)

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


GEO_EPS = 1e-10


def geo_mean(vals: list[float]) -> float:
    """Geometric mean, with a floor so a single zero term cannot produce log(0).

    The floor is a numerical guard, never a score. A term that is *exactly* zero pins the result
    at `GEO_EPS ** (1/n)` for every molecule that fails that term, which looks like a converged
    score with zero variance but is a dead objective: the agent gets no gradient from the other
    terms. That is precisely what an earlier version of the MPO tasks did -- their similarity
    ramps started at 0.5-0.6, which a fragment builder never reaches, so all four tasks reported
    their floor (0.01 for four terms, 0.00215 for three) across every config and seed. Keep the
    terms strictly positive over the reachable range and the floor is never touched;
    `assert_live_objectives` in this module checks that it is not.
    """
    vals = np.clip(np.asarray(vals, dtype=np.float64), GEO_EPS, None)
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

# The GuacaMol MPO tasks define their similarity terms against *different* fingerprint families,
# and that is load-bearing rather than incidental: "keep the coarse resemblance but lose the fine
# detail" is only expressible when the two terms disagree about what similarity means. Reading one
# fingerprint twice collapses such a pair into a self-contradiction.
_FP_FACTORIES = {
    'ECFP4': lambda: rdFingerprintGenerator.GetMorganGenerator(radius=2),
    'ECFP6': lambda: rdFingerprintGenerator.GetMorganGenerator(radius=3),
    'FCFP4': lambda: rdFingerprintGenerator.GetMorganGenerator(
        radius=2,
        atomInvariantsGenerator=rdFingerprintGenerator.GetMorganFeatureAtomInvGen()),
    'AP':    lambda: rdFingerprintGenerator.GetAtomPairGenerator(),
}
_FP_GENS = {}


def fp_gen(fp_type: str):
    if fp_type not in _FP_GENS:
        if fp_type not in _FP_FACTORIES:
            raise ValueError(f'unknown fingerprint {fp_type}; '
                             f'choose from {sorted(_FP_FACTORIES)}')
        _FP_GENS[fp_type] = _FP_FACTORIES[fp_type]()
    return _FP_GENS[fp_type]


def ref_fp(name: str, fp_type: str | None = None):
    key = (name, fp_type)
    if key not in _REF_FPS:
        mol = Chem.MolFromSmiles(REFERENCES[name])
        if mol is None:
            raise ValueError(f'bad reference SMILES for {name}')
        _REF_FPS[key] = (chem.fingerprint(mol) if fp_type is None
                         else fp_gen(fp_type).GetFingerprint(mol))
    return _REF_FPS[key]


def similarity(mol: Chem.Mol, name: str, fp_type: str | None = None) -> float:
    """Tanimoto similarity to a reference drug.

    `fp_type=None` keeps the project-wide Morgan fingerprint from `chem`, which is what the plain
    `sim_celecoxib` task scores against. Leaving that path untouched matters: it is the one
    similarity objective whose completed runs stay comparable across this change.
    """
    this = chem.fingerprint(mol) if fp_type is None else fp_gen(fp_type).GetFingerprint(mol)
    return float(DataStructs.TanimotoSimilarity(this, ref_fp(name, fp_type)))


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


# Every similarity ramp below starts at 0.0, matching GuacaMol's ClippedScoreModifier (whose
# lower_x defaults to 0). The earlier versions started at 0.5-0.6, which reads as "only award
# credit once you are already drug-similar" -- but Tanimoto to a real drug from an eight-fragment
# assembly sits far below that, so the term was a hard zero for every molecule the agent could
# build. A zero term pins geo_mean at its floor, which is why these four tasks returned a
# constant with zero variance instead of a learning signal. Ramping from 0 restores the gradient.

def _osimertinib_mpo(mol):
    """GuacaMol `hard_osimertinib`: hold the coarse feature-level resemblance to osimertinib while
    losing the fine topological resemblance, and push TPSA up / logP down.

    The two similarity terms read *different* fingerprints, and must. An earlier version computed
    one Morgan `sim` and asked for `clipped(sim, 0.6, 0.85)` together with
    `1 - clipped(sim, 0.85, 1.0)` -- two conditions on the same number that are jointly
    satisfiable only at a single point, so osimertinib itself scored 0.0020 on its own task.
    """
    return geo_mean([
        clipped(similarity(mol, 'osimertinib', 'FCFP4'), 0.0, 0.8),
        min_gauss(similarity(mol, 'osimertinib', 'ECFP6'), 0.85, 0.1),
        max_gauss(rdMolDescriptors.CalcTPSA(mol), 100.0, 10.0),
        min_gauss(Crippen.MolLogP(mol), 1.0, 1.0),
    ])


def _fexofenadine_mpo(mol):
    """GuacaMol `hard_fexofenadine`: fexofenadine-like, but more polar and less greasy."""
    return geo_mean([
        clipped(similarity(mol, 'fexofenadine', 'AP'), 0.0, 0.8),
        max_gauss(rdMolDescriptors.CalcTPSA(mol), 90.0, 10.0),
        min_gauss(Crippen.MolLogP(mol), 4.0, 1.0),
    ])


def _ranolazine_mpo(mol):
    """GuacaMol `ranolazine_mpo`: ranolazine-like, much greasier, carrying a single fluorine.

    The fluorine term is a *target* of one, not "at least one" -- `max_gauss` scored every
    heavily fluorinated molecule a perfect 1.0, which is not what the benchmark asks for.
    """
    n_f = sum(a.GetSymbol() == 'F' for a in mol.GetAtoms())
    return geo_mean([
        clipped(similarity(mol, 'ranolazine', 'AP'), 0.0, 0.7),
        max_gauss(Crippen.MolLogP(mol), 7.0, 1.0),
        max_gauss(rdMolDescriptors.CalcTPSA(mol), 95.0, 20.0),
        gauss(float(n_f), 1.0, 1.0),
    ])


def _albuterol_mpo(mol):
    """Albuterol-like in an atom-pair sense, at roughly albuterol's size and polarity.

    Not a GuacaMol benchmark -- GuacaMol's albuterol task is plain similarity -- so this one is
    ours, kept because it is the gentlest of the four and useful as a reachable MPO control.
    """
    return geo_mean([
        clipped(similarity(mol, 'albuterol', 'AP'), 0.0, 0.85),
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


def assert_live_objectives(mols, tasks=None, min_unique=5, tol=1e-9):
    """Check that each objective varies over molecules the agent can actually reach.

    A scoring bug does not announce itself: a dead objective returns a plausible-looking constant
    (`geo_mean`'s floor) and the agent simply never learns, which is indistinguishable from a hard
    task in a results table. Scoring the reference drug is not enough either -- several of these
    tasks deliberately score their own reference low. The property that matters is that the task
    *discriminates* between molecules the search can produce, so test exactly that.

    Returns {task: (n_unique_scores, min, max)} and raises ValueError on any dead task.
    """
    tasks = list(tasks or MULTITASK_SUITE)
    report, dead = {}, []
    for t in tasks:
        fn = OBJECTIVES[t]
        vals = []
        for m in mols:
            try:
                v = float(fn(m))
            except Exception:
                continue
            if np.isfinite(v):
                vals.append(v)
        if not vals:
            dead.append(f'{t}: scored nothing'); continue
        arr = np.asarray(vals)
        n_uniq = len(np.unique(np.round(arr, 9)))
        report[t] = (n_uniq, float(arr.min()), float(arr.max()))
        # Don't test for a particular floor value: that ties the check to whatever GEO_EPS
        # happens to be, and the symptom is a plateau rather than a specific number. Test for
        # mass piling onto one score instead, which catches any always-zero term, and check the
        # plateau is not the *best* score -- a task whose ceiling is a single repeated value
        # gives the agent nothing to climb toward.
        vals_r = np.round(arr, 9)
        mode_val, mode_n = max(((v, int((vals_r == v).sum())) for v in np.unique(vals_r)),
                               key=lambda kv: kv[1])
        frac = mode_n / len(arr)
        if n_uniq < min_unique:
            dead.append(f'{t}: only {n_uniq} distinct scores over {len(arr)} molecules '
                        f'(range {arr.min():.6g}..{arr.max():.6g})')
        elif frac > 0.5:
            dead.append(f'{t}: {frac:.0%} of molecules share the single score {mode_val:.6g} '
                        f'-- a term is constant over the reachable range')
        elif abs(float(arr.max()) - mode_val) < tol:
            dead.append(f'{t}: the best score {mode_val:.6g} is a plateau shared by '
                        f'{mode_n} molecules -- nothing to optimize toward')
    if dead:
        raise ValueError('dead objective(s):\n  ' + '\n  '.join(dead))
    return report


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
        # -1 means unlimited; 0 means no calls allowed at all, which is what pretraining asks for
        # so that an accidental oracle call shows up as a zero score instead of being billed.
        return self.budget >= 0 and self.n_calls >= self.budget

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
