"""Shared helpers: MR.Q's dataclass/logging utilities plus the chemistry-specific metrics.

The metric set is the part worth reading. Environment steps are the wrong x-axis for chemistry, so
everything is reported against *unique oracle calls*, and single-best score is the wrong y-axis
because one lucky molecule is not a result -- hence top-k means, AUC of the top-k trace, and
diversity measures reported side by side.
"""

import dataclasses
import json
import os
import pprint

import numpy as np


def enforce_dataclass_type(dataclass: dataclasses.dataclass):
    for field in dataclasses.fields(dataclass):
        t = field.type
        if isinstance(t, str):  # from __future__ annotations / string annotations
            t = {'int': int, 'float': float, 'bool': bool, 'str': str, 'tuple': tuple}.get(t, None)
            if t is None:
                continue
        try:
            setattr(dataclass, field.name, t(getattr(dataclass, field.name)))
        except (TypeError, ValueError):
            pass


def set_instance_vars(hp: dataclasses.dataclass, c: object):
    for field in dataclasses.fields(hp):
        c.__dict__[field.name] = getattr(hp, field.name)


class Logger:
    def __init__(self, log_file: str):
        self.log_file = log_file
        os.makedirs(os.path.dirname(os.path.abspath(log_file)), exist_ok=True)

    def log_print(self, x: str | object):
        with open(self.log_file, 'a') as f:
            if isinstance(x, str):
                print(x, flush=True)
                f.write(x + '\n')
            else:
                pprint.pprint(x)
                pprint.pprint(x, f)

    def title(self, text: str):
        self.log_print('-' * 40)
        self.log_print(text)
        self.log_print('-' * 40)


# -------------------------------------------------------------------------------------------------
# Chemistry metrics
# -------------------------------------------------------------------------------------------------

def top_k_mean(scores: list[float], k: int = 10) -> float:
    if not scores:
        return 0.0
    return float(np.mean(sorted(scores, reverse=True)[:k]))


def top_k_auc(history: list[tuple[int, str, float]], k: int = 10, budget: int = 10000) -> float:
    """Area under the "mean of the top-k so far" curve, normalized by the budget (PMO's metric).

    Rewards finding good molecules *early*, which is the whole point when each call is expensive.
    A method that reaches the same final score with half the calls scores strictly higher. Returns
    a value in [0, 1] directly comparable across tasks because every objective here is in [0, 1].
    """
    if not history or budget <= 0:
        return 0.0
    best: list[float] = []
    area, prev_calls, prev_val = 0.0, 0, 0.0
    for n_calls, _, score in history:
        if n_calls > budget:
            break
        area += prev_val * (n_calls - prev_calls)
        best.append(score)
        best.sort(reverse=True)
        del best[k:]
        prev_val = float(np.mean(best))
        prev_calls = n_calls
    area += prev_val * (budget - prev_calls)  # Flat extrapolation over unspent budget.
    return float(area / budget)


def calls_to_threshold(history: list[tuple[int, str, float]], threshold: float) -> int:
    """Unique oracle calls needed to first reach `threshold`; -1 if never. The headline number for
    an expensive-oracle setting."""
    for n_calls, _, score in history:
        if score >= threshold:
            return int(n_calls)
    return -1


def internal_diversity(smiles: list[str], sample: int = 1000, seed: int = 0) -> float:
    """1 - mean pairwise Tanimoto over a random subsample. Higher is more diverse."""
    from rdkit import Chem, DataStructs
    import chem as chem_mod
    rng = np.random.default_rng(seed)
    if len(smiles) > sample:
        smiles = [smiles[i] for i in rng.choice(len(smiles), sample, replace=False)]
    fps = []
    for s in smiles:
        m = Chem.MolFromSmiles(s)
        if m is not None:
            fps.append(chem_mod.fingerprint(m))
    if len(fps) < 2:
        return 0.0
    total, n = 0.0, 0
    for i in range(1, len(fps)):
        sims = DataStructs.BulkTanimotoSimilarity(fps[i], fps[:i])
        total += float(np.sum(sims))
        n += len(sims)
    return float(1.0 - total / max(1, n))


def n_circles(smiles: list[str], threshold: float = 0.75, cap: int = 2000) -> int:
    """#Circles (Xie et al., 2023): a greedy packing count of molecules that are all pairwise less
    similar than `threshold`. Unlike internal diversity it does not saturate, so it separates "many
    distinct scaffolds" from "one scaffold with decorations"."""
    from rdkit import Chem, DataStructs
    import chem as chem_mod
    centers = []
    for s in smiles[:cap]:
        m = Chem.MolFromSmiles(s)
        if m is None:
            continue
        fp = chem_mod.fingerprint(m)
        if not centers or max(DataStructs.BulkTanimotoSimilarity(fp, centers)) < threshold:
            centers.append(fp)
    return len(centers)


def scaffold(smiles: str) -> str:
    """Bemis-Murcko scaffold, used for both the novelty-aware replay priority and reporting."""
    from rdkit import Chem
    from rdkit.Chem.Scaffolds import MurckoScaffold
    try:
        m = Chem.MolFromSmiles(smiles)
        if m is None:
            return ''
        return Chem.MolToSmiles(MurckoScaffold.GetScaffoldForMol(m))
    except Exception:
        return ''


def summarize(oracle: object, budget: int, thresholds=(0.5, 0.7, 0.8, 0.9),
              full: bool = True) -> dict:
    """Everything we report for one objective, in one dict.

    `full=False` skips the diversity metrics, which are O(n^2) in Tanimoto comparisons. They are
    recomputed on every intermediate evaluation otherwise, and with eight objectives in the
    multi-task run that was minutes of a run's budget spent on numbers only the final report uses.
    """
    scores = list(oracle.cache.values())
    smiles = list(oracle.cache.keys())
    top = oracle.top_k(100)
    out = {
        'objective': oracle.name,
        'oracle_calls': oracle.n_calls,
        'oracle_queries': oracle.n_queries,
        'cache_hit_rate': 1.0 - oracle.n_calls / max(1, oracle.n_queries),
        'top_1': top_k_mean(scores, 1),
        'top_10': top_k_mean(scores, 10),
        'top_100': top_k_mean(scores, 100),
        'top_10_auc': top_k_auc(oracle.history, 10, budget),
        'top_1_auc': top_k_auc(oracle.history, 1, budget),
        'n_unique': len(scores),
        'mean_score': float(np.mean(scores)) if scores else 0.0,
        'best_smiles': top[0][0] if top else '',
    }
    for t in thresholds:
        out[f'calls_to_{t}'] = calls_to_threshold(oracle.history, t)
    top_smiles = [s for s, _ in top]
    if not full:
        return out
    out['top100_diversity'] = internal_diversity(top_smiles)
    out['top100_n_circles'] = n_circles(top_smiles)
    out['all_diversity'] = internal_diversity(smiles)
    out['n_scaffolds_top100'] = len({scaffold(s) for s in top_smiles} - {''})
    try:
        import oracles as oracles_mod
        from rdkit import Chem
        sa = [oracles_mod._sa(Chem.MolFromSmiles(s)) for s in top_smiles[:50]
              if Chem.MolFromSmiles(s) is not None]
        out['top50_sa_mean'] = float(np.mean(sa)) if sa else 0.0
    except Exception:
        out['top50_sa_mean'] = 0.0
    return out


def write_json(path: str, obj: dict):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + '.tmp'
    with open(tmp, 'w') as f:
        json.dump(obj, f, indent=2, default=str)
    os.replace(tmp, path)  # Atomic: a killed job never leaves a half-written results file.
