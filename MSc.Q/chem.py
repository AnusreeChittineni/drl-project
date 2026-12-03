"""Chemistry primitives for MSc.Q: a fragment vocabulary, molecule assembly, and featurization.

Everything here is offline and self-contained -- the fragment vocabulary is written out below rather
than mined from a downloaded corpus, so nothing in MSc.Q needs network access at run time. The
vocabulary is validated by RDKit at import of `FragmentLibrary`; anything RDKit rejects is dropped
and reported, so a bad SMILES here degrades the vocabulary instead of crashing a run.

Design notes that matter to the agent:
  * An action is a composite (fragment, attachment site), plus a dedicated STOP action at index 0.
    Termination is therefore chosen by the policy, which is what makes MR.Q's `done` head meaningful
    in this domain (in Atari/DMC termination is an environment event).
  * Attachment sites are indexed by RDKit canonical rank, so site k means the same thing every time
    the same molecule is visited. Without this the action space would be permutation-dependent.
  * Action *features* (`FragmentLibrary.action_features`) are a static table over the whole composite
    action space. This is what lets MSc.Q replace MR.Q's `nn.Linear(action_dim, za_dim)` lookup with
    an encoder over action features without storing per-transition candidate sets in the buffer.
"""

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import Crippen, Descriptors, rdFingerprintGenerator, rdMolDescriptors

RDLogger.DisableLog('rdApp.*')  # Sanitization failures are expected and handled; don't spam stderr.


# A medicinal-chemistry fragment vocabulary. Each entry has exactly one dummy atom [*] marking where
# the fragment bonds to the growing molecule. Grouped by role only for readability.
FRAGMENT_SMILES = [
    # Small alkyl / cycloalkyl
    '*C', '*CC', '*CCC', '*C(C)C', '*C(C)(C)C', '*CCCC', '*CC(C)C',
    '*C1CC1', '*C1CCC1', '*C1CCCC1', '*C1CCCCC1', '*CC1CC1',
    # Unsaturated
    '*C=C', '*C#C', '*C=CC', '*C(=C)C',
    # Benzene and substituted benzenes
    '*c1ccccc1', '*c1ccc(F)cc1', '*c1ccc(Cl)cc1', '*c1ccc(Br)cc1', '*c1ccc(C)cc1',
    '*c1ccc(O)cc1', '*c1ccc(N)cc1', '*c1ccc(C#N)cc1', '*c1ccc(OC)cc1',
    '*c1ccc(C(F)(F)F)cc1', '*c1ccc(S(=O)(=O)N)cc1', '*c1ccc(C(=O)O)cc1',
    '*c1cccc(F)c1', '*c1cccc(Cl)c1', '*c1cccc(OC)c1', '*c1ccccc1F', '*c1ccccc1Cl',
    '*c1ccc(F)c(F)c1', '*c1cc(F)cc(F)c1',
    # Azines / five-membered heteroaryls
    '*c1ccccn1', '*c1cccnc1', '*c1ccncc1', '*c1ncccn1', '*c1cncnc1', '*c1ccnnc1',
    '*c1ccco1', '*c1ccoc1', '*c1cccs1', '*c1ccsc1',
    '*c1cnc[nH]1', '*c1ccn[nH]1', '*c1nccs1', '*c1ncco1', '*c1nnco1', '*c1nn[nH]n1',
    '*c1cn[nH]c1', '*c1c[nH]cn1',
    # Fused aromatics
    '*c1ccc2ccccc2c1', '*c1ccc2[nH]ccc2c1', '*c1ccc2ncccc2c1', '*c1cc2ccccc2cn1',
    # Heteroatom linkers and halogens
    '*O', '*OC', '*OCC', '*OC(C)C', '*OC(F)(F)F', '*N', '*NC', '*N(C)C', '*NCC',
    '*S', '*SC', '*F', '*Cl', '*Br', '*I',
    # Carbonyl / acid / amide / sulfonyl
    '*C=O', '*C(=O)C', '*C(=O)O', '*C(=O)OC', '*C(=O)N', '*C(=O)NC', '*C(=O)N(C)C',
    '*NC=O', '*NC(=O)C', '*NS(=O)(=O)C', '*S(=O)(=O)C', '*S(=O)(=O)N', '*S(=O)(=O)NC',
    '*C#N', '*[N+](=O)[O-]',
    # Saturated heterocycles (common solubilizing groups)
    '*N1CCCC1', '*N1CCCCC1', '*N1CCOCC1', '*N1CCN(C)CC1', '*N1CCNCC1', '*N1CCSCC1',
    '*C1CCNCC1', '*C1CCOCC1', '*C1COCCN1', '*C1CCNC1', '*N1CCC1', '*C1CNCCN1',
    # Polar aliphatic chains
    '*CO', '*CCO', '*CN', '*CCN', '*CC(=O)O', '*CC(=O)N', '*CC#N', '*CCOC',
    '*OCCO', '*OCCN', '*CS(=O)(=O)C', '*CC(F)(F)F', '*CF', '*C(F)(F)F', '*CCl',
    '*CNC', '*CN(C)C', '*COC', '*CCCO', '*C(O)C', '*C(N)=O',
]


_MORGAN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

# Generators are reused rather than constructed per call: building one is not free, and these are
# on the per-step path.
_GENERATORS: dict[int, object] = {}


def _generator(n_bits: int):
    gen = _GENERATORS.get(n_bits)
    if gen is None:
        gen = _GENERATORS[n_bits] = rdFingerprintGenerator.GetMorganGenerator(radius=2,
                                                                              fpSize=n_bits)
    return gen


def morgan_bits(mol: Chem.Mol, n_bits: int) -> np.ndarray:
    """Folded binary Morgan (ECFP4) fingerprint as float32."""
    gen = _generator(n_bits)
    arr = np.zeros(n_bits, dtype=np.float32)
    for b in gen.GetFingerprint(mol).GetOnBits():
        arr[b] = 1.0
    return arr


def morgan_counts(mol: Chem.Mol, n_bits: int) -> np.ndarray:
    fp = _generator(n_bits).GetCountFingerprint(mol)
    arr = np.zeros(n_bits, dtype=np.float32)
    for b, c in fp.GetNonzeroElements().items():
        arr[b] = float(c)
    return arr


def fingerprint(mol: Chem.Mol):
    """Full-width fingerprint used for similarity/diversity (not folded to the obs width)."""
    return _MORGAN.GetFingerprint(mol)


# Descriptor block appended to the observation. Each entry is (name, fn, scale) and the stored value
# is fn(mol)/scale, so the block sits in roughly [0, 1] without any running normalizer -- MR.Q has no
# observation normalization and we deliberately do not add one.
DESCRIPTORS = [
    ('mw',        lambda m: Descriptors.MolWt(m),                    500.0),
    ('logp',      lambda m: Crippen.MolLogP(m),                        5.0),
    ('tpsa',      lambda m: rdMolDescriptors.CalcTPSA(m),            150.0),
    ('n_rings',   lambda m: rdMolDescriptors.CalcNumRings(m),          6.0),
    ('n_arom',    lambda m: rdMolDescriptors.CalcNumAromaticRings(m),  4.0),
    ('n_rotb',    lambda m: rdMolDescriptors.CalcNumRotatableBonds(m),10.0),
    ('n_hbd',     lambda m: rdMolDescriptors.CalcNumHBD(m),            5.0),
    ('n_hba',     lambda m: rdMolDescriptors.CalcNumHBA(m),           10.0),
    ('frac_csp3', lambda m: rdMolDescriptors.CalcFractionCSP3(m),      1.0),
    ('n_heavy',   lambda m: m.GetNumHeavyAtoms(),                     40.0),
    ('charge',    lambda m: Chem.GetFormalCharge(m),                   2.0),
    ('n_hal',     lambda m: sum(a.GetSymbol() in ('F', 'Cl', 'Br', 'I')
                                for a in m.GetAtoms()),                5.0),
    ('n_hetero',  lambda m: rdMolDescriptors.CalcNumHeteroatoms(m),   10.0),
    ('n_stereo',  lambda m: rdMolDescriptors.CalcNumAtomStereoCenters(m), 4.0),
]
N_DESCRIPTORS = len(DESCRIPTORS)


def descriptor_block(mol: Chem.Mol) -> np.ndarray:
    out = np.zeros(N_DESCRIPTORS, dtype=np.float32)
    for i, (_, fn, scale) in enumerate(DESCRIPTORS):
        try:
            out[i] = float(fn(mol)) / scale
        except Exception:
            out[i] = 0.0
    return out


# Observation features keyed by canonical SMILES. The agent revisits molecules constantly -- every
# episode starts from one of seven seeds, and the search concentrates on a few series -- so this
# turns most observations into a dict lookup. Crippen.MolLogP alone was measured at 3.3 ms, which
# dominated the descriptor block.
_FEATURE_CACHE: dict[tuple[str, int], tuple[np.ndarray, np.ndarray]] = {}
_FEATURE_CACHE_MAX = 200_000


def cached_features(mol: Chem.Mol, smiles: str, n_bits: int) -> tuple[np.ndarray, np.ndarray]:
    """(folded Morgan bits, descriptor block) for a molecule, memoized on canonical SMILES."""
    key = (smiles, n_bits)
    hit = _FEATURE_CACHE.get(key)
    if hit is not None:
        return hit
    value = (morgan_bits(mol, n_bits), descriptor_block(mol))
    if len(_FEATURE_CACHE) >= _FEATURE_CACHE_MAX:
        _FEATURE_CACHE.clear()  # Coarse eviction; the cache is a speedup, not a correctness device.
    _FEATURE_CACHE[key] = value
    return value


def attachable_sites(mol: Chem.Mol, max_sites: int) -> list[int]:
    """Atom indices that can accept a new bond, ordered by RDKit canonical rank.

    Canonical ordering is what makes "site k" stable across visits to the same molecule; without it
    the same action index would mean different chemistry depending on atom input order.
    """
    ranks = list(Chem.CanonicalRankAtoms(mol, breakTies=True))
    cands = [a.GetIdx() for a in mol.GetAtoms()
             if a.GetAtomicNum() > 1 and a.GetTotalNumHs() > 0 and not a.HasProp('_mscq_capped')]
    cands.sort(key=lambda i: ranks[i])
    return cands[:max_sites]


def _consume_one_h(atom: Chem.Atom):
    """Free one valence on `atom` so a new bond can be added.

    Atoms with explicit H counts (aromatic [nH], charged N) need the count decremented by hand;
    atoms with implicit Hs have their count recomputed by sanitization, so nothing to do.
    """
    if atom.GetNumExplicitHs() > 0:
        atom.SetNumExplicitHs(atom.GetNumExplicitHs() - 1)


def attach(mol: Chem.Mol, frag: Chem.Mol, frag_anchor: int, site: int) -> Chem.Mol | None:
    """Bond `frag` (dummy already stripped, `frag_anchor` is its attachment atom) onto `mol` at `site`.

    Returns a sanitized molecule, or None if the result is chemically invalid. Returning None rather
    than raising is deliberate: the agent is allowed to propose invalid actions and the environment
    turns those into a penalized no-op, which keeps the action space fixed-size.
    """
    try:
        combo = Chem.RWMol(Chem.CombineMols(mol, frag))
        anchor = mol.GetNumAtoms() + frag_anchor
        _consume_one_h(combo.GetAtomWithIdx(site))
        _consume_one_h(combo.GetAtomWithIdx(anchor))
        combo.AddBond(site, anchor, Chem.BondType.SINGLE)
        out = combo.GetMol()
        Chem.SanitizeMol(out)
        # `out` is returned as built, not round-tripped through SMILES, for two reasons. CombineMols
        # appends the fragment's atoms after the parent's, so atom indices stay stable and
        # append-only, which the fragment-tree bookkeeping in `mol_env` depends on (it gives the
        # GFlowNet baseline an exact backward policy). And re-parsing was measured at ~13 ms --
        # roughly 40% of the cost of a step -- to validate what SanitizeMol has already checked.
        return out
    except Exception:
        return None


class FragmentLibrary:
    """Validated fragment vocabulary plus the static composite-action feature table.

    Composite action layout (`n_actions = 1 + n_frags * max_sites`):
        0                      -> STOP
        1 + f * max_sites + s  -> attach fragment f at site s
    """

    def __init__(self, n_bits: int = 128, max_sites: int = 8, smiles: list[str] | None = None,
                 verbose: bool = True):
        self.max_sites = max_sites
        self.n_bits = n_bits

        self.frags, self.anchors, self.frag_smiles, dropped = [], [], [], []
        for smi in (smiles if smiles is not None else FRAGMENT_SMILES):
            parsed = self._parse(smi)
            if parsed is None:
                dropped.append(smi)
                continue
            frag, anchor = parsed
            self.frags.append(frag)
            self.anchors.append(anchor)
            self.frag_smiles.append(smi)
        if dropped and verbose:
            print(f'[FragmentLibrary] dropped {len(dropped)} invalid fragment(s): {dropped}')
        if not self.frags:
            raise ValueError('FragmentLibrary: no valid fragments')

        self.n_frags = len(self.frags)
        self.n_actions = 1 + self.n_frags * self.max_sites
        self.frag_heavy = np.array([f.GetNumHeavyAtoms() for f in self.frags], dtype=np.int32)
        self.action_features = self._build_features()
        self.feature_dim = self.action_features.shape[1]

    @staticmethod
    def _parse(smi: str):
        """SMILES with one [*] -> (fragment with the dummy removed, anchor atom index)."""
        m = Chem.MolFromSmiles(smi)
        if m is None:
            return None
        dummies = [a.GetIdx() for a in m.GetAtoms() if a.GetAtomicNum() == 0]
        if len(dummies) != 1:
            return None
        d = dummies[0]
        nbrs = [n.GetIdx() for n in m.GetAtomWithIdx(d).GetNeighbors()]
        if len(nbrs) != 1:
            return None
        anchor = nbrs[0]
        rw = Chem.RWMol(m)
        rw.RemoveAtom(d)
        anchor -= 1 if anchor > d else 0  # RemoveAtom shifts every index above d down by one.
        out = rw.GetMol()
        try:
            Chem.SanitizeMol(out)
        except Exception:
            return None
        # Accept the fragment only if it actually attaches. Reasoning about free valence by hand
        # gets charged and aromatic anchors wrong -- a nitro group's N+ has a spare valence but no
        # implicit or explicit hydrogens -- so probe it against benzene instead and let RDKit decide.
        probe = Chem.MolFromSmiles('c1ccccc1')
        site = attachable_sites(probe, 8)[0]
        if attach(probe, out, anchor, site) is None:
            return None
        return out, anchor

    def _build_features(self) -> np.ndarray:
        """Static [n_actions, feature_dim] table: folded fragment FP, fragment descriptors, site
        one-hot, STOP flag. Fragment identity enters only through chemistry, never as an index, so a
        feature-encoder policy can score fragments it has never selected before."""
        per_frag = np.zeros((self.n_frags, self.n_bits + 6), dtype=np.float32)
        for i, frag in enumerate(self.frags):
            per_frag[i, :self.n_bits] = morgan_bits(frag, self.n_bits)
            per_frag[i, self.n_bits:] = [
                frag.GetNumHeavyAtoms() / 12.0,
                Crippen.MolLogP(frag) / 3.0,
                rdMolDescriptors.CalcTPSA(frag) / 60.0,
                rdMolDescriptors.CalcNumAromaticRings(frag) / 2.0,
                rdMolDescriptors.CalcNumHBD(frag) / 2.0,
                rdMolDescriptors.CalcNumHeteroatoms(frag) / 4.0,
            ]

        dim = self.n_bits + 6 + self.max_sites + 1
        feats = np.zeros((self.n_actions, dim), dtype=np.float32)
        feats[0, -1] = 1.0  # STOP flag
        for f in range(self.n_frags):
            for s in range(self.max_sites):
                a = 1 + f * self.max_sites + s
                feats[a, :self.n_bits + 6] = per_frag[f]
                feats[a, self.n_bits + 6 + s] = 1.0
        return feats

    def decode(self, action: int) -> tuple[int, int] | None:
        """Composite action index -> (fragment, site), or None for STOP."""
        if action == 0:
            return None
        a = action - 1
        return a // self.max_sites, a % self.max_sites

    def apply(self, mol: Chem.Mol, action: int, sites: list[int]) -> Chem.Mol | None:
        decoded = self.decode(action)
        if decoded is None:
            return None
        f, s = decoded
        if s >= len(sites):
            return None
        return attach(mol, self.frags[f], self.anchors[f], sites[s])

    def valid_mask(self, mol: Chem.Mol, sites: list[int], max_heavy: int,
                   allow_stop: bool = True) -> np.ndarray:
        """Cheap validity mask over composite actions.

        Deliberately *not* exact: we check site existence and a heavy-atom budget but do not build
        all n_actions products, which would cost thousands of RDKit calls per environment step. An
        action that passes the mask and then fails to sanitize becomes a penalized no-op.
        """
        mask = np.zeros(self.n_actions, dtype=bool)
        mask[0] = allow_stop
        n_sites = len(sites)
        if n_sites == 0:
            mask[0] = True
            return mask
        room = max_heavy - mol.GetNumHeavyAtoms()
        frag_ok = self.frag_heavy <= room
        grid = mask[1:].reshape(self.n_frags, self.max_sites)
        grid[frag_ok, :n_sites] = True
        return mask


def canonical(mol: Chem.Mol) -> str:
    return Chem.MolToSmiles(mol)


def from_smiles(smi: str) -> Chem.Mol | None:
    return Chem.MolFromSmiles(smi)
