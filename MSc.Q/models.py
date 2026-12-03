"""MSc.Q architecture. MR.Q's networks, with the changes that chemistry forces.

What is unchanged from MR.Q: `BaseMLP`, LayerNorm-then-activation everywhere, the factored
encoder (zs, za, zsa), a single linear head predicting (done, next-zs, reward) off zsa, the twin
value network, and the Gumbel-softmax/tanh policy split.

What is new, and why:

* `ActionEncoder` (D1). MR.Q embeds a discrete action with `nn.Linear(action_dim, za_dim)`, i.e.
  `za = sum_k w_k W[:, k]` for a (soft) one-hot w. MSc.Q replaces the lookup columns `W[:, k]` with
  `phi(features_k)` for a learned MLP `phi` over a static action-feature table:
  `za = sum_k w_k phi(f_k)`. This is a strict generalization -- set the features to the identity
  matrix and you recover MR.Q exactly -- and it buys three things chemistry needs: the parameter
  count stops scaling with vocabulary size, state-dependent action sets work through a mask, and
  the policy can score fragments it has never selected before, because fragment identity reaches
  the network only as chemistry.

* `MaskedPolicy`. Scores candidates by a dot product between a query from zs and the encoded
  actions, then masks invalid ones before the Gumbel-softmax. The pre-activation regularizer MR.Q
  applies is computed on the *unmasked* logits, since squaring a -1e9 fill would dominate the loss.

* Ensemble reward heads (D3). The reward head is widened to `n_reward_heads` independent two-hot
  heads trained on bootstrapped samples. Their disagreement is a free uncertainty estimate over
  chemical space, which is what the exploration bonus and the offline pessimism term consume.

* Auxiliary descriptor head (D2). A linear head from zs onto cheap RDKit descriptors. Used during
  pretraining to ground the representation in chemistry at zero oracle cost.
"""

import math
from collections.abc import Callable
from functools import partial

import torch
import torch.nn as nn
import torch.nn.functional as F

MASK_FILL = -1e9


def weight_init(layer: torch.nn.modules):
    if isinstance(layer, (nn.Linear, nn.Conv2d)):
        gain = nn.init.calculate_gain('relu')
        nn.init.xavier_uniform_(layer.weight.data, gain)
        if hasattr(layer.bias, 'data'):
            layer.bias.data.fill_(0.0)


def ln_activ(x: torch.Tensor, activ: Callable):
    x = F.layer_norm(x, (x.shape[-1],))
    return activ(x)


class BaseMLP(nn.Module):
    def __init__(self, input_dim: int, output_dim: int, hdim: int, activ: str = 'elu'):
        super().__init__()
        self.l1 = nn.Linear(input_dim, hdim)
        self.l2 = nn.Linear(hdim, hdim)
        self.l3 = nn.Linear(hdim, output_dim)
        self.activ = getattr(F, activ)
        self.apply(weight_init)

    def forward(self, x: torch.Tensor):
        y = ln_activ(self.l1(x), self.activ)
        y = ln_activ(self.l2(y), self.activ)
        return self.l3(y)


class ActionEncoder(nn.Module):
    """Encodes the whole composite action space into `za` vectors (D1).

    The feature table is a registered buffer, so it moves with the module and is saved in the
    checkpoint -- which also means a pretrained encoder carries the vocabulary it was trained on.
    Encoding all `n_actions` rows every forward pass costs one small MLP over ~10^3 rows, which is
    negligible next to the batch-256 value update, and it keeps the implementation honest: the
    policy really does score every candidate through the same encoder.
    """

    def __init__(self, action_features: torch.Tensor, za_dim: int, hdim: int, activ: str = 'elu'):
        super().__init__()
        self.register_buffer('features', action_features)
        self.phi = BaseMLP(action_features.shape[1], za_dim, hdim, activ)
        self.n_actions = action_features.shape[0]
        self.za_dim = za_dim
        self.activ = getattr(F, activ)

    def table(self) -> torch.Tensor:
        """[n_actions, za_dim] encoding of every action."""
        return ln_activ(self.phi(self.features), self.activ)

    def forward(self, weights: torch.Tensor | None = None, index: torch.Tensor | None = None,
                table: torch.Tensor | None = None) -> torch.Tensor:
        """`weights`: [B, n_actions] soft one-hot (policy path). `index`: [B] longs (buffer path)."""
        tbl = self.table() if table is None else table
        if index is not None:
            return tbl[index]
        return weights @ tbl


class Encoder(nn.Module):
    def __init__(self, state_dim: int, action_dim: int, arch: str = 'onehot',
                 action_features: torch.Tensor | None = None,
                 num_bins: int = 65, n_reward_heads: int = 1, n_aux: int = 0,
                 zs_dim: int = 512, za_dim: int = 256, zsa_dim: int = 512,
                 hdim: int = 512, activ: str = 'elu'):
        super().__init__()
        self.zs_mlp = BaseMLP(state_dim, zs_dim, hdim, activ)

        self.arch = arch
        if arch == 'feature':
            if action_features is None:
                raise ValueError("arch='feature' needs an action-feature table")
            self.action_encoder = ActionEncoder(action_features, za_dim, hdim, activ)
        else:
            self.za_layer = nn.Linear(action_dim, za_dim)

        self.zsa_mlp = BaseMLP(zs_dim + za_dim, zsa_dim, hdim, activ)
        self.num_bins = num_bins
        self.n_reward_heads = n_reward_heads
        self.model = nn.Linear(zsa_dim, num_bins * n_reward_heads + zs_dim + 1)
        self.aux = nn.Linear(zs_dim, n_aux) if n_aux > 0 else None

        self.zs_dim = zs_dim
        self.za_dim = za_dim
        self.activ = getattr(F, activ)
        self.apply(weight_init)

    # -- embeddings ----------------------------------------------------------------------------

    def zs(self, state: torch.Tensor) -> torch.Tensor:
        return ln_activ(self.zs_mlp(state), self.activ)

    def action_table(self) -> torch.Tensor | None:
        return self.action_encoder.table() if self.arch == 'feature' else None

    def za(self, action: torch.Tensor | None = None, action_idx: torch.Tensor | None = None,
           table: torch.Tensor | None = None) -> torch.Tensor:
        """Action embedding.

        `action` is a dense vector: continuous actions, or a soft one-hot from the policy.
        `action_idx` is an integer index: the memory-efficient path for actions read from the
        buffer, which stores indices rather than 800-wide one-hots.
        """
        if self.arch == 'feature':
            return self.action_encoder(weights=action, index=action_idx, table=table)
        if action_idx is not None:
            # Equivalent to Linear(one_hot(idx)): pick the column and add the bias.
            return self.activ(self.za_layer.weight.T[action_idx] + self.za_layer.bias)
        return self.activ(self.za_layer(action))

    def forward(self, zs: torch.Tensor, action: torch.Tensor | None = None,
                action_idx: torch.Tensor | None = None, table: torch.Tensor | None = None):
        za = self.za(action=action, action_idx=action_idx, table=table)
        return self.zsa_mlp(torch.cat([zs, za], 1))

    # -- latent model --------------------------------------------------------------------------

    def model_all(self, zs: torch.Tensor, action: torch.Tensor | None = None,
                  action_idx: torch.Tensor | None = None, table: torch.Tensor | None = None):
        """-> (done logit [B,1], next zs [B,zs_dim], reward logits [B, n_heads, num_bins])"""
        zsa = self.forward(zs, action=action, action_idx=action_idx, table=table)
        out = self.model(zsa)
        done = out[:, 0:1]
        next_zs = out[:, 1:self.zs_dim + 1]
        reward = out[:, self.zs_dim + 1:].reshape(-1, self.n_reward_heads, self.num_bins)
        return done, next_zs, reward

    def aux_predict(self, zs: torch.Tensor) -> torch.Tensor | None:
        return self.aux(zs) if self.aux is not None else None


class Policy(nn.Module):
    """MR.Q's policy for the one-hot/continuous cases, with optional action masking."""

    def __init__(self, action_dim: int, discrete: bool, gumbel_tau: float = 10,
                 zs_dim: int = 512, hdim: int = 512, activ: str = 'relu'):
        super().__init__()
        self.policy = BaseMLP(zs_dim, action_dim, hdim, activ)
        self.gumbel_tau = gumbel_tau
        self.activ = partial(F.gumbel_softmax, tau=gumbel_tau) if discrete else torch.tanh
        self.discrete = discrete

    def logits(self, zs: torch.Tensor, table: torch.Tensor | None = None) -> torch.Tensor:
        return self.policy(zs)

    def forward(self, zs: torch.Tensor, mask: torch.Tensor | None = None,
                table: torch.Tensor | None = None):
        pre_activ = self.logits(zs)
        scores = pre_activ
        if mask is not None and self.discrete:
            scores = scores.masked_fill(~mask, MASK_FILL)
        action = self.activ(scores)
        # The regularizer sees unmasked logits: masked entries are a constant, not a prediction.
        return action, pre_activ

    def act(self, zs: torch.Tensor, mask: torch.Tensor | None = None,
            table: torch.Tensor | None = None):
        return self.forward(zs, mask, table)[0]


class FeaturePolicy(Policy):
    """Policy over a feature-encoded action space (D1/D2).

    A query `q(zs)` is scored against every encoded action: `logit_k = <q, za_k>/sqrt(d) + b(za_k)`.
    Because the actions enter only through `za_k`, the same policy handles a vocabulary of any size
    and generalizes across actions that are chemically similar -- including held-out fragments.
    """

    def __init__(self, action_dim: int, discrete: bool, gumbel_tau: float = 10,
                 zs_dim: int = 512, hdim: int = 512, activ: str = 'relu', za_dim: int = 256):
        nn.Module.__init__(self)
        if not discrete:
            raise ValueError('FeaturePolicy is only defined for discrete action sets')
        self.query = BaseMLP(zs_dim, za_dim, hdim, activ)
        self.action_bias = nn.Linear(za_dim, 1)
        self.scale = 1.0 / math.sqrt(za_dim)
        self.gumbel_tau = gumbel_tau
        self.activ = partial(F.gumbel_softmax, tau=gumbel_tau)
        self.discrete = True
        self.apply(weight_init)

    def logits(self, zs: torch.Tensor, table: torch.Tensor | None = None) -> torch.Tensor:
        if table is None:
            raise ValueError('FeaturePolicy needs the encoded action table')
        q = self.query(zs)
        return q @ table.T * self.scale + self.action_bias(table).T

    def forward(self, zs: torch.Tensor, mask: torch.Tensor | None = None,
                table: torch.Tensor | None = None):
        pre_activ = self.logits(zs, table)
        scores = pre_activ if mask is None else pre_activ.masked_fill(~mask, MASK_FILL)
        return self.activ(scores), pre_activ

    def act(self, zs: torch.Tensor, mask: torch.Tensor | None = None,
            table: torch.Tensor | None = None):
        return self.forward(zs, mask, table)[0]


class Value(nn.Module):
    """Twin value network, exactly MR.Q's, with a configurable number of critics."""

    def __init__(self, zsa_dim: int = 512, hdim: int = 512, activ: str = 'elu', n_critics: int = 2):
        super().__init__()

        class ValueNetwork(nn.Module):
            def __init__(self, input_dim: int, output_dim: int, hdim: int = 512, activ: str = 'elu'):
                super().__init__()
                self.q1 = BaseMLP(input_dim, hdim, hdim, activ)
                self.q2 = nn.Linear(hdim, output_dim)
                self.activ = getattr(F, activ)
                self.apply(weight_init)

            def forward(self, zsa: torch.Tensor):
                zsa = ln_activ(self.q1(zsa), self.activ)
                return self.q2(zsa)

        self.critics = nn.ModuleList([ValueNetwork(zsa_dim, 1, hdim, activ)
                                      for _ in range(n_critics)])
        self.n_critics = n_critics

    def forward(self, zsa: torch.Tensor):
        return torch.cat([c(zsa) for c in self.critics], 1)
