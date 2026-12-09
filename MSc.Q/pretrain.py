"""Oracle-free encoder pretraining (D2).

The observation behind this: in chemistry, MR.Q's auxiliary latent-dynamics model is a real,
pretrainable object. `model_all(zs, a) -> next_zs` applied to a molecule and a fragment addition is
a forward-reaction predictor, and unlike Atari there is an enormous supply of data for it that costs
nothing. MR.Q's representation loss and a chemistry pretraining objective are the same loss.

What this script trains, and what each piece costs:

  latent dynamics   zs(s_t), a_t -> zs(s_{t+1}) against a target encoder, exactly MR.Q's
                    `dyn_loss`, on random rollouts through the fragment MDP.    cost: zero oracles
  descriptors       zs -> the cheap RDKit descriptor block.                     cost: zero oracles
  termination       zs, a -> whether the construction ends.                     cost: zero oracles

The reward head is deliberately *not* pretrained: reward is the one thing that needs the oracle, and
pretraining it would quietly spend the budget the experiment is supposed to measure. The downstream
run therefore starts with a representation that knows chemistry and dynamics but nothing about the
objective, which is the transfer claim we want to test.

A corpus of reactions can be supplied with `--reactions`, a file of `reactant>>product` SMILES, to
additionally train the latent model on real reaction data. Without it the script uses only
self-generated rollouts, so it runs anywhere with no downloads.
"""

import argparse
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

import chem
import env_preprocessing
import models
import utils


def collect_rollouts(env, n_transitions: int, horizon: int, logger, log_every: int = 20000):
    """Random rollouts through the MDP, stored as fixed-length subtrajectories.

    Random (not learned) rollouts are the point: pretraining must not depend on a policy, or the
    representation inherits that policy's coverage. The oracle is never called because the
    environment's reward is simply discarded here.
    """
    states, actions, masks, dones = [], [], [], []
    buf_s, buf_a, buf_d, buf_m = [], [], [], []
    n = 0
    t0 = time.time()
    while n < n_transitions:
        state, _ = env.reset()
        mask = env.action_mask()
        terminated = truncated = False
        ep_s, ep_a, ep_d, ep_m = [], [], [], []
        while not (terminated or truncated):
            action = env.sample_action(mask)
            ep_s.append(state)
            ep_a.append(action)
            ep_m.append(mask)
            state, _, terminated, truncated, _ = env.step(action)
            mask = env.action_mask()
            ep_d.append(float(terminated))
        ep_s.append(state)  # final observation, so a horizon window always has its next state
        ep_m.append(mask)

        # Slice into windows of `horizon`, padding the tail by repeating the terminal state. The
        # padding is masked out by the termination mask during training, exactly as MR.Q masks
        # post-termination steps.
        for start in range(len(ep_a)):
            s_win, a_win, d_win = [], [], []
            for k in range(horizon):
                i = min(start + k, len(ep_a) - 1)
                s_win.append(ep_s[i])
                a_win.append(ep_a[i])
                d_win.append(ep_d[i] if start + k < len(ep_a) else 1.0)
            s_win.append(ep_s[min(start + horizon, len(ep_s) - 1)])
            buf_s.append(np.stack(s_win))
            buf_a.append(np.array(a_win))
            buf_d.append(np.array(d_win, dtype=np.float32))
            n += 1
        if logger and n // log_every != (n - len(ep_a)) // log_every:
            logger.log_print(f'  collected {n}/{n_transitions} windows '
                             f'({time.time() - t0:.0f}s, {env.n_oracle_calls} oracle calls)')
    states = np.stack(buf_s[:n_transitions]).astype(np.float32)
    actions = np.stack(buf_a[:n_transitions]).astype(np.int64)
    dones = np.stack(buf_d[:n_transitions]).astype(np.float32)
    return states, actions, dones


def load_reaction_corpus(path: str, env, logger):
    """Optional: `reactant>>product` SMILES, one per line.

    Used as extra latent-dynamics supervision at the *molecule* level: zs(reactant) must map to
    zs(product) under some action. Because our action space is fragment additions rather than
    reaction templates, this is applied as a representation constraint (the two molecules' encodings
    must differ by a learned reaction vector) rather than as a dynamics step. Reported separately in
    the loss log so its contribution is visible.
    """
    from rdkit import Chem
    pairs = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if '>>' not in line:
                continue
            r, p = line.split('>>')[:2]
            rm, pm = Chem.MolFromSmiles(r.split('.')[0]), Chem.MolFromSmiles(p.split('.')[0])
            if rm is None or pm is None:
                continue
            pairs.append((rm, pm))
    logger.log_print(f'Reaction corpus: {len(pairs)} usable pairs from {path}')
    if not pairs:
        return None
    n_bits = env.env.n_bits
    feats = []
    for rm, pm in pairs:
        feats.append(np.concatenate([
            np.concatenate([chem.morgan_bits(rm, n_bits), chem.descriptor_block(rm)]),
            np.concatenate([chem.morgan_bits(pm, n_bits), chem.descriptor_block(pm)]),
        ]))
    return np.stack(feats).astype(np.float32)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--env', default='Mol-qed', help='Only the MDP structure is used; no rewards.')
    p.add_argument('--seed', default=0, type=int)
    p.add_argument('--device', default='cuda')
    p.add_argument('--transitions', default=200000, type=int)
    p.add_argument('--steps', default=20000, type=int)
    p.add_argument('--batch_size', default=256, type=int)
    p.add_argument('--horizon', default=3, type=int)
    p.add_argument('--arch', default='feature', choices=['feature', 'onehot'])
    p.add_argument('--lr', default=1e-4, type=float)
    p.add_argument('--wd', default=1e-4, type=float)
    p.add_argument('--zs_dim', default=512, type=int)
    p.add_argument('--za_dim', default=256, type=int)
    p.add_argument('--zsa_dim', default=512, type=int)
    p.add_argument('--hdim', default=512, type=int)
    p.add_argument('--dyn_weight', default=1.0, type=float)
    p.add_argument('--aux_weight', default=0.5, type=float)
    p.add_argument('--done_weight', default=0.1, type=float)
    p.add_argument('--rxn_weight', default=0.1, type=float)
    p.add_argument('--target_update_freq', default=250, type=int)
    p.add_argument('--reactions', default='', type=str)
    p.add_argument('--out', default='./pretrained/encoder.pt')
    p.add_argument('--log_folder', default='./logs')
    p.add_argument('--cache', default='', type=str, help='Cache the rollout dataset here.')
    args = p.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() and args.device == 'cuda' else 'cpu')
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    logger = utils.Logger(f'{args.log_folder}/pretrain+{args.arch}+{args.seed}.txt')
    logger.title(f'MSc.Q encoder pretraining ({args.arch}) on {args.env}')
    logger.log_print(vars(args))

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    library = chem.FragmentLibrary()
    # Budget 0 so an accidental oracle call is visible rather than silently billed.
    env = env_preprocessing.Env(args.env, args.seed, hp={}, oracle_budget=1, library=library)

    if args.cache and os.path.exists(args.cache):
        d = np.load(args.cache)
        states, actions, dones = d['states'], d['actions'], d['dones']
        logger.log_print(f'Loaded {len(states)} cached windows from {args.cache}')
    else:
        logger.log_print(f'Collecting {args.transitions} random windows (horizon {args.horizon})')
        states, actions, dones = collect_rollouts(env, args.transitions, args.horizon, logger)
        if args.cache:
            os.makedirs(os.path.dirname(os.path.abspath(args.cache)), exist_ok=True)
            np.savez_compressed(args.cache, states=states, actions=actions, dones=dones)
    logger.log_print(f'Dataset: states {states.shape}, actions {actions.shape}, '
                     f'oracle calls used: {env.n_oracle_calls}')

    rxn = load_reaction_corpus(args.reactions, env, logger) if args.reactions else None

    aux_idx = torch.tensor(env.aux_indices, dtype=torch.long, device=device)
    feats = (torch.tensor(env.action_features, dtype=torch.float, device=device)
             if args.arch == 'feature' else None)
    encoder = models.Encoder(env.obs_shape[0], env.action_dim, arch=args.arch,
                             action_features=feats, num_bins=65, n_reward_heads=1,
                             n_aux=int(aux_idx.numel()), zs_dim=args.zs_dim, za_dim=args.za_dim,
                             zsa_dim=args.zsa_dim, hdim=args.hdim).to(device)
    opt = torch.optim.AdamW(encoder.parameters(), lr=args.lr, weight_decay=args.wd)
    import copy
    target = copy.deepcopy(encoder)

    # A learned "reaction direction" vector for the optional corpus term.
    rxn_vec = torch.zeros(args.zs_dim, device=device, requires_grad=True)
    rxn_opt = torch.optim.AdamW([rxn_vec], lr=args.lr)

    states_t = torch.tensor(states, device=device)
    actions_t = torch.tensor(actions, device=device)
    dones_t = torch.tensor(dones, device=device)
    rxn_t = torch.tensor(rxn, device=device) if rxn is not None else None
    n = states_t.shape[0]
    obs_dim = env.obs_shape[0]

    t0 = time.time()
    for step in range(args.steps):
        if step % args.target_update_freq == 0:
            target.load_state_dict(encoder.state_dict())

        idx = torch.randint(0, n, (args.batch_size,), device=device)
        s = states_t[idx]          # [B, horizon+1, obs]
        a = actions_t[idx]         # [B, horizon]
        d = dones_t[idx]           # [B, horizon]

        with torch.no_grad():
            tgt_zs = target.zs(s[:, 1:].reshape(-1, obs_dim)).reshape(args.batch_size, -1,
                                                                      args.zs_dim)
        table = encoder.action_table()
        pred_zs = encoder.zs(s[:, 0])
        prev_not_done = torch.ones(args.batch_size, 1, device=device)
        loss = 0.0
        parts = {'dyn': 0.0, 'done': 0.0}
        for k in range(args.horizon):
            pred_d, pred_zs, _ = encoder.model_all(pred_zs, action_idx=a[:, k], table=table)
            dyn = ((pred_zs - tgt_zs[:, k]) ** 2 * prev_not_done).mean()
            done = ((pred_d - d[:, k].reshape(-1, 1)) ** 2 * prev_not_done).mean()
            loss = loss + args.dyn_weight * dyn + args.done_weight * done
            parts['dyn'] += float(dyn)
            parts['done'] += float(done)
            prev_not_done = prev_not_done * (1.0 - d[:, k].reshape(-1, 1))

        zs0 = encoder.zs(s[:, 0])
        aux = F.mse_loss(encoder.aux_predict(zs0), s[:, 0].index_select(1, aux_idx))
        loss = loss + args.aux_weight * aux
        parts['aux'] = float(aux)

        if rxn_t is not None and args.rxn_weight > 0:
            ridx = torch.randint(0, rxn_t.shape[0], (args.batch_size,), device=device)
            pair = rxn_t[ridx]
            zr = encoder.zs(pair[:, :obs_dim])
            zp = encoder.zs(pair[:, obs_dim:])
            rxn_loss = F.mse_loss(zr + rxn_vec.unsqueeze(0), zp)
            loss = loss + args.rxn_weight * rxn_loss
            parts['rxn'] = float(rxn_loss)

        opt.zero_grad(set_to_none=True)
        rxn_opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if rxn_t is not None:
            rxn_opt.step()

        if (step + 1) % max(1, args.steps // 25) == 0:
            logger.log_print(f'step {step + 1}/{args.steps}  total {float(loss):.5f}  ' +
                             '  '.join(f'{k} {v:.5f}' for k, v in parts.items()) +
                             f'  [{time.time() - t0:.0f}s]')

    torch.save(encoder.state_dict(), args.out)
    meta = {
        'arch': args.arch, 'steps': args.steps, 'transitions': int(n),
        'horizon': args.horizon, 'zs_dim': args.zs_dim, 'za_dim': args.za_dim,
        'zsa_dim': args.zsa_dim, 'hdim': args.hdim, 'obs_dim': int(obs_dim),
        'action_dim': int(env.action_dim), 'n_aux': int(aux_idx.numel()),
        'oracle_calls_used': int(env.n_oracle_calls), 'env': args.env,
        'reactions': args.reactions, 'final_loss': float(loss), 'parts': parts,
        'minutes': round((time.time() - t0) / 60, 2),
    }
    utils.write_json(args.out.replace('.pt', '.json'), meta)
    logger.title(f'Saved pretrained encoder -> {args.out}')
    logger.log_print(meta)


if __name__ == '__main__':
    main()
