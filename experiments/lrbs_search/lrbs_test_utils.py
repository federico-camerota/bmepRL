import copy
import itertools
import time
import numpy as np
import torch

from torch.utils.data import TensorDataset, DataLoader

from Solvers.FastME.fast_me import FastMeSolver
from Solvers.PhyloES.phyloes import PhyloES
from search.adaptive_lrbs import AdaptiveLRBSSolver
from search.lrbs import LRBSSolver


def save_results(name, lens, elapsed_time):
    a = torch.ones(len(lens) + 1)
    a[0] = elapsed_time
    a[1:] = torch.tensor(lens)
    torch.save(a, name)


def test_phyloes(instances):
    phyloes = [PhyloES(instance_i.numpy()) for instance_i in instances]
    tic = time.time()
    a = [p_i.solve() for p_i in phyloes]
    phyloes_len = np.array([p_i.obj_val for p_i in phyloes])
    toc = time.time()

    return phyloes_len, toc - tic


def test_fastme(instances):
    fastme = [FastMeSolver(instance_i.numpy()) for instance_i in instances]
    tic = time.time()
    a = [f_i.solve_all_flags() for f_i in fastme]
    fastme_len = np.array([f_i.obj_val for f_i in fastme])
    methods = [f_i.method for f_i in fastme]
    print(methods)
    toc = time.time()

    return fastme_len, toc - tic


def test_bspr_ml(instances, init_t, n_acts=None):
    tic = time.time()
    ll = []
    for instance_i, init_t_i in zip(instances, init_t):
        current_tree = init_t_i
        best_tree = copy.deepcopy(init_t_i)
        best_ll, _ = instance_i.get_likelihood(best_tree)
        improved = True

        while improved:
            actions, feats = current_tree.compute_features_cpp()
            best_n_actions = torch.argsort(feats[..., 7], axis=-1)[:n_acts]
            improved = False
            for i in best_n_actions:
                a_i = actions[i]
                t = copy.deepcopy(current_tree)
                t.apply_SPR_move(tuple(a_i[:2].cpu().tolist()), tuple(a_i[2:].cpu().tolist()))
                t_ll, _ = instance_i.get_likelihood(t)

                if t_ll > best_ll:
                    best_tree = t
                    best_ll = t_ll
                    improved = True

            current_tree = best_tree

        ll.append(best_ll)

    toc = time.time()
    return np.array(best_ll), toc - tic


def test_bspr(init_s):
    tic = time.time()
    bspr_len = init_s.current_tree.BSPR()
    toc = time.time()

    return bspr_len, toc - tic


def test_sample_bspr(init_s, n_steps, bmep, problem_data):
    r_state = copy.deepcopy(init_s)
    temp = 0.000001
    tic = time.time()
    for step_i in range(n_steps):
        feats = bmep.neighbors_features(problem_data, r_state)
        probs = torch.softmax((1 - feats[..., 7]) / temp, dim=-1)
        act = torch.multinomial(probs, num_samples=1).squeeze(-1)
        r_state, _ = bmep.step(problem_data, r_state, act)
    sample_bspr_best = r_state.best_tree.get_length()
    toc = time.time()

    return sample_bspr_best, toc - tic


def test_fair_bspr(instances, n_reps, bmep):
    fair_bspr_state = bmep.reset(bmep.data_class()(torch.repeat_interleave(instances, n_reps, dim=0)))
    tic = time.time()
    fair_bspr_len = np.min(fair_bspr_state.current_tree.BSPR().reshape((-1, n_reps)), axis=-1)
    toc = time.time()

    return fair_bspr_len, toc - tic


def test_policy_rollout(agent, init_s, n_steps, bmep, problem_data):
    agent.to_eval()
    r_state = copy.deepcopy(init_s)
    tic = time.time()
    for step_i in range(n_steps):
        act = agent(bmep.neighbors_features(problem_data, r_state))
        r_state, _ = bmep.step(problem_data, r_state, act)
    rollout_best = r_state.best_tree.get_length()
    toc = time.time()

    return rollout_best, toc - tic


def test_augmented_rollout(agent, train_cfg, bmep, instances, n_reps, n_steps, problem_data):
    cheap_exp_len = torch.zeros(train_cfg['n_instances'])
    agent.to_eval()
    tic = time.time()
    for b_i in range(train_cfg['n_instances'] // train_cfg['batch_size']):
        r_state = bmep.reset(bmep.data_class()(
            torch.repeat_interleave(instances[b_i * train_cfg['batch_size']:(b_i + 1) * train_cfg['batch_size']],
                                    n_reps, dim=0)))
        for step_i in range(n_steps):
            act = agent(bmep.neighbors_features(problem_data, r_state))
            r_state, _ = bmep.step(problem_data, r_state, act)
        rollout_best = r_state.best_tree.get_length()
        rollout_best = torch.min(rollout_best.reshape((-1, n_reps)), dim=-1)[0]
        cheap_exp_len[b_i * train_cfg['batch_size']:(b_i + 1) * train_cfg['batch_size']] = rollout_best

    toc = time.time()

    return cheap_exp_len, toc - tic


def init_memory(batch_size, n_steps, n_taxa, env, device):
    n2_training_taxa = 2 * n_taxa
    n_sa = (n2_training_taxa - 6) * (n2_training_taxa - 7)

    memory_size = n_steps
    memory_shape = (memory_size, batch_size)

    sa_memory = torch.zeros(*memory_shape, n_sa,
                            env.n_features(), device=device)
    a_memory = torch.zeros(*memory_shape, 1,
                           device=device)
    r_memory = torch.zeros(*memory_shape, 1,
                           device=device)
    gt_memory = torch.zeros(*memory_shape, 1,
                            device=device)

    return sa_memory, a_memory, r_memory, gt_memory


def train(adaptive_lrbs_cfg, rollout_policy, memory, optimizer):
    sa_memory, a_memory, r_memory, gt_memory = memory
    for train_epoch_i in range(adaptive_lrbs_cfg['train_epochs']):
        train_dset = TensorDataset(a_memory.flatten(0, 1),
                                   sa_memory.flatten(0, 1),
                                   gt_memory.flatten(0, 1),
                                   r_memory.flatten(0, 1))
        train_dataloader = DataLoader(train_dset, batch_size=adaptive_lrbs_cfg['batch_size'],
                                      shuffle=True)
        for batch in train_dataloader:
            batch_acts, batch_sa, batch_gt, batch_r = batch

            _, act_ll, entropies, act_probs = rollout_policy(batch_sa, act_in=batch_acts, ret_ll=True,
                                                             ret_entropy=True,
                                                             ret_probs=True)

            selected_act_ll = torch.gather(act_ll, dim=-1, index=batch_acts.long())
            batch_adv = batch_r
            loss = -(selected_act_ll * batch_adv.detach())
            loss = loss.mean()

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(rollout_policy.parameters(), max_norm=1)

            optimizer.step()


def test_adaptive_augmented_rollout(adaptive_lrbs_cfg, agent, train_cfg, bmep, instances, n_reps, search_depth, n_steps,
                                    problem_data, device):
    n_taxa = len(instances[0][0])
    sa_memory, a_memory, r_memory, gt_memory = init_memory(train_cfg['batch_size'], search_depth, n_taxa, bmep, device)

    optimizer = torch.optim.Adam(agent.eas_params(), lr=adaptive_lrbs_cfg['lr'])

    cheap_exp_len = torch.zeros(train_cfg['n_instances'])
    agent.to_eval()
    tic = time.time()
    for b_i in range(train_cfg['n_instances'] // train_cfg['batch_size']):
        r_state = bmep.reset(bmep.data_class()(
            torch.repeat_interleave(instances[b_i * train_cfg['batch_size']:(b_i + 1) * train_cfg['batch_size']],
                                    n_reps, dim=0)))
        m_idx = 0
        for step_i in range(n_steps):
            sa = bmep.neighbors_features(problem_data, r_state)
            act = agent(sa)
            r_state, reward, _ = bmep.step(problem_data, r_state, act)

            sa_memory[m_idx] = sa
            a_memory[m_idx] = act.unsqueeze(-1)
            r_memory[m_idx] = reward.unsqueeze(-1)

            m_idx += 1
            if m_idx % search_depth == 0:
                gt_memory = torch.flip(
                    torch.cumsum(torch.flip(r_memory, dims=[0]),
                                 dim=0), dims=[0])
                memory = sa_memory, a_memory, r_memory, gt_memory
                train(adaptive_lrbs_cfg, agent, memory, optimizer)

                m_idx = 0

        rollout_best = r_state.best_tree.get_length()
        rollout_best = torch.min(rollout_best.reshape((-1, n_reps)), dim=-1)[0]
        cheap_exp_len[b_i * train_cfg['batch_size']:(b_i + 1) * train_cfg['batch_size']] = rollout_best

    toc = time.time()

    return cheap_exp_len, toc - tic


def test_multiple_rollout(agent, train_cfg, init_s, n_steps, bmep, n_reps, problem_data):
    fair_exp_len = torch.zeros(train_cfg['n_instances'])
    agent.to_eval()
    tic = time.time()
    for b_i in range(train_cfg['n_instances'] // train_cfg['batch_size']):
        r_state = copy.deepcopy(init_s)
        rep_trees = list(itertools.chain.from_iterable([[copy.deepcopy(t_i) for _ in range(n_reps)] for t_i in
                                                        r_state.current_tree._trees[
                                                        b_i * train_cfg['batch_size']:(b_i + 1) * train_cfg[
                                                            'batch_size']]]))
        r_state.current_tree.set_trees(copy.deepcopy(rep_trees))
        r_state.best_tree.set_trees(copy.deepcopy(rep_trees))
        r_state.init_tree.set_trees(copy.deepcopy(rep_trees))
        for step_i in range(n_steps):
            act = agent(bmep.neighbors_features(problem_data, r_state))
            r_state, _ = bmep.step(problem_data, r_state, act)
        rollout_best = r_state.best_tree.get_length()
        rollout_best = torch.min(rollout_best.reshape((-1, n_reps)), dim=-1)[0]
        fair_exp_len[b_i * train_cfg['batch_size']:(b_i + 1) * train_cfg['batch_size']] = rollout_best
    toc = time.time()

    return fair_exp_len, toc - tic


def test_lrbs(init_state, bmep, agent, device, b_width, s_depth, n_children, n_steps):
    lrbs_lens = []
    tic = time.time()
    for t_i in init_state[1].current_tree._trees:
        lrbs_state = copy.deepcopy(init_state[1])

        lrbs_state.current_tree.set_trees([t_i])
        lrbs_state.best_tree.set_trees([t_i])
        lrbs_state.init_tree.set_trees([t_i])

        lrbs_state = (init_state[0], lrbs_state)
        lrbs = LRBSSolver(lrbs_state, bmep, agent, device, b_width, s_depth, n_children)
        best_val, best_sol = lrbs.solve(n_steps)
        lrbs_lens.append(best_val)

    lrbs_lens = np.array(lrbs_lens)
    toc = time.time()

    return lrbs_lens, toc - tic


def test_augmented_lrbs(instances, n_reps, init_state, bmep, agent, device, b_width, s_depth, n_children, n_steps):
    lrbs_lens = []
    tic = time.time()
    for instance_i in instances:
        lrbs_state = bmep.reset(bmep.data_class()(
            torch.repeat_interleave(
                instance_i.unsqueeze(0), n_reps, dim=0)))

        lrbs_state = (init_state[0], lrbs_state)
        lrbs = LRBSSolver(lrbs_state, bmep, agent, device, b_width, s_depth, n_children, augmented_init=True)
        best_val, best_sol = lrbs.solve(n_steps)
        lrbs_lens.append(best_val)

    lrbs_lens = np.array(lrbs_lens)
    toc = time.time()

    return lrbs_lens, toc - tic


def test_adaptive_lrbs(init_state, bmep, agent, device, b_width, s_depth, n_children, n_steps, adaptive_lrbs_cfg, ret_sols=False):
    lrbs_lens = []
    lrbs_sols = []
    tic = time.time()
    for t_i in init_state[1].current_tree._trees:
        lrbs_state = copy.deepcopy(init_state[1])
        lrbs_state.current_tree.set_trees([t_i])
        lrbs_state.best_tree.set_trees([t_i])
        lrbs_state.init_tree.set_trees([t_i])

        lrbs_state = (init_state[0], lrbs_state)
        lrbs = AdaptiveLRBSSolver(adaptive_lrbs_cfg, lrbs_state, bmep, agent, device, b_width, s_depth, n_children)
        best_val, best_sol = lrbs.solve(n_steps)
        lrbs_lens.append(best_val)
        lrbs_sols.append(best_sol)

        agent.reset_eas()

    lrbs_lens = np.array(lrbs_lens)
    toc = time.time()

    ret = [lrbs_lens, toc - tic]
    if ret_sols:
        ret = [best_sol] + ret

    return ret


def test_augmeneted_adaptive_lrbs(instances, n_reps, init_state, bmep, agent, device, b_width, s_depth, n_children,
                                  n_steps, adaptive_lrbs_cfg):
    lrbs_lens = []
    tic = time.time()
    for instance_i in instances:
        lrbs_state = bmep.reset(bmep.data_class()(
            torch.repeat_interleave(
                instance_i.unsqueeze(0), n_reps, dim=0)))

        lrbs_state = (init_state[0], lrbs_state)
        lrbs = AdaptiveLRBSSolver(adaptive_lrbs_cfg, lrbs_state, bmep, agent, device, b_width, s_depth, n_children,
                                  augmented_init=True)
        best_val, best_sol = lrbs.solve(n_steps)
        lrbs_lens.append(best_val)

        agent.reset_eas()

    lrbs_lens = np.array(lrbs_lens)
    toc = time.time()

    return lrbs_lens, toc - tic
