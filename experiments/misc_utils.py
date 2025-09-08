import copy
import torch

from environments.bmep.bmep_utils import BMEPData


def validation(test_data, agent, bmep, n_steps, baselines=['random', 'bspr']):
    logs = {'init_len': [],
            'policy_len': [],
            'policy_improvement': []}

    traj_logs = {'policy_traj': []}

    for b_i in baselines:
        logs.update({f'{b_i}_len': [], f'{b_i}_improvement': []})
        traj_logs.update({f'{b_i}_traj': []})

    print('Comparing with baselines')
    for data_i in test_data:
        batch_data = BMEPData(data_i.squeeze(0))
        batch_state = bmep.reset(batch_data)
        init_state = copy.deepcopy(batch_state)
        init_len = batch_state.best_tree.get_length()

        logs['init_len'].append(init_len)

        policy_traj = [init_len]
        for step_i in range(n_steps):
            state_actions = bmep.neighbors_features(batch_data, batch_state)
            act_index = agent(state_actions.unsqueeze(0)).item()
            batch_state, reward = bmep.step(batch_data, batch_state, act_index)
            policy_traj.append(batch_state.current_tree.get_length())
        policy_len = batch_state.best_tree.get_length()

        logs['policy_len'].append(policy_len)
        logs['policy_improvement'].append(init_len - policy_len)
        traj_logs['policy_traj'].append(policy_traj)

        for b_i in baselines:
            batch_state = copy.deepcopy(init_state)
            b_traj = [init_len]
            if b_i == 'random':
                for step_i in range(n_steps):
                    state_actions = bmep.neighbors_features(batch_data, batch_state)
                    act_index = torch.randint(len(state_actions), (1,)).item()
                    batch_state, reward = bmep.step(batch_data, batch_state, act_index)
                    b_traj.append(batch_state.current_tree.get_length())
                b_len = batch_state.best_tree.get_length()

            elif b_i == 'bspr':
                batch_state = copy.deepcopy(init_state)
                b_len, b_traj = batch_state.current_tree.BSPR(n_steps, ret_traj=True)

            else:
                raise NotImplemented()

            logs[f'{b_i}_len'].append(b_len)
            logs[f'{b_i}_improvement'].append(init_len - b_len)
            traj_logs[f'{b_i}_traj'].append(b_traj)

    return logs, traj_logs


def batched_validation(test_data, agent, bmep, n_steps, baselines=['random', 'bspr']):
    logs = {'init_len': [],
            'policy_len': [],
            'policy_improvement': [],
            'policy_gap': []}

    traj_logs = {'policy_traj': []}

    for b_i in baselines:
        logs.update({f'{b_i}_len': [], f'{b_i}_improvement': []})
        traj_logs.update({f'{b_i}_traj': []})

    print('Comparing with baselines')
    batch_data = bmep.data_class()(test_data)
    batch_state = bmep.reset(batch_data)
    init_state = copy.deepcopy(batch_state)
    init_len = batch_state.best_tree.get_length()
    init_len_mean = init_len.mean().item()

    logs['init_len'].append(init_len_mean)

    policy_traj = [init_len_mean]
    for step_i in range(n_steps):
        state_actions = bmep.neighbors_features(batch_data, batch_state)
        act_index = agent(state_actions)
        batch_state, reward = bmep.step(batch_data, batch_state, act_index)
        policy_traj.append(batch_state.current_tree.get_length().mean().item())
    policy_len = batch_state.best_tree.get_length()
    policy_len_mean = policy_len.mean().item()

    logs['policy_len'].append(policy_len_mean)
    policy_improv = init_len - policy_len
    logs['policy_improvement'].append(init_len_mean - policy_len_mean)
    traj_logs['policy_traj'].append(policy_traj)

    for b_i in baselines:
        batch_state = copy.deepcopy(init_state)
        b_traj = [init_len_mean]
        if b_i == 'random':
            for step_i in range(n_steps):
                state_actions = bmep.neighbors_features(batch_data, batch_state)
                act_index = torch.randint(len(state_actions[0]), (len(state_actions),))
                batch_state, reward = bmep.step(batch_data, batch_state, act_index)
                b_traj.append(batch_state.current_tree.get_length().mean().item())
            b_len = batch_state.best_tree.get_length().mean().item()

        elif b_i == 'bspr':
            batch_state = copy.deepcopy(init_state)
            b_len, b_traj = batch_state.current_tree.BSPR(n_steps, ret_traj=True)
            b_improv = init_len - b_len
            logs[f'policy_gap'].append(((b_improv - policy_improv) / b_improv).mean().item()*100)
            b_len = b_len.mean().item()
            b_traj = b_traj.mean(0)

        else:
            raise NotImplemented()

        logs[f'{b_i}_len'].append(b_len)
        logs[f'{b_i}_improvement'].append(init_len - b_len)
        traj_logs[f'{b_i}_traj'].append(b_traj)

    return logs, traj_logs
