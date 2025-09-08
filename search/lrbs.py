import copy
import itertools

import numpy as np
import torch

def len_obj(x):
    return x.get_length()

class LRBSSolver:
    def __init__(self, init_state, env, rollout_policy, device, beam_width, search_depth=10,
                 n_children=100, selection='best', criterion='obj', augmented_init=False, obj=None):
        self._env = env
        self._problem_data, self._init_state = init_state
        self._rollout_policy = rollout_policy
        self._beam_width = beam_width
        self._search_depth = search_depth
        self._device = device
        self._n_features = self._env.n_features()

        self._obj = obj
        if obj is None:
            self._obj = len_obj

        self._n_children = n_children
        self._selection = selection

        self._beam_best_solutions = copy.deepcopy(self._init_state.best_tree)
        self._beam_best_values = torch.min(self._obj(self._beam_best_solutions))
        self._beam_solutions = None

        self._step_i = 0

        self._cum_rews = None
        self._criterion = criterion

        self._augmented_init = augmented_init
        self._initialize_beam()

    def solve(self, n_steps):
        self._step_i = 0
        while self._step_i < n_steps:
            self._beam_search()
            self._step_i += self._search_depth

        return self._beam_best_values, self._beam_best_solutions

    def _get_child_acts(self, states, n_children):
        state_actions = self._env.neighbors_features(self._problem_data, states)
        #_, values = self._rollout_policy(state_actions, ret_values=True)
        _, values = self._rollout_policy(state_actions, ret_probs=True)

        acts = torch.topk(values, n_children, largest=True, dim=-1)[1]

        return acts

    def _update_best(self, state):
        state_value = self._obj(state.current_tree)
        best_value = torch.min(state_value)
        best_args = torch.argmin(state_value)

        improved_best = best_value < self._beam_best_values
        self._beam_best_solutions = copy.deepcopy(state.current_tree._trees[best_args]) if improved_best else self._beam_best_solutions
        self._beam_best_values = best_value if improved_best else self._beam_best_values

    def _update_beam(self, states, rews, cum_rews, obj_vals):

        if self._criterion == 'reward':
            tot_rew = cum_rews + rews
            sort_args = torch.argsort(tot_rew, descending=False)
            self._cum_rews = tot_rew[sort_args]
        else:
            sort_args = torch.argsort(obj_vals, descending=False)

        self._beam_solutions.current_tree.set_trees(np.take(states.current_tree._trees, sort_args.tolist())[:self._beam_width])
        self._obj_vals = self._obj(self._beam_solutions.current_tree)

    def _initialize_beam(self):
        if self._augmented_init:
            actions = self._get_child_acts(self._init_state, 1)
            child_states = copy.deepcopy(self._init_state)
            self._beam_solutions = copy.deepcopy(self._init_state)

        else:
            n_children = self._n_children * self._beam_width
            actions = self._get_child_acts(self._init_state, n_children)

            child_states = copy.deepcopy(self._init_state)
            child_states.current_tree.set_trees([copy.deepcopy(self._init_state.current_tree._trees[0]) for _ in range(n_children)])

            self._beam_solutions = copy.deepcopy(self._init_state)
            self._beam_solutions.current_tree.set_trees(
                [copy.deepcopy(self._init_state.current_tree._trees[0]) for _ in range(self._beam_width)])

        child_states, rews = self._env.step(self._problem_data, child_states, actions)
        self._obj_vals = self._obj(child_states.current_tree)

        if self._criterion == 'reward':
            self._cum_rews = torch.tensor(rews)

        rollout_states, rews = self._rollout(child_states)

        self._update_beam(rollout_states, rews, self._cum_rews, self._obj_vals)

        self._beam_children = copy.deepcopy(self._init_state)
        self._beam_children.current_tree.set_trees(
            [copy.deepcopy(self._init_state.current_tree._trees[0]) for _ in range(self._beam_width*self._n_children)])

    def _rollout(self, child_states):

        cum_rews = torch.zeros(len(child_states.current_tree._trees))
        curr_state = child_states
        for step_i in range(self._search_depth):
            with torch.no_grad():
                state_actions = self._env.neighbors_features(self._problem_data, curr_state)
                actions = self._rollout_policy(state_actions)
            curr_state, rews = self._env.step(self._problem_data, curr_state, actions)
            cum_rews += rews.cpu()

            self._update_best(curr_state)

        self._obj_vals = self._obj(curr_state.current_tree)

        return curr_state, cum_rews

    def _beam_search(self):
        actions = self._get_child_acts(self._beam_solutions, self._n_children)

        child_trees = list(itertools.chain.from_iterable([[copy.deepcopy(t_i) for _ in range(self._n_children)] for t_i in self._beam_solutions.current_tree._trees]))
        self._beam_children.current_tree.set_trees(child_trees)

        self._beam_children, rews = self._env.step(self._problem_data, self._beam_children, actions.flatten())

        self._update_best(self._beam_children)

        rollout_states, rews = self._rollout(self._beam_children)

        cum_rews = self._cum_rews
        if self._criterion == 'reward':
            cum_rews = torch.repeat_interleave(self._cum_rews, self._n_children)

        self._update_beam(rollout_states, rews, cum_rews, self._obj_vals)
