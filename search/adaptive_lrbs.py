import torch
from torch.utils.data import TensorDataset, DataLoader

from search.lrbs import LRBSSolver


class AdaptiveLRBSSolver(LRBSSolver):
    def __init__(self, cfg, init_state, env, rollout_policy, device, beam_width, search_depth=10, n_children=100,
                 selection='best', criterion='obj', augmented_init=False, obj=None):

        self._n_taxa = cfg['n_taxa']
        self._batch_size = cfg['batch_size']
        self._train_epochs = cfg['train_epochs']
        self._lr = cfg['lr']
        self._optimizer = torch.optim.Adam(rollout_policy.eas_params(), lr=self._lr)

        super().__init__(init_state, env, rollout_policy, device, beam_width, search_depth, n_children, selection,
                         criterion, augmented_init, obj)


    def __init_memory(self, n_children):
        self._memory_size = self._search_depth
        memory_shape = (self._memory_size, n_children)
        n2_training_taxa = 2 * self._n_taxa
        n_sa = (n2_training_taxa - 6) * (n2_training_taxa - 7)  # + (n2_training_taxa-6)*3

        self._sa_memory = torch.zeros(*memory_shape, n_sa,
                                      self._env.n_features(), device=self._device)
        self._a_memory = torch.zeros(*memory_shape, 1,
                                     device=self._device)
        self._r_memory = torch.zeros(*memory_shape, 1,
                                     device=self._device)
        self._gt_memory = torch.zeros(*memory_shape, 1,
                                      device=self._device)

    def _rollout(self, child_states):

        self.__init_memory(len(child_states.current_tree._trees))

        cum_rews = torch.zeros(len(child_states.current_tree._trees))
        curr_state = child_states
        for step_i in range(self._search_depth):
            with torch.no_grad():
                state_actions = self._env.neighbors_features(self._problem_data, curr_state)
                actions = self._rollout_policy(state_actions)
            curr_state, rews = self._env.step(self._problem_data, curr_state, actions)
            cum_rews += rews.cpu()

            self._update_best(curr_state)
            self._sa_memory[step_i] = state_actions
            self._a_memory[step_i] = actions.unsqueeze(-1)
            self._r_memory[step_i] = rews.unsqueeze(-1)

        self._obj_vals = self._obj(curr_state.current_tree)
        self._gt_memory = torch.flip(torch.cumsum(torch.flip(self._r_memory, dims=[0]), dim=0), dims=[0])

        self.__train()

        return curr_state, cum_rews

    def __train(self):
        for train_epoch_i in range(self._train_epochs):
            train_dset = TensorDataset(self._a_memory.flatten(0, 1),
                                       self._sa_memory.flatten(0, 1),
                                       self._gt_memory.flatten(0, 1),
                                       self._r_memory.flatten(0, 1))
            train_dataloader = DataLoader(train_dset, batch_size=self._batch_size,
                                          shuffle=True)
            for batch in train_dataloader:
                batch_acts, batch_sa, batch_gt, batch_r = batch

                _, act_ll, entropies, act_probs = self._rollout_policy(batch_sa, act_in=batch_acts, ret_ll=True,
                                                                       ret_entropy=True,
                                                                       ret_probs=True)

                selected_act_ll = torch.gather(act_ll, dim=-1, index=batch_acts.long())
                batch_adv = batch_r
                loss = -(selected_act_ll * batch_adv.detach())
                loss = loss.mean()

                self._optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self._rollout_policy.parameters(), max_norm=1)

                self._optimizer.step()
