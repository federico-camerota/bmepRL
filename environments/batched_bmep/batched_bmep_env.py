from functools import partial

from environments import BMEPEnvironment
from environments.batched_bmep.batched_bmep_utils import improve_over_best_score, random_tree_init, BMEPData, BMEPState, \
    nj_tree_init
from environments.bmep.bmep_utils import spr_neighbor_features, spr_action, bmep_tree_l
from experiments.misc_utils import batched_validation


class BatchedBMEPEnvironment(BMEPEnvironment):

    def __init__(self, move_type='spr', tree_init_method='random', obj_type='bmep-l', reward_type='improve-best',
                 normalize_reward=False, rew_norm_scale=1, feat_transform=None, fixed_start=False,
                 normalize_feats=True):
        super(BatchedBMEPEnvironment, self).__init__(move_type, tree_init_method, obj_type, reward_type,
                                                     normalize_reward, rew_norm_scale, feat_transform, fixed_start,
                                                     normalize_feats)
        self._move_type = move_type
        self._data_cls = BMEPData
        self._state_cls = BMEPState

        self.validation_fn = batched_validation


        # Neighbor features
        self._neighbor_features_fn = None
        self._action_fn = None
        if self._move_type == 'spr':
            self._neighbor_features_fn = spr_neighbor_features
            self._n_features = 20
            self._action_fn = spr_action
        else:
            raise NotImplementedError()

        self._feat_transform = lambda x: x
        if feat_transform is not None:
            self._feat_transform = feat_transform

        # Tree initialization method
        self._tree_init_method = tree_init_method
        self._tree_init_fn = None
        if self._tree_init_method == 'random':
            self._tree_init_fn = random_tree_init
        elif self._tree_init_method == 'nj':
            self._tree_init_fn = nj_tree_init
        else:
            raise NotImplementedError()

        # Objective function
        self._obj_type = obj_type
        #self._obj_fn = obj_type
        if self._obj_type == 'bmep-l':
            self._obj_fn = bmep_tree_l

        # Reward fn
        self._reward_type = reward_type
        self._reward_fn = None
        if self._reward_type == 'improve-best':
            self._reward_fn = partial(improve_over_best_score,
                                      score_fn=self._obj_fn)  # anche qui ci giochiamo altre valutazioni della obj fun

        self._fixed_start = fixed_start
        self._init_tree = None

        self._normalize_reward = normalize_reward
        self._rew_norm_factor = 1
        self._rew_norm_scale = rew_norm_scale

        self._normalize_feats = normalize_feats

    def _update_state(self, problem_data, current_state, new_tree):
        new_obj_vals = self._obj_fn(problem_data, new_tree)
        best_obj_vals = self._obj_fn(problem_data, current_state.best_tree)

        improved = new_obj_vals < best_obj_vals
        current_state.best_tree.update_trees(improved, new_tree)
        current_state.current_tree = new_tree

        return current_state
