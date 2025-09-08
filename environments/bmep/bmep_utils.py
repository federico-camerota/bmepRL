import os
from dataclasses import dataclass

import numpy as np
import random
import torch

from environments.bmep.tree import TrainingTree
from environments.bmep.bmep_data import BMEPDataSet


@dataclass
class BMEPTree:
    adj: torch.Tensor
    tau: torch.Tensor


@dataclass
class BMEPState:
    init_tree: TrainingTree
    best_tree: TrainingTree  # BMEPTree
    current_tree: TrainingTree  # BMEPTree


@dataclass
class BMEPData:
    dist: torch.Tensor


def spr_neighbor_features(problem_data, current_state, normalize=False):
    return current_state.current_tree.get_features(normalize)


def spr_action(problem_data, current_state, action):
    current_state.current_tree.action(action)
    return current_state.current_tree


def random_tree_init(problem_data):
    return TrainingTree(problem_data.dist.numpy())  # don't like this


def nj_tree_init(problem_data):
    return TrainingTree(problem_data.dist.numpy(), init_method='nj')


def bmep_tree_l(problem_data, tree):
    return tree.get_length()


def improve_over_best_score(problem_data, current_state, new_state, score_fn, norm_factor=1, norm_scale=1):
    new_state_score = score_fn(problem_data, current_state.best_tree) - score_fn(problem_data, new_state)
    new_state_score = (new_state_score / norm_factor) * norm_scale
    return torch.maximum(new_state_score, torch.zeros_like(new_state_score))


def read_bmep_dataset(data_dir, dataset_file):
    d = np.loadtxt(os.path.join(data_dir, dataset_file))
    d = torch.from_numpy(d)
    return BMEPDataSet(d)


def dataset_partition(bmep_dataset, prop):
    n1 = int(bmep_dataset.n_taxa() * prop)
    n1_samples = random.sample(range(bmep_dataset.n_taxa()), n1)

    dset1, dset2 = split_dataset(bmep_dataset, n1_samples)

    return dset1, dset2, n1_samples


def split_dataset(bmep_dataset, split_set):
    n1_samples = split_set
    n2_samples = [i_i for i_i in range(bmep_dataset.n_taxa()) if i_i not in n1_samples]

    d1 = bmep_dataset._d[n1_samples, :][:, n1_samples]
    d2 = bmep_dataset._d[n2_samples, :][:, n2_samples]

    dset1 = BMEPDataSet(d1)
    dset2 = BMEPDataSet(d2)

    return dset1, dset2


def sa_feat_norm(x):
    x[:, 1:] = (x[:, 1:] - torch.mean(x[:, 1:], dim=0, keepdim=True)) / torch.mean(x[:, 1:], dim=0, keepdim=True)
    return x

def zero_bspr_len(x):
    x[..., 7] = 0
    return x
