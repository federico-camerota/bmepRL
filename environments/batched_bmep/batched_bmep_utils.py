from dataclasses import dataclass
import torch

from environments.batched_bmep.batched_bmep_tree import TrainingTree


@dataclass
class BMEPState:
    init_tree: TrainingTree
    best_tree: TrainingTree  # BMEPTree
    current_tree: TrainingTree  # BMEPTree


@dataclass
class BMEPData:
    dist: torch.Tensor


def improve_over_best_score(problem_data, current_state, new_state, score_fn, norm_factor=1, norm_scale=1):
    new_state_score = score_fn(problem_data, current_state.best_tree) - score_fn(problem_data, new_state)
    new_state_score = (new_state_score / norm_factor) * norm_scale
    return torch.maximum(new_state_score, torch.zeros_like(new_state_score))


def random_tree_init(problem_data):
    return TrainingTree(problem_data.dist.numpy())


def nj_tree_init(problem_data):
    return TrainingTree(problem_data.dist.numpy(), init_method='nj')
