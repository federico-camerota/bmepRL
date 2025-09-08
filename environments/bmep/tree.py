import random
from typing import List
import torch

import networkx as nx
import numpy as np
from matplotlib import pyplot as plt

from Solvers.BNNI_BSPR.fast_cpp import FastCpp
from environments.batched_bmep.nj_tree import nj_torch

fast_obj = FastCpp()


class Tree:

    def __init__(self, d=None, labels: List[str] = None):

        self.d, self.labels = d, labels
        self.n_taxa = d.shape[0] if d is not None else None
        self.m = self.n_taxa * 2 - 2 if d is not None else None

        self.device = "cpu"  # torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.np_powers = np.array([2 ** (-i) for i in range(self.n_taxa)]) if self.n_taxa is not None else None
        self.powers = self.np_powers

        self.solution = None
        self.obj_val = None
        self.T = None
        self.adj = None
        self.time = None
        self.subtrees = []
        self.subtrees_length = {}
        self.edges = None
        self.edge_length = None
        self.subtree_distance = None
        self.branch_length = {}
        self.valid_moves = None
        self.edge_idx = None
        self.features = {}
        self.tree_length = None
        self.max_branch_length = None

        self.bspr_steps = 0
        self.bspr_traj = []


    @staticmethod
    def sort_d(d, labels):
        dist_sum = np.sum(d, axis=0)
        order = np.flip(np.argsort(dist_sum))
        labels = labels[order] if labels is not None else None

        sorted_d = np.zeros_like(d)
        for i in order:
            for j in order:
                sorted_d[i, j] = d[order[i], order[j]]
        return sorted_d, labels

    def get_tau(self):
        return self.get_full_tau(self.adj)

    def get_full_tau(self, adj_mat):
        T = np.full(adj_mat.shape, self.n_taxa)
        T[adj_mat > 0] = 1
        np.fill_diagonal(T, 0)  # diagonal elements should be zero
        for i in range(adj_mat.shape[0]):
            # The second term has the same shape as T due to broadcasting
            T = np.minimum(T, T[i, :][np.newaxis, :] + T[:, i][:, np.newaxis])
        return T

    def compute_obj(self):
        self.adj = np.zeros_like(self.adj)
        for edge in self.edges:
            self.adj[edge[0], edge[1]] = 1
            self.adj[edge[1], edge[0]] = 1
        self.T = self.get_full_tau(self.adj)
        return np.sum(
            [self.d[i, j] * self.np_powers[self.T[i, j]] for i in range(self.n_taxa) for j in range(self.n_taxa)])

    def compute_obj_tensor(self):
        return (self.d * self.powers[self.T[:self.n_taxa, :self.n_taxa]]).sum()

    def compute_obj_val_from_adj_mat(self, adj_mat, d, n_taxa):
        T = np.full(adj_mat.shape, n_taxa)
        T[adj_mat > 0] = 1
        np.fill_diagonal(T, 0)  # diagonal elements should be zero
        for i in range(adj_mat.shape[0]):
            # The second term has the same shape as T due to broadcasting
            T = np.minimum(T, T[i, :][np.newaxis, :] + T[:, i][:, np.newaxis])
        T = T[:n_taxa, :n_taxa]
        r = range(n_taxa)
        return np.sum([d[i, j] * self.np_powers[T[i, j]] for i in r for j in r])

    def set_random_tree(self):
        edges = [(0, self.n_taxa), (1, self.n_taxa), (2, self.n_taxa)]

        for i in range(3, self.n_taxa):
            u, v = random.choice(list(edges))
            edges.remove((u, v))
            edges.append((i, self.n_taxa + i - 2))
            edges.append((u, self.n_taxa + i - 2))
            edges.append((v, self.n_taxa + i - 2))

        self.adj = np.zeros((2 * self.n_taxa - 2, 2 * self.n_taxa - 2), dtype=int)
        for idx in edges:
            self.adj[idx[0], idx[1]] = self.adj[idx[1], idx[0]] = 1
        # self.edges = np.transpose(np.nonzero(self.adj))
        self.edges = edges
        self.subtrees = self.edges + [(e[1], e[0]) for e in self.edges]
        # self.T = self.get_full_tau(self.adj)
        self.T = np.zeros((self.m, self.m), dtype=int)

    def set_nj_tree(self):
        self.edges = nj_torch(self.d)
        self.adj = np.zeros((2 * self.n_taxa - 2, 2 * self.n_taxa - 2), dtype=int)
        for idx in self.edges:
            self.adj[idx[0], idx[1]] = self.adj[idx[1], idx[0]] = 1
        self.subtrees = self.edges + [(e[1], e[0]) for e in self.edges]
        self.T = np.zeros((self.m, self.m), dtype=int)
        #self.plot_phylogeny(show=True, node_size=5)

    def set_tree_from_adj_mat(self, adj_mat):
        adj = np.triu(adj_mat)
        self.edges = []
        for i in range(self.m):
            for j in np.nonzero(adj[i])[0]:
                self.edges.append((i, j))
        self.subtrees = self.edges + [(e[1], e[0]) for e in self.edges]
        self.T = np.zeros((self.m, self.m), dtype=int)

    def get_nx_graph(self):

        if self.edges:
            g = nx.Graph()
            g.add_edges_from(self.edges)
            if self.labels is not None:
                g = nx.relabel_nodes(g, dict(zip(range(self.m), self.labels)))
            return g
        else:
            return None

    def plot_phylogeny(self, node_size=1000, filename=None, show=True):

        g = self.get_nx_graph()

        if g is not None:

            nx.draw(g, node_color=['green' if type(node)==str or node < self.n_taxa else 'red' for node in g.nodes],
                    with_labels=True, font_weight='bold', node_size=node_size)

            if show:
                plt.show()
            if filename is not None:
                plt.savefig(filename)

        else:
            print('No phylogeny')

    def get_children(self, node, parent):
        return [(node, l[1]) for l in self.subtrees if l[0] == node and l[1] != parent]

    def apply_SPR_move(self, pruned, regrafted):
        children = self.get_children(pruned[0], pruned[1])
        self.edges.remove(children[0] if children[0] in self.edges else (children[0][1], children[0][0]))
        self.edges.remove(children[1] if children[1] in self.edges else (children[1][1], children[1][0]))
        new_pruned = (children[0][1], children[1][1]) if children[0][1] < children[1][1] else (
        children[1][1], children[0][1])
        self.edges.append(new_pruned)

        self.edges.remove(regrafted if regrafted in self.edges else (regrafted[1], regrafted[0]))
        child_1 = (pruned[0], regrafted[0]) if pruned[0] < regrafted[0] else (regrafted[0], pruned[0])
        self.edges.append(child_1)
        child_2 = (pruned[0], regrafted[1]) if pruned[0] < regrafted[1] else (regrafted[1], pruned[0])
        self.edges.append(child_2)

        self.subtrees = self.edges + [(e[1], e[0]) for e in self.edges]

        self.edge_idx = dict(zip([tuple(edge) for edge in self.subtrees], range(len(self.subtrees))))
        self.adj = np.zeros((self.m, self.m), dtype=np.int32)
        for edge in self.edges:
            if edge[0] < self.n_taxa:
                edge = edge[1], edge[0]
            self.T[edge[0], edge[1]] = self.T[edge[1], edge[0]] = 1

        self.adj = np.zeros_like(self.adj)
        for edge in self.edges:
            self.adj[edge[0], edge[1]] = self.adj[edge[1], edge[0]] = 1

        return new_pruned, child_1, child_2

    def compute_features_cpp(self):
        return fast_obj.get_features_cpp(self.d, self.edges, self.n_taxa, self.m)

    def compute_branch_length_cpp(self):
        return fast_obj.get_branch_length(self.d, self.adj, self.n_taxa, self.m)

    def run_bspr(self, max_steps=10**6):
        #t = training_Tree._tree
        adjs, objs, spr_counts = fast_obj.run_BSPR(self.d.astype(np.double), self.adj.astype(dtype=np.int32),
                                                   self.n_taxa, self.m, max_steps)

        fast_obj.free_result_memory()
        return objs, spr_counts

    def save_mats(self):
        np.savetxt('Solvers/BNNI_BSPR/d_' + str(self.n_taxa) + '.txt', self.d)
        np.savetxt('Solvers/BNNI_BSPR/mat_' + str(self.n_taxa) + '.txt', self.adj)



# Molto hardcoded ma per orare rende il codice piu' pulito
def feat_normalization_fn(x, n_taxa):
    div_t_len = torch.ones(20)
    div_t_len[[0, 4, 8, 11, 14, 17]] = 0

    div_taxa = torch.zeros(20)
    div_taxa[[4, 8, 11, 14, 17]] = 1

    x[..., div_t_len == 1] = x[..., div_t_len == 1] / x[..., 0].view(*x.shape[:-1], 1)
    x[..., div_taxa == 1] = x[..., div_taxa == 1] / n_taxa

    return x


class TrainingTree:
    def __init__(self, d, device=torch.device('cuda:0' if torch.cuda.is_available() else 'cpu'), init_method='random'):
        self.device = device
        self._n_taxa = d.shape[-1]

        self._initialize_tree(d, init_method)
        self._compute_features()

    def _initialize_tree(self, d, init_method):
        self._tree = Tree(d)
        if init_method == 'random':
            self._tree.set_random_tree()
        elif init_method == 'nj':
            self._tree.set_nj_tree()

    def _compute_features(self):
        self._actions, self._features_tensor = self._tree.compute_features_cpp()
        self._tree_len = self._features_tensor[0][0].item()

    #qui si puo' poi lavorare per generalizare ed avere features diverse
    def get_features(self, normalize=False):
        return feat_normalization_fn(self._features_tensor, self._n_taxa) if normalize else self._features_tensor

    def get_length(self):
        return self._tree_len

    def action(self, action_idx: int):
        pruned, regrafted = self._actions[action_idx][:2], self._actions[action_idx][2:]
        tree = self._tree.copy()
        tree.apply_SPR_move(tuple(pruned.cpu().tolist()), tuple(regrafted.cpu().tolist()))
        self._tree = tree
        self._tree.set_values()
        self._actions, self._features_tensor = self._tree.compute_features_cpp()
        self._tree_len = self._features_tensor[0][0].item()

    def BSPR(self, max_steps=10**6, ret_steps=False, ret_traj=False):
        traj, n_steps = self.run_bspr(self, max_steps)
        bspr_len = traj[-1]

        if max_steps < 10**6:
            full_traj = np.ones(max_steps + 1) * bspr_len
            full_traj[:n_steps] = traj

        out = []
        out += [n_steps] if ret_steps else []
        out += [full_traj] if ret_traj else []

        if len(out) > 0:
            return bspr_len, *out

        return bspr_len




