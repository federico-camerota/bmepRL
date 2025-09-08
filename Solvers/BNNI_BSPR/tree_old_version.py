import copy
import random
import sys
import time
from abc import abstractmethod
from typing import List
import torch

import networkx as nx
import numpy as np
from matplotlib import pyplot as plt


class Tree:

    def __init__(self, d=None, sorted_d=False, labels: List[str] = None):
        if sorted_d:
            self.d = d
        else:
            self.d = self.sort_d(d) if d is not None else None
        self.n_taxa = d.shape[0] if d is not None else None
        self.m = self.n_taxa * 2 - 2 if d is not None else None
        self.labels = labels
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

    @staticmethod
    def sort_d(d):
        dist_sum = np.sum(d, axis=0)
        order = np.flip(np.argsort(dist_sum))

        sorted_d = np.zeros_like(d)
        for i in order:
            for j in order:
                sorted_d[i, j] = d[order[i], order[j]]
        return sorted_d

    def get_full_tau(self, adj_mat):
        T = np.full(adj_mat.shape, self.n_taxa)
        T[adj_mat > 0] = 1
        np.fill_diagonal(T, 0)  # diagonal elements should be zero
        for i in range(adj_mat.shape[0]):
            # The second term has the same shape as T due to broadcasting
            T = np.minimum(T, T[i, :][np.newaxis, :] + T[:, i][:, np.newaxis])
        return T

    def compute_obj(self):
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

    def get_nx_graph(self):

        if self.edges:
            g = nx.Graph()
            g.add_edges_from(self.edges)
            if self.labels is not None:
                g = nx.relabel_nodes(g, dict(zip(g, self.labels)))
            return g
        else:
            return None

    def plot_phylogeny(self, node_size=1000, filename=None, show=True):

        g = self.get_nx_graph()

        if g is not None:

            nx.draw(g, node_color=['green' if node < self.n_taxa else 'red' for node in g.nodes],
                    with_labels=True, font_weight='bold', node_size=node_size)

            if show:
                plt.show()
            if filename is not None:
                plt.savefig(filename)

        else:
            print('No phylogeny')

    def get_children(self, node, parent):
        return [(node, l[1]) for l in self.subtrees if l[0] == node and l[1] != parent]

    def traverse_tree(self, head_node, tail_node, edge):
        if tail_node < self.n_taxa:
            self.subtrees[edge].append(tail_node)
        else:
            links = self.get_children(tail_node, head_node)
            for idx in links:
                self.traverse_tree(tail_node, idx, edge)
                if self.T[edge[0], tail_node] >= 2:
                    self.valid_moves[self.edge_idx[(edge[1], edge[0])], self.edge_idx[(tail_node, idx)]] = True

    def compute_tree_length(self):
        return sum(list(self.branch_length.values()))

    def compute_branch_length(self, edge):
        if edge[0] < self.n_taxa:
            a, b = self.get_children(edge[1], edge[0])
            edge = edge[1], edge[0]
            return (self.dist(edge, a) + self.dist(edge, b) - self.dist(a, b)) / 2
        elif edge[1] < self.n_taxa:
            a, b = self.get_children(edge[0], edge[1])
            return (self.dist(edge, a) + self.dist(edge, b) - self.dist(a, b)) / 2
        else:
            a, b = self.get_children(edge[0], edge[1])
            c, d = self.get_children(edge[1], edge[0])
            return ((self.dist(a, c) + self.dist(a, d) + self.dist(b, c) + self.dist(b, d)) / 4 -
                    (self.dist(a, b) + self.dist(c, d)) / 2)

    def compute_dist(self, a, b):
        if not self.dist(a, b) > 0:
            if a[1] < self.n_taxa:
                if b[1] < self.n_taxa:
                    return self.d[a[1], b[1]]

                else:
                    tail_links = self.get_children(b[1], b[0])
                    return (self.compute_dist(a, tail_links[0]) + self.compute_dist(a, tail_links[1])) / 2
            else:
                if b[1] < self.n_taxa:
                    tail_links = self.get_children(a[1], a[0])
                    return (self.compute_dist(b, tail_links[0]) + self.compute_dist(b, tail_links[1])) / 2

                else:
                    tail_links = self.get_children(b[1], b[0])
                    return (self.compute_dist(a, tail_links[0]) + self.compute_dist(a, tail_links[1])) / 2
        else:
            return self.dist(a, b)

    def traverse_and_compute_dist(self, a, b, top_dist):
        tail_links = self.get_children(b[1], b[0])
        top_dist += 1
        for tail in tail_links:
            dist = self.compute_dist(a, tail)
            self.subtree_distance[self.edge_idx[a], self.edge_idx[tail]] = dist
            self.subtree_distance[self.edge_idx[tail], self.edge_idx[a]] = dist
            self.T[a[1], tail[1]] = self.T[tail[1], a[1]] = top_dist
            self.traverse_and_compute_dist(a, tail, top_dist)

    def dist(self, a, b):
        return self.subtree_distance[self.edge_idx[a], self.edge_idx[b]]

    def length(self, edge):
        if edge in self.edges:
            return self.branch_length[edge]
        else:
            return self.branch_length[(edge[1], edge[0])]

    def copy(self):
        tree = Tree(self.d)
        tree.edges = copy.deepcopy(self.edges)
        tree.subtrees = tree.edges + [(e[1], e[0]) for e in self.edges]
        tree.T = np.zeros((self.m, self.m), dtype=int)
        return tree

    def traverse_and_count(self, edge, max_length, n_leafs, total_length):
        children = self.get_children(edge[1], edge[0])
        total_length += self.length(edge)
        if self.length(edge) > max_length:
            max_length = self.length(edge)
        for child in children:
            n_leafs, max_length, total_length = self.traverse_and_count(child, max_length, n_leafs, total_length)
        if not children:
            n_leafs += 1
        return n_leafs, max_length, total_length

    def analyse_subtree(self, edge):
        max_length = -1000
        n_leafs = 0
        total_length = 0
        return self.traverse_and_count(edge, max_length, n_leafs, total_length)

    def traverse_spr(self, a, c, d, b_0, next_c, branch_dist, step, a_info, b_info, old_tree_length, dist_ab, dist_bc):
        step += 1
        children = self.get_children(d[1], d[0])

        new_length = old_tree_length + ((dist_bc + self.dist(a, d)) - (dist_ab + self.dist(c, d))) / 4

        t = self.copy()
        pruned, child_1, child_2 = t.apply_SPR_move(a, d)
        t.set_values()
        # t.plot_phylogeny()

        branch_dist += self.length(d)
        self.features[(a, d)] = [self.tree_length, self.max_branch_length,
                                  self.length(a), self.length(d),
                                  step - 1, branch_dist]
        # print(step, a, d, t.compute_obj(), new_length)
        c_info = self.analyse_subtree(c)
        d_info = self.analyse_subtree(d)
        self.features[(a, d)] += [t.length(pruned), t.compute_obj(), *a_info, *b_info, *c_info, *d_info]

        new_dist_ab = (dist_ab + self.dist(a, c)) / 2
        for i, d_new in enumerate(children):
            c_new = children[1 if i == 0 else 0]
            new_dist_bc = (self.dist(next_c, c_new) - self.dist(a, c_new) * self.np_powers[step + 1]
                           + self.dist(b_0, c_new) * self.np_powers[step + 1])
            new_next_c = d_new[1], d_new[0]
            self.traverse_spr(a, c_new, d_new, b_0, new_next_c, branch_dist, step, a_info, b_info, new_length, new_dist_ab, new_dist_bc)

    def compute_features(self):
        step = 0
        for a in self.subtrees:
            if not a[0] < self.n_taxa:
                tail_links = self.get_children(a[0], a[1])
                for i, tail in enumerate(tail_links):
                    if not tail[1] < self.n_taxa:
                        children = self.get_children(tail[1], tail[0])
                        b = tail_links[1 if i == 0 else 0]
                        b_0 = b
                        for j, d in enumerate(children):
                            c = children[1 if j == 0 else 0]
                            old_dist_ab = self.dist(a, b)
                            old_dist_bc = self.dist(b, c)
                            branch_dist = self.length(tail)
                            a_info = self.analyse_subtree(a)
                            b_info = self.analyse_subtree(b)
                            next_c = d[1], d[0]
                            self.traverse_spr(a, c, d, b_0, next_c, branch_dist, step, a_info, b_info, self.tree_length, old_dist_ab, old_dist_bc)

    def traverse_spr_new(self, a, c, d, b_0, next_c, branch_dist, step, a_info, b_info, old_tree_length, dist_ab, dist_bc):
        step += 1
        children = self.get_children(d[1], d[0])
        new_length = old_tree_length + ((dist_bc + self.dist(a, d)) - (dist_ab + self.dist(c, d))) / 4

        branch_dist += self.length(d)
        self.features[(a, d)] = [self.tree_length, self.max_branch_length,
                                  self.length(a), self.length(d),
                                  step - 1, branch_dist]
        c_info = self.analyse_subtree(c)
        d_info = self.analyse_subtree(d)
        self.features[(a, d)] += [dist_bc, new_length, *a_info, *b_info, *c_info, *d_info]

        new_dist_ab = (dist_ab + self.dist(a, c)) / 2
        for i, d_new in enumerate(children):
            c_new = children[1 if i == 0 else 0]
            new_dist_bc = (self.dist(next_c, c_new) - self.dist(a, c_new) * self.np_powers[step + 1]
                           + self.dist(b_0, c_new) * self.np_powers[step + 1])
            new_next_c = d_new[1], d_new[0]
            self.traverse_spr_new(a, c_new, d_new, b_0, new_next_c, branch_dist, step, a_info, b_info, new_length, new_dist_ab, new_dist_bc)

    def compute_features_new(self):
        step = 0
        for a in self.subtrees:
            if not a[0] < self.n_taxa:
                tail_links = self.get_children(a[0], a[1])
                for i, tail in enumerate(tail_links):
                    if not tail[1] < self.n_taxa:
                        children = self.get_children(tail[1], tail[0])
                        b = tail_links[1 if i == 0 else 0]
                        b_0 = b
                        for j, d in enumerate(children):
                            c = children[1 if j == 0 else 0]
                            old_dist_ab = self.dist(a, b)
                            old_dist_bc = self.dist(b, c)
                            branch_dist = self.length(tail)
                            a_info = self.analyse_subtree(a)
                            b_info = self.analyse_subtree(b)
                            next_c = d[1], d[0]
                            self.traverse_spr_new(a, c, d, b_0, next_c, branch_dist, step, a_info, b_info,
                                                  self.tree_length, old_dist_ab, old_dist_bc)


    def set_values(self):
        self.edge_idx = dict(zip([tuple(edge) for edge in self.subtrees], range(len(self.subtrees))))
        self.subtree_distance = np.zeros((len(self.subtrees), len(self.subtrees)))
        for edge in self.edges:
            if edge[0] < self.n_taxa:
                edge = edge[1], edge[0]
            edge_b = edge[1], edge[0]
            dist = self.compute_dist(edge, edge_b)
            self.subtree_distance[self.edge_idx[edge], self.edge_idx[edge_b]] = dist
            self.subtree_distance[self.edge_idx[edge_b], self.edge_idx[edge]] = dist
            self.T[edge[0], edge[1]] = self.T[edge[1], edge[0]] = 1
            self.traverse_and_compute_dist(edge, edge_b, 1)
            self.traverse_and_compute_dist(edge_b, edge, 1)

        for edge in self.edges:
            self.branch_length[edge] = self.compute_branch_length(edge)

        self.tree_length = self.compute_tree_length()
        self.max_branch_length = max(self.branch_length.values())

    def apply_SPR_move(self, pruned, regrafted):
        children = self.get_children(pruned[0], pruned[1])
        self.edges.remove(children[0] if children[0] in self.edges else (children[0][1], children[0][0]))
        self.edges.remove(children[1] if children[1] in self.edges else (children[1][1], children[1][0]))
        new_pruned = (children[0][1], children[1][1]) if children[0][1] < children[1][1] else (children[1][1], children[0][1])
        self.edges.append(new_pruned)

        self.edges.remove(regrafted if regrafted in self.edges else (regrafted[1], regrafted[0]))
        child_1 = (pruned[0], regrafted[0]) if pruned[0] < regrafted[0] else (regrafted[0], pruned[0])
        self.edges.append(child_1)
        child_2 = (pruned[0], regrafted[1]) if pruned[0] < regrafted[1] else (regrafted[1], pruned[0])
        self.edges.append(child_2)

        self.subtrees = self.edges + [(e[1], e[0]) for e in self.edges]
        return new_pruned, child_1, child_2

    def BSPR(self):
        tree = self
        min_length, min_key, improved = self.tree_length, None, True
        while improved:
            improved = False
            tree = self.copy()
            tree.set_values()
            tree.compute_features_new()
            for key in self.features.keys():
                if self.features[key][7] < min_length:
                    min_length = self.features[key][7]
                    min_key = key
                    improved = True

            if improved:
                tree = self.copy()
                tree.apply_SPR_move(min_key[0], min_key[1])
                tree.set_values()

        return tree


class TrainingTree:
    def __init__(self, d):
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.initial_tree = Tree(d)
        self.initial_tree.set_random_tree()
        self.initial_tree.set_values()
        self.initial_tree.compute_features()
        self.initial_length = self.initial_tree.tree_length
        self.features_idx = (
            dict(zip(range(len(self.initial_tree.features.keys())), self.initial_tree.features.keys())))
        self.current_tree = self.initial_tree

    def reset(self):
        reward = 0
        return torch.tensor(list(self.current_tree.features.values()), device=self.device, dtype=torch.float), reward

    def action(self, action_idx: int):
        t = self.current_tree.copy()
        pruned, regrafted = self.features_idx[action_idx]
        t.apply_SPR_move(pruned, regrafted)
        t.set_values()
        t.compute_features()
        self.features_idx = (
            dict(zip(range(len(t.features.keys())), t.features.keys())))
        self.current_tree = t
        reward = self.initial_tree.tree_length - self.current_tree.tree_length
        return torch.tensor(list(self.current_tree.features.values()), device=self.device, dtype=torch.float), reward



