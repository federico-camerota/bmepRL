import itertools
import random
import numpy as np
import torch


class DataSet:

    def __init__(self, dataset_idx):
        self.mats = ['01-Primates12.txt', '200_rdpii_F81.csv']
        self.name = self.mats[dataset_idx]
        self.d = np.loadtxt('DataBMEP/' + self.name)
        self.size = self.d.shape[0]

    def get_random_mat(self, dim):
        dim = dim if dim <= self.size else self.size
        idx = random.sample(range(self.size), k=dim)

        return self.d[idx, :][:, idx]


class BMEPDataSet:

    def __init__(self, d):
        self._d = d
        self._size = self._d.shape[0]

    def n_taxa(self):
        return self._size

    def possible_instances(self, dim):
        dim = dim if dim <= self._size else self._size
        return len(list(itertools.combinations(range(self._size), dim)))

    def random_instance(self, dim):
        dim = dim if dim <= self._size else self._size
        idx = random.sample(range(self._size), k=dim)

        return self._d[idx, :][:, idx]

    def all_instances(self, dim):
        dim = dim if dim <= self._size else self._size
        instances = []
        for idx in itertools.combinations(range(self._size), dim):
            instances.append(self._d[idx, :][:, idx].unsqueeze(0))

        return torch.cat(instances, dim=0)


