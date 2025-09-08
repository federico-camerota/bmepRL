import os
import random

import numpy as np


class DataSet:

    def __init__(self, dataset_idx):
        self.mats = ['01-Primates12.txt', '200_rdpii_F81.csv']
        file_list = os.listdir('benchmarks/matrices/experiment_mats')
        self.n_files = len(file_list)
        self.name = self.mats[dataset_idx]
        self.d = np.loadtxt('DataBMEP/' + self.name)
        self.all_mats = np.array([np.loadtxt(file) for file in file_list])
        self.size = self.d.shape[0]

    def get_random_mat(self, dim):
        dim = dim if dim <= self.size else self.size
        idx = random.sample(range(self.size), k=dim)

        return self.d[idx, :][:, idx]

    def get_random_data(self, dim):
        mat = random.choice(range(self.n_files))
        dim = dim if dim <= self.all_mats[mat].shape[0] else self.all_mats[mat].shape[0]
        idx = random.sample(range(self.all_mats[mat].shape[0]), k=dim)

        return self.all_mats[mat][idx, :][:, idx]