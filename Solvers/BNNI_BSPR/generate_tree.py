import random

import networkx as nx
import matplotlib.pyplot as plt
import numpy as np
import scipy





n = 6
edges = [(0, n), (1, n), (2, n)]

for i in range(3, n):
    u, v = random.choice(list(edges))
    edges.remove((u, v))
    edges.append((i, n + i - 2))
    edges.append((u, n + i - 2))
    edges.append((v, n + i - 2))

adj = np.zeros((2*n - 2, 2*n - 2), dtype=int)
for idx in edges:
    adj[idx[0], idx[1]] = adj[idx[1], idx[0]] =1

h = nx.from_numpy_array(adj)
nx.draw(h, with_labels=True)
plt.show()

np.savetxt('matrix.txt', adj)

