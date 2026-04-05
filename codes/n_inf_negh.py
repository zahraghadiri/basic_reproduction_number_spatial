import numpy as np
import networkx as nx
from collections import defaultdict

import fast_epidemic_percolation_network as fepn


def find_key_for_value(d, a):
    for key, values in d.items():
        if a in values:
            return key
    return None


def neigh_gens_calc(G, t_rate, r_rate, rng):
    A = nx.to_scipy_sparse_array(G)
    # EPN = fepn.EPN(A,
                   # lambda size: rng.exponential(scale=1 / t_rate, size=size),
                   # lambda size: rng.exponential(scale=1 / r_rate, size=size))
    EPN = fepn.EPN(A,
                   lambda size: rng.exponential(scale=1 / t_rate, size=size),
                   np.inf)
    seeds = rng.choice(
        np.array(list(G), dtype=object), size=1, replace=True
    ).tolist()
    inf_times, predecessors, sources = EPN._dijkstra(seeds, max_time=None, return_predecessors=True)

    time_dict = {i: inf_times[i] for i in range(len(inf_times))}

    gen_dict = {}
    gen_dict[seeds[0]] = 0
    current_gen = np.array(seeds)
    for i in range(1, 100):
        current_gen = (predecessors == current_gen[:, None]).nonzero()[1]
        for j in current_gen:
            gen_dict[j] = i

    nx.set_node_attributes(G,
                           {n: gen_dict.get(n, -1) for n in G.nodes()},
                           name="generation")
    nx.set_node_attributes(G,
                           {n: time_dict.get(n, -1) for n in G.nodes()},
                           name="inf_time")
    return G


def add_earlier_neighbor_count(G):
    counts = {}
    for u, d in G.nodes(data=True):
        t_u = d.get("inf_time", -1)
        if t_u >= 0:
            c = sum(
                1
                for v in G.neighbors(u)
                if 0 <= G.nodes[v].get("inf_time", -1) < t_u
            )
            counts[u] = c
        else:
            counts[u] = -1
    nx.set_node_attributes(G, counts, "earlier_neighbors")
    return G


def avg_earlier_neighbors_by_gen(G):
    sums = defaultdict(int)
    counts = defaultdict(int)
    norm_sums = defaultdict(int)
    degs = defaultdict(int)

    for u, data in G.nodes(data=True):
        g = data.get("generation", -1)
        en = data.get("earlier_neighbors", 0)
        deg = G.degree[u]
        if g > 0:  # skip uninfected if needed
            sums[g] += en
            norm_sums[g] += en / deg
            degs[g] += deg
            counts[g] += 1

    num_inf_earlier = {g: sums[g] / counts[g] for g in sums if counts[g] > 0}
    per_inf_earlier = {g: norm_sums[g] / counts[g] for g in norm_sums if counts[g] > 0}
    deg_per_g = {g: degs[g] / counts[g] for g in degs if counts[g] > 0}
    return num_inf_earlier, per_inf_earlier, deg_per_g
