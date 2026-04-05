import math
import itertools

import numpy as np
import networkx as nx
from scipy.special import binom, comb

import fast_epidemic_percolation_network as fepn
import homogeneous_spatial_networks as hsn


def distance(x, y):
    return np.abs(x - y)


def iso_graphs_prob(num_neighs, n_rep, r=1):

    iso_graphs = {}
    for i in range(n_rep):
        counter = False
        G = nx.Graph()
        G.add_edges_from([(0, j) for j in range(1, num_neighs + 1)])
        node_pos = np.random.uniform(-1 * r, r, num_neighs)

        for n1 in range(1, num_neighs + 1):
            for n2 in range(n1 + 1, num_neighs + 1):
                if distance(node_pos[n1 - 1], node_pos[n2 - 1]) <= r:
                    G.add_edge(n1, n2)

        for graph in iso_graphs.keys():
            if nx.is_isomorphic(G, graph):
                iso_graphs[graph] += 1
                counter = True
                break
        if not (counter):
            iso_graphs[G] = 1

    return {
        key: np.round(value / n_rep, 3)
        for key, value in iso_graphs.items()
        if np.round(value / n_rep, 3) > 0
    }


def iso_graphs_config(num_neighs, p, n_rep, rng):

    iso_graphs = {}
    for i in range(n_rep):
        counter = False
        G = nx.Graph()
        G.add_edges_from([(0, j) for j in range(1, num_neighs + 1)])

        for n1 in range(1, num_neighs + 1):
            for n2 in range(n1 + 1, num_neighs + 1):
                if rng.random() <= p:
                    G.add_edge(n1, n2)

        for graph in iso_graphs.keys():
            if nx.is_isomorphic(G, graph):
                iso_graphs[graph] += 1
                counter = True
                break
        if not (counter):
            iso_graphs[G] = 1

    return {
        key: np.round(value / n_rep, 3)
        for key, value in iso_graphs.items()
        if np.round(value / n_rep, 3) > 0
    }


def generate_unique_canonical_adjacencies(n, p):

    variable_positions = np.array([(i, j) for i in range(1, n) for j in range(i + 1, n)])
    num_variables = len(variable_positions)
    
    base_adj = np.zeros((n, n), dtype=np.uint8)
    base_adj[0, 1:] = 1
    base_adj[1:, 0] = 1
    
    iso_graphs = {}

    rows, cols = variable_positions[:, 0], variable_positions[:, 1]
    
    for bits in itertools.product([0, 1], repeat=num_variables):
        adj = base_adj.copy()
        adj[rows, cols] = bits
        adj[cols, rows] = bits
        
        G = nx.from_numpy_array(adj)
        conn_comb = np.sum(np.triu(adj)) - n + 1
        all_comb= comb(n-1, 2, exact=True)
        prob = np.power(p, conn_comb)*np.power(1-p, all_comb - conn_comb)
        counter = False
        for graph in iso_graphs.keys():
            if nx.is_isomorphic(G, graph):
                iso_graphs[graph] += prob
                counter = True
                break
        if not (counter):
            iso_graphs[G] = prob
    return iso_graphs


def seq1(p, f):
    return sum([comb(f, m) * p**m * (1 - p) ** (f - m) / (1 + m) for m in range(f + 1)])


def seq2(k, i, n, f):
    a = comb(k, f)
    b = comb(n - 1 - k, i - 1 - f)
    c = comb(n - 1, i - 1)
    return a * b / c


def seq3(i, n, p):
    a = 1
    for j in range(i):
        a *= p / (1 + (n - i + j) * p)
    return a * math.factorial(n) / math.factorial(n - i)


def calculate_r_0_adj_p(g, p, n):
    A = nx.adjacency_matrix(g, nodelist=np.arange(len(g))).toarray()
    y = np.dot(A, A)[0, :]
    r_0 = 0
    for x in range(1, n + 1):
        sum2 = 0
        for i in range(1, n + 1):
            sum1 = sum([seq2(y[x], i, n, f) * seq1(p, f) for f in range(y[x] + 1)])
            sum2 += seq3(i, n, p) * sum1 / n
        r_0 += sum2
    return r_0


def calculate_r_0_adj(g):
    A = nx.adjacency_matrix(g, nodelist=np.arange(len(g))).toarray()
    x = np.dot(A, A)[0, :]
    r_0 = 0
    for i in range(1, len(x)):
        r_0 += 1 / (1 + x[i]) * (sum([1 / (1 + k) for k in range(1 + x[i])]))
    return r_0


def avg_r_0(num_neighs, n_rep, r=1, p=1, graphs=None):
    if graphs is None:
        graphs = iso_graphs_prob(num_neighs, n_rep, r=r)
    r_0_list = []

    for g in graphs.keys():
        # r_graph = calculate_r_0_adj(g)
        r_graph = calculate_r_0_adj_p(g, p, num_neighs)
        r_0_list.append(r_graph)
    probs = list(graphs.values())
    return sum([probs[i] * r_0_list[i] for i in range(len(probs))])

def avg_r_0_conf(num_neighs, p_er, rng, n_rep, p=1, graphs=None):
    if graphs is None:
        graphs = iso_graphs_config(num_neighs, p_er, n_rep, rng)
        # if num_neighs > 1:
        #     graphs = generate_unique_canonical_adjacencies(num_neighs+1, p_er)
        # else:
        #     graphs = {nx.from_edgelist([(0, 1)]): 1}
    r_0_list = []

    for g in graphs.keys():
        # r_graph = calculate_r_0_adj(g)
        r_graph = calculate_r_0_adj_p(g, p, num_neighs)
        r_0_list.append(r_graph)
    probs = list(graphs.values())
    return sum([probs[i] * r_0_list[i] for i in range(len(probs))])


def r_not_simulation(N, avg_k, rng, t_rate=None, r_rate=np.inf, n_rep=10):
    r = np.sqrt(avg_k / (N * np.pi))
    
    r_not = 0
    for j in range(n_rep):
        #G = nx.random_geometric_graph(N, r)
        G = hsn.random_geometric_graph(N, avg_k, seed=rng)
        A = nx.to_scipy_sparse_array(G)
        for i in range(n_rep):
            EPN = fepn.EPN(
                A,
                lambda size: rng.exponential(scale=1 / t_rate, size=size),
                lambda size: rng.exponential(scale=1 / r_rate, size=size),
            )
        # lambda size: rng.exponential(scale=math.inf, size=size))
            seeds = rng.choice(
                np.array(list(G), dtype=object), size=1, replace=True
            ).tolist()
            bf = EPN.numbers_of_secondary_cases(
                seeds, pass_as_indices=True, num_generations=1
            )
            r_not += bf[0][0]
    return r_not / n_rep**2


def r_not_simulation_g(G, rng, t_rate=None, r_rate=np.inf, n_rep=100, seeds=None):
    A = nx.to_scipy_sparse_array(G)
    r_not = 0

    for i in range(n_rep):
        EPN = fepn.EPN(
            A,
            lambda size: rng.exponential(scale=1 / t_rate, size=size),
            lambda size: rng.exponential(scale=1 / r_rate, size=size),
        )
        # lambda size: rng.exponential(scale=math.inf, size=size))
        if seeds is None:
            seeds = rng.choice(
                np.array(list(G), dtype=object), size=1, replace=True
            ).tolist()
        bf = EPN.numbers_of_secondary_cases(
            seeds, pass_as_indices=True, num_generations=1
        )
        r_not += bf[0][0]
    return r_not / n_rep
