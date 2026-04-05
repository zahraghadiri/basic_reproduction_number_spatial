import numpy as np
import networkx as nx
import scipy.special

def _calc_distances(pos_i, pos_j, periodic=True):
    delta = np.abs(pos_i - pos_j)
    if periodic:
        delta = np.where(delta > 0.5, delta - 1, delta)
    return np.sqrt(np.sum(delta**2, axis=1))

def _hard_geometric_graph(positions, radius, periodic=True):
    kd_tree = scipy.spatial.KDTree(positions, boxsize=1 if periodic else None)
    pairs = np.array(list(kd_tree.query_pairs(r=radius)))
    distances = _calc_distances(positions[pairs[:, 0]], positions[pairs[:, 1]], periodic)

    G = nx.Graph()
    G.add_nodes_from([(node, {'pos': pos}) for node, pos in enumerate(positions)])
    edges = [(i, j, d) for (i, j), d in zip(pairs, distances)]
    G.add_edges_from([(i, j, {'length': d}) for i, j, d in edges])
    return G

def random_geometric_graph(N, mean_degree, seed, positions=None, dim=2, periodic=True):
    if positions is None:
        positions = seed.random((N, dim))
    # mean degree is the expected number of nodes within a `dim`-dimensional ball of radius `radius`
    # mean_degree = (N - 1) * pi**(dim/2) * radius**dim / gamma(dim/2 + 1)
    radius = (mean_degree * scipy.special.gamma(dim/2 + 1) / ((N - 1) * np.pi**(dim/2)))**(1/dim)
    return _hard_geometric_graph(positions, radius, periodic)

def triangular_lattice(target_num_nodes, periodic=True):
    '''
    Triangular lattice in a unit square with number of nodes close to `target_num_nodes`.
    '''
    n_horizontal = int(np.floor(np.sqrt(np.sqrt(3) * target_num_nodes / 2)))
    radius = 1.001 / n_horizontal
    n_vertical = int(np.ceil(n_horizontal / np.sqrt(3)))
    assert n_vertical < n_horizontal

    positions = np.array([((x + 0.5 * (y % 2)) / n_horizontal, y / (n_vertical * 2)) 
                          for y in range(2 * n_vertical)
                          for x in range(n_horizontal)])
    return _hard_geometric_graph(positions, radius, periodic)

def calc_edge_length(G, periodic=True):
    edges = list(G.edges)
    pos_i = np.array([G.nodes[i]['pos'] for i, j in edges])
    pos_j = np.array([G.nodes[j]['pos'] for i, j in edges])
    lengths = _calc_distances(pos_i, pos_j, periodic)
    edges_lengths = [(i, j, length) for (i, j), length in zip(edges, lengths)]
    G.update(edges=edges_lengths)

def double_edge_swap(originalG, nswap, rng, method='fast'):
    """Swap two edges in a random way, but keep the degree of each node constant."""
    if len(originalG) < 4:
        raise ValueError('Graph has less than four nodes.')
    # if nswap > n * (n - 1) / 2:
    #     raise ValueError("Too many swaps requested.")
    if nswap <= 0:
        raise ValueError("Number of swaps must be positive.")

    G = originalG.copy()

    def _edge_swap(pair_of_edges):
        candidate_edges = [(pair_of_edges[0][0], pair_of_edges[1][1]), 
                           (pair_of_edges[0][1], pair_of_edges[1][0])]
        if any(u == v for u, v in candidate_edges):
            return False
        if any(G.has_edge(u, v) for u, v in candidate_edges):
            return False
        return candidate_edges
    
    def _shuffle_node_order(edge, rng):
        return (edge[0], edge[1]) if rng.choice([True, False]) else (edge[1], edge[0])
    
    if method == 'fast':
        edges = list(G.edges)
        swap_count = 0
        while swap_count < nswap:
            permuted_edge_indices = rng.permutation(len(edges))
            edges = [_shuffle_node_order(edges[i], rng) for i in permuted_edge_indices]
            for i in range(len(edges) - 1):
                candidate_edges = _edge_swap(edges[i:i+2])
                if candidate_edges:
                    G.remove_edges_from(edges[i:i+2])
                    G.add_edges_from(candidate_edges)
                    swap_count += 1
                    edges[i:i+2] = candidate_edges
                if swap_count >= nswap:
                    break
    elif method == 'independent':
        # another implementation
        swap_count = 0
        while swap_count < nswap:
            edges = list(G.edges)
            sampled_edge_pair_indices = rng.choice(len(edges), 2, replace=False)
            sampled_edge_pairs = [_shuffle_node_order(edges[i], rng) 
                                  for i in sampled_edge_pair_indices]
            candidate_edges = _edge_swap(sampled_edge_pairs)
            if candidate_edges:
                G.remove_edges_from(sampled_edge_pairs)
                G.add_edges_from(candidate_edges)
                swap_count += 1
    else:
        raise ValueError('Invalid method')
    return G

def shared_edges_and_edge_length_after_swaps(originalG, nswap_list, rng, method='fast'):
    originalG_sorted_edges = {tuple(sorted(e)) for e in originalG.edges}
    num_edges = len(originalG_sorted_edges)
    shared_edges = []
    mean_edge_lengths = []
    for nswap in nswap_list:
        if nswap == 0:
            shared_edges.append(num_edges)
            mean_edge_lengths.append(np.mean([d for i, j, d in originalG.edges(data='length')]))
            continue
        rewiredG = double_edge_swap(originalG, nswap, rng, method=method)
        rewiredG_sorted_edges = {tuple(sorted(e)) for e in rewiredG.edges}
        assert len(rewiredG_sorted_edges) == num_edges
        shared_edges.append(len(originalG_sorted_edges & rewiredG_sorted_edges))
        calc_edge_length(rewiredG)
        mean_edge_lengths.append(np.mean([d for i, j, d in rewiredG.edges(data='length')]))

    return np.array(shared_edges) / num_edges, np.array(mean_edge_lengths)
