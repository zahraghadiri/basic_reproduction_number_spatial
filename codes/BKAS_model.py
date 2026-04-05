import numpy as np
import networkx as nx
import scipy.special
import scipy.spatial
import scipy.optimize
import itertools

# Boguna-Krioukov-Almagro-Serrano (BKAS) model
# M. Boguñá, D. Krioukov, P. Almagro, and M. Á. Serrano, Small worlds and clustering in spatial networks, Physical Review Research 2, 023040 (2020).

def calc_distances(positions, periodic=True):
    N, dim = positions.shape
    dist_nd_sq = np.zeros(N * (N - 1) // 2)  # to match the result of pdist
    for d in range(dim):
        pos_1d = positions[:, d][:, np.newaxis]  # shape (N, 1)
        dist_1d = scipy.spatial.distance.pdist(pos_1d)  # shape (N * (N - 1) // 2, )
        if periodic:
            dist_1d[dist_1d > 0.5] -= 1 # periodic boundary condition
        dist_nd_sq += dist_1d ** 2
    dist_nd = np.sqrt(dist_nd_sq)
    return dist_nd

def link_prob(x_ij, kappa_i, kappa_j, beta, dim, mu_hat):
    '''
    Probability of a link between nodes in the BKAS model.

    x_ij: distance between nodes i and j (scalar or array)
    kappa_i, kappa_j: expected degrees of nodes i and j (scalar or array)
    '''
    p = 1 / (np.power(x_ij, beta) / np.power(kappa_i * kappa_j * mu_hat, max(1, beta / dim)) + 1)
    # Equivalent to the following:
    # if beta <= dim:
    #     p = 1 / (np.power(x_ij, beta) / (kappa_i * kappa_j * mu_hat) + 1)
    # else:
    #     p = 1 / (np.power(x_ij / np.power(kappa_i * kappa_j * mu_hat, 1 / dim), beta) + 1)
    return p

def calc_link_probs(distances, expected_degrees, beta, dim, mu_hat):
    '''
    Wrapper function to calculate link_prob for all pairs of nodes.

    distances: 1D array of distances between nodes
    expected_degrees: 1D array of expected degrees of nodes
    '''
    num_nodes = len(expected_degrees)
    if len(distances) != num_nodes * (num_nodes - 1) // 2:
        raise ValueError('distances and expected_degrees have incosistent sizes')
    
    kappas = np.array(expected_degrees)
    indices = np.array(list(itertools.combinations(range(num_nodes), 2)))
    kappa_i = kappas[indices[:, 0]]
    kappa_j = kappas[indices[:, 1]]
    
    probs = link_prob(distances, kappa_i, kappa_j, beta, dim, mu_hat)
    return probs

def calc_mu_hat_theory(beta, dim, mean_degree, num_nodes):
    '''
    Theoretical value of mu_hat for the BKAS model.
    '''
    if beta > dim:
        mu_hat = beta * scipy.special.gamma(dim / 2) * np.sin(dim * np.pi / beta) / \
            (2 * np.power(np.pi, 1 + dim / 2) * mean_degree * num_nodes)
    elif beta < dim:
        mu_hat = (dim - beta) * scipy.special.gamma(dim / 2) * np.power(2, (dim - beta)) / \
            (2 * np.power(np.pi, dim / 2) * mean_degree * num_nodes)
    elif beta == dim:
        mu_hat = calc_mu_hat_theory(dim, beta + 1e-5, mean_degree, num_nodes)
    else:
        raise ValueError('Wrong value of beta or dim')
    return mu_hat

def optimize_mu_hat(distances, expected_degrees, beta, dim, 
                    mu_hat_init=None, rtol=0.01, verbose=False):
    '''
    Optimize mu_hat so that the expected number of generated edges agrees with 
    the sum of expected_degrees. 
    '''
    if mu_hat_init is None:
        mean_degree = np.mean(expected_degrees)
        num_nodes = len(expected_degrees)
        mu_hat_init = calc_mu_hat_theory(beta, dim, mean_degree, num_nodes)
        if beta > 2 * dim:
            if verbose:
                print('Optimization of mu_hat is not needed because beta > 2 * dim')
            return mu_hat_init

    link_probs = calc_link_probs(distances, expected_degrees, beta, dim, mu_hat_init)
    # The expected number of edges is equal to the sum of link_probs
    target_num_edges = np.sum(expected_degrees) / 2
    excess = np.sum(link_probs) - target_num_edges

    if abs(excess) < rtol * target_num_edges:
        if verbose:
            print('Optimization of mu_hat not needed')
        return mu_hat_init
    
    mu_init = np.log(mu_hat_init)
    if excess > 0:
        # If excess > 0, mu_hat_init is too large, so we need to decrease mu_hat
        bracket = (mu_init - 4, mu_init)
    else:
        # If excess < 0, mu_hat_init is too small, so we need to increase mu_hat
        bracket = (mu_init, mu_init + 4)

    def objective_func(mu, distances, expected_degrees, beta, dim):
        link_probs = calc_link_probs(distances, expected_degrees, beta, dim, np.exp(mu))
        return np.sum(link_probs) - np.sum(expected_degrees) / 2

    # Use scipy.optimize.root_scalar to find the root of objective_func
    sol = scipy.optimize.root_scalar(
        objective_func, args=(distances, expected_degrees, beta, dim), 
        bracket=bracket, method='brentq', rtol=rtol, maxiter=20)
    if verbose:
        print('Optimization of mu_hat took {} iterations'.format(sol.iterations))
    mu_hat = np.exp(sol.root)
    return mu_hat
    
def generate_edges(positions, expected_degrees, beta, rng, 
                   periodic=True, mu_hat=None, optimize=True, rtol=0.01, verbose=False):
    '''
    Generate edges according to the BKAS model given the positions and expected 
    degrees of the nodes. If optimize is True, mu_hat is optimized so that 
    the expected number of generated edges agrees with the sum of expected_degrees.
    Otherwise, the theoretical value of mu_hat is used.

    positions: 2D array of positions of nodes
    expected_degrees: 1D array of expected degrees of nodes
    '''
    num_nodes = len(expected_degrees)
    if len(positions) != num_nodes:
        raise ValueError('positions and expected_degrees have incosistent sizes')
    distances = calc_distances(positions, periodic=periodic)

    dim = positions.shape[1]

    if mu_hat is None:
        # Theoretical value of mu_hat
        mu_hat_theory = calc_mu_hat_theory(beta, dim, np.mean(expected_degrees), num_nodes)
        if verbose:
            print('log(mu_hat) = {:.6g} (theory)'.format(np.log(mu_hat_theory)))

        if optimize:
            mu_hat = optimize_mu_hat(distances, expected_degrees, beta, dim, 
                                     mu_hat_init=mu_hat_theory, rtol=rtol, verbose=verbose)
            if verbose:
                print('log(mu_hat) = {:.6g} (optimized)'.format(np.log(mu_hat)))
        else:
            mu_hat = mu_hat_theory
    
    random_uniform = rng.random(len(distances))
    link_probs = calc_link_probs(distances, expected_degrees, beta, dim, mu_hat)
    edges = [(i, j, distances[idx]) 
             for idx, (i, j) in enumerate(itertools.combinations(range(num_nodes), 2))
             if random_uniform[idx] < link_probs[idx]]
    return edges, mu_hat


def generate_BKAS_graph(expected_degrees, beta, rng, 
                        positions=None, dim=None, periodic=True, mu_hat=None, 
                        rtol=0.01, verbose=False):
    num_nodes = len(expected_degrees)
    optimize = (beta < 2 * dim if positions is None else True) if mu_hat is None else False
    if positions is None:
        if dim is None:
            raise ValueError('dim must be specified if positions is not specified')
        positions = rng.random((num_nodes, dim))

    edges, mu_hat = generate_edges(positions, expected_degrees, beta, rng, 
                                   periodic=periodic, mu_hat=mu_hat, optimize=optimize, 
                                   rtol=rtol, verbose=verbose)
    G = nx.Graph()
    G.add_nodes_from([(node,  {'pos': pos}) for node, pos in enumerate(positions)])
    G.add_edges_from([(i, j, {'length': d}) for i, j, d in edges])
    G.graph['mu_hat'] = mu_hat
    return G