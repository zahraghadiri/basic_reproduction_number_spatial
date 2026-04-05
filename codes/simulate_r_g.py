import argparse
import json

import numpy as np
import networkx as nx

import BKAS_model as bkas
import homogeneous_spatial_networks as hsn
import fast_epidemic_percolation_network as fepn

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='takes network and dynamic properties')
    parser.add_argument("--net-size", type=int, default=10000)
    parser.add_argument("--exp-k", type=float, default=6)
    parser.add_argument("--dispersion", type=int, default=3)
    parser.add_argument("--inv-temp", type=float, default=10)
    parser.add_argument("--net", type=str, choices=["rgg", "nbinom", "erg"], required=True)
    parser.add_argument("--dynamic", type=str, choices=["SI", "SIR"], required=True)
    parser.add_argument("--net-seed", type=int, required=True)
    parser.add_argument("--rep-seed", type=int, required=True)
    parser.add_argument("--output", type=str, required=True)
    args = parser.parse_args()

    rng = np.random.default_rng()

    if args.net == "erg":
        p = args.exp_k / float(args.net_size - 1)
        G = nx.fast_gnp_random_graph(args.net_size, p)
    elif args.net == "nbinom":
        degrees = rng.gamma(args.dispersion, args.exp_k / args.dispersion, size=args.net_size)
        G = bkas.generate_BKAS_graph(degrees, args.inv_temp, rng, dim=2)
    elif args.net == "rgg":
        G = hsn.random_geometric_graph(args.net_size, args.exp_k, seed=rng)

    A = nx.to_scipy_sparse_array(G)
    lcc = G.subgraph(max(nx.connected_components(G), key=len))
    diam = nx.diameter(lcc)
    clust_coeff = nx.average_clustering(G)
    lengths = [data["length"] for u, v, data in G.edges(data=True) if "length" in data]
    avg_length = sum(lengths) / len(lengths) if lengths else 0

    t_rate = 1
    r_rate = 1
    t_rate_exp = lambda size: rng.exponential(scale=1/t_rate, size=size)
    r_rate_exp = lambda size: rng.exponential(scale=1/r_rate, size=size)
    r_rate_inf = np.inf
    if args.dynamic == "SI":
        EPN = fepn.EPN(A, t_rate_exp, r_rate_inf)
    elif args.dynamic == "SIR":
        EPN = fepn.EPN(A, t_rate_exp, r_rate_exp)

    seeds = EPN.choose_random_seeds_for_large_epidemics(rng, num=1, return_as_indices=True)
    secondary_cases = EPN.numbers_of_secondary_cases(seeds, pass_as_indices=True, num_generations=100)
    secondary_cases = [1] + [int(np.sum(i)) for i in secondary_cases]

    with open(args.output, "w") as fp:
        print(json.dumps({"parameters": {"net_size": args.net_size, "exp_k": args.exp_k,
                                         "dispersion": args.dispersion, "inv_temp": args.inv_temp,
                                         "net": args.net,
                                         "t_rate": t_rate, "dynamic": args.dynamic,
                                         "diameter": diam, "clustering": clust_coeff, "avg_length": avg_length},
                          "results": {"num_secondary_cases": secondary_cases}}
                         ), file=fp)
