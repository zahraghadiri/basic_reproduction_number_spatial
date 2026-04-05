import argparse
import json

import numpy as np
import networkx as nx

import BKAS_model as bkas
import homogeneous_spatial_networks as hsn
from n_inf_negh import ( neigh_gens_calc, add_earlier_neighbor_count, avg_earlier_neighbors_by_gen)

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
        # G = hsn.random_geometric_graph(args.net_size, args.exp_k, seed=rng)
        degrees =[args.exp_k] * args.net_size
        G = bkas.generate_BKAS_graph(degrees, args.inv_temp, rng, dim=2)

    t_rate = 1
    r_rate_sir = 1
    r_rate_si = 0.00001
    if args.dynamic == "SI":
        r_rate = r_rate_si
    elif args.dynamic == "SIR":
        r_rate_exp = r_rate_sir
    t_rate_exp = lambda size: rng.exponential(scale=1/t_rate, size=size)

    G = neigh_gens_calc(G, t_rate, r_rate, rng)
    G = add_earlier_neighbor_count(G)
    num_inf_earlier, per_inf_earlier, deg_per_g = avg_earlier_neighbors_by_gen(G)

    with open(args.output, "w") as fp:
        print(json.dumps({"parameters": {"net_size": args.net_size, "exp_k": args.exp_k,
                                         "dispersion": args.dispersion, "inv_temp": args.inv_temp,
                                         "net": args.net, "r_rate": r_rate,
                                         "t_rate": t_rate, "dynamic": args.dynamic},
                          "results": {"num_inf_earlier": num_inf_earlier, "per_inf_earlier": per_inf_earlier, "deg_per_g": deg_per_g}}
                         ), file=fp)
