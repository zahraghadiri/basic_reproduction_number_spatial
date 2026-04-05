import argparse
import json

import numpy as np


from analytical_r_not import (avg_r_0, avg_r_0_conf)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='takes network and dynamic properties')
    parser.add_argument("--net-size", type=int, default=10000)
    parser.add_argument("--exp-k", type=int, default=20)
    parser.add_argument("--net", type=str, choices=["rgg", "erg"], required=True)
    parser.add_argument("--n-rep", type=int, default=1000)
    parser.add_argument("--r-rate", type=float, default=1)
    parser.add_argument("--rep-seed", type=int, required=True)
    parser.add_argument("--output", type=str, required=True)
    args = parser.parse_args()

    rng = np.random.default_rng()

    t_rate = 1
    T = t_rate / (t_rate + args.r_rate)

    if args.net == "rgg":
        r_not = avg_r_0(args.exp_k, args.n_rep, r=1, p=T)
    elif args.net == "erg":
        p_er = args.exp_k / args.net_size
        r_not = avg_r_0_conf(args.exp_k, p_er, rng, args.n_rep, p=T)

    with open(args.output, "w") as fp:
        print(json.dumps({"parameters": {"net_size": args.net_size, "exp_k": args.exp_k,
                                         "net": args.net, "t_rate": t_rate,
                                         "r_rate": args.r_rate,
                                         "n_rep": args.n_rep},
                          "results": {"r_not": float(r_not)}}
                         ), file=fp)
