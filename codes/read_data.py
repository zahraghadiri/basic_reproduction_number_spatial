import json
from itertools import zip_longest
from collections import defaultdict

import numpy as np


def read_data_n_g(data_path):
    '''This function reads the data produced using submit_r_g and returns:
        n_g, the number of cases in each generation
        avg_n_g the number of cases averaged over all runs
        avg_r_g the reproduction ratio averaged over all runs.'''
    with open(data_path) as f:
        for count, line in enumerate(f):
            pass
    n_g = []
    avg_n_g = []
    avg_r_g = []

    with open(data_path) as f:
        for line in f:
            res = json.loads(line)
            n_g.append(res["results"]["num_secondary_cases"])

    avg_n_g = [sum(r) / len(n_g) for r in zip_longest(*n_g, fillvalue=0)]
    avg_r_g = [avg_n_g[i] / avg_n_g[i - 1] for i in range(1, len(avg_n_g))]

    return n_g, avg_n_g, avg_r_g


def read_data_r_not(data_path):
    '''
    This function reads the data produced using submit_r_not and returns:
    exp_k unique exp_k list
    r_not a list containing list of r_not for each exp_k
    avg_r_not r_not averaged for each unique exp_k
    '''

    with open(data_path) as f:
        for count, line in enumerate(f):
            pass

    exp_k = []
    r_not = []
    avg_r_not = []

    with open(data_path) as f:
        for line in f:
            res = json.loads(line)
            r_not.append(res["results"]["r_not"])
            exp_k.append(res["parameters"]["exp_k"])

    data = np.array([exp_k, r_not]).T
    data = data[data[:, 0].argsort()]
    exp_k = np.unique(data[:, 0])
    r_not = np.split(data[:, 1], np.unique(data[:, 0], return_index=True)[1][1:])
    avg_r_not = [np.mean(r) for r in r_not]

    return exp_k, r_not, avg_r_not


def read_data_heatmap(data_path):
    '''
    This function reads the data produced by submit_heatmap and returns:
    data containing the dispersion number,
    the inverse temperature, and the number of generations.
    '''
    with open(data_path) as f:
        for count, line in enumerate(f):
            pass

    dispersion = []
    inv_temp = []
    num_gen = []
    num_gen_90 = []
    with open(data_path) as f:
        for line in f:
            res = json.loads(line)
            dispersion.append(res["parameters"]["dispersion"])
            inv_temp.append(res["parameters"]["inv_temp"])
            num_gen.append(res["results"]["num_secondary_cases"].index(0) if 0 in res["results"]["num_secondary_cases"] else len(res["results"]["num_secondary_cases"]))
            cumsum = np.cumsum(res["results"]["num_secondary_cases"])
            num_gen_90.append(np.where(cumsum >= 0.9 * cumsum[-1])[0][0])

    data = np.array([dispersion, inv_temp, num_gen, num_gen_90]).T
    data = data[data[:, 1].argsort()]
    return data


def average_elementwise(lists):
    max_len = max(map(len, lists))
    return [sum(lst[i] if i < len(lst) else 0 for lst in lists) / len(lists) for i in range(max_len)]


def read_data_r_g_diff_temps(data_path):
    '''
    This function reads the data produced by submit_heatmap and returns:
    the expected R_g for each inverse temperature in the data.
    '''

    with open(data_path) as f:
        for count, line in enumerate(f):
            pass

    inv_temp_to_n_g = defaultdict(list)
    with open(data_path) as f:
        for line in f:
            res = json.loads(line)
            inv_temp = res["parameters"]["inv_temp"]
            n_g = res["results"]["num_secondary_cases"]
            inv_temp_to_n_g[inv_temp].append(n_g)

    sorted_inv_temps = sorted(inv_temp_to_n_g.keys())
 
    avg_r_g = []
    for inv_temp in sorted_inv_temps:
        group_n_g = inv_temp_to_n_g[inv_temp]
        avg_n_g = average_elementwise(group_n_g)
        r_g = [avg_n_g[i] / avg_n_g[i-1] for i in range(1, len(avg_n_g))]
        avg_r_g.append(r_g)

    return sorted_inv_temps, avg_r_g

