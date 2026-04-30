import argparse
import os
import time
import json
import numpy as np
from utils_new import *
from utils_real import *

parser = argparse.ArgumentParser()
parser.add_argument('--i')
parser.add_argument("--run_algorithm", action="store_true")
parser.add_argument("--dataset", choices=["mnist", "california"], default="california")
args = parser.parse_args()

i = int(args.i)

if i == 6 or i == 7: # issues with housing!
    i += 4
    
np.random.seed(i)
time.sleep(i)

save_dir = os.path.join('housing')
if not os.path.exists(save_dir):
    os.makedirs(save_dir)


alphas = [-1, 0, 0.5, 1, 2]
gamma_minus_1s = [10, 20, 50, 100, 200, 500, 1000, 2000]

cs = [0.1]
vs = np.logspace(-4, 4, 41)

zeta = 0.3

rho = 1

results_list = []
file_name = f"dataset_{args.dataset}_i_{args.i}.json"
file_path = os.path.join(save_dir, file_name)

points_plot = 21

for gamma_minus_1 in gamma_minus_1s:

    if args.dataset == "california":
        X_train, y_train, X_test, y_test, stats = load_california_housing(
            gamma_minus_1,
            seed=i,
        )

    elif args.dataset == "mnist":
        X_train, y_train, X_test, y_test, stats = load_mnist_binary(
            gamma_minus_1,
            seed=i,
        )

    n, d = X_train.shape

    for v in vs:
        for c in cs:
            for alpha in alphas:

                if alpha == -1:
                    tau_gamma_minus_1s = np.logspace(-4, 4, 41)
                else:
                    tau_gamma_minus_1s = [0]

                for tau_gamma_minus_1 in tau_gamma_minus_1s:
    
                    test_interval = n // (points_plot - 1)
                    if test_interval == 0:
                        test_interval = 1
    
                    C_clip = c * np.sqrt(d)
                    tau = tau_gamma_minus_1 / gamma_minus_1
                    etas, sigmas = make_alpha_and_sigmas_tau(n, v, alpha, rho, tau)
    
                    theta, losses = run_dp_sgd_dataset(
                        X_train,
                        y_train,
                        X_test,
                        y_test,
                        etas,
                        C_clip,
                        sigmas,
                        test_interval
                    )
    
                    results = {
                        "dataset": args.dataset,
                        "i": i,
                        "rho": rho,
                        "alpha": alpha,
                        "n": n,
                        "d": d,
                        "gamma_minus_1": gamma_minus_1,
                        "v": v,
                        "tau_gamma_minus_1": tau_gamma_minus_1,
                        "c": c,
                        "losses": losses,
                    }
    
                    results_list.append(results)
    
                    with open(file_path, 'w') as json_file:
                        json.dump(results_list, json_file)