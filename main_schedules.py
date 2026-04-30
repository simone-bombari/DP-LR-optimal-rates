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
parser.add_argument("--no_clip", action="store_true")
parser.add_argument("--no_noise", action="store_true")
parser.add_argument("--no_label_noise", action="store_true")
args = parser.parse_args()

i = int(args.i)
np.random.seed(i)
time.sleep(i)

save_dir = os.path.join('schedules')
if not os.path.exists(save_dir):
    os.makedirs(save_dir)

save_dir = os.path.join(base_dir, exp_name)
os.makedirs(save_dir, exist_ok=True)

ds = [100]

gamma_minus_1s = np.logspace(1, 4, 16)
alphas = [0, 1, -1] # -1 gives harmonic schedule

phis = [-1, 0]
phis = [phis[i % 2]]
i = i // 2

psis = [0]

cs = [0.1]

zeta = 0.3
rho = 0.1

mu_c = lambda R: mu(R, c, zeta)
nu_c = lambda R: nu(R, c, zeta)

results_list = []
file_name = f"i_{args.i}.json"
file_path = os.path.join(save_dir, file_name)

points_plot = 21

for gamma_minus_1 in gamma_minus_1s:
    
    for phi in phis:
        for psi in psis:
            
            kappa_f = 2 - phi - psi
            
            for d in ds:
                
                lambdas = sample_power_law_spectrum(d, phi)
                theta_star = construct_theta_star(lambdas, psi)
            
                trace, theory_trace = compute_trace(d, phi, lambdas)
                R0, theory_R0 = compute_risk_zero(d, phi, psi, lambdas, theta_star)
            
                D0 = d * theta_star ** 2 / 2
        
                n = int(d * gamma_minus_1)
                gamma = 1 / gamma_minus_1
                t_eval = np.linspace(0, 1, points_plot)


                for alpha in alphas:
                    if alpha == -1:
                        vs = np.logspace(0.5, 2, 21)
                        tau_gamma_minus_1s = np.logspace(1.2, 3, 21) # betas in the paper are vs here
                    else:
                        tau_gamma_minus_1s = [0]
                        vs = np.logspace(0, 3, 31)
                        
                    for v in vs:
                        for c in cs:
                            for tau_gamma_minus_1 in tau_gamma_minus_1s:                    

                                if args.run_algorithm and gamma_minus_1 < 10 ** 6:
                                    test_interval = n // (points_plot - 1)
                                    tau = tau_gamma_minus_1 / gamma_minus_1
                                    etas, sigmas = make_alpha_and_sigmas_tau(n, v, alpha, rho, tau)
                                    C_clip = c * np.sqrt(theory_trace)
                    
                                    _, losses = run_dp_sgd(n, lambdas, theta_star, zeta, etas, C_clip, sigmas, test_interval, no_clip=args.no_clip, no_noise=args.no_noise)
                
                                else:
                                    losses = None

                                R_t = None
                                final_R = None
                                
                                results = {
                                    "i": i,
                                    "rho": rho,
                                    "trace": trace,
                                    "theory_trace": theory_trace,
                                    "R0": R0,
                                    "alpha": alpha,
                                    "phi": phi,
                                    "psi": psi,
                                    "n": n,
                                    "d": d,
                                    "gamma_minus_1": gamma_minus_1,
                                    "zeta": zeta,
                                    "v": v,
                                    "tau_gamma_minus_1": tau_gamma_minus_1,
                                    "c": c,
                                    "losses": losses,
                                }
                                            
                                results_list.append(results)
                        
                                with open(file_path, 'w') as json_file:
                                    json.dump(results_list, json_file)
