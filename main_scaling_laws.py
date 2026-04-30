import argparse
import os
import time
import json
import numpy as np
from utils_new import *

parser = argparse.ArgumentParser()
parser.add_argument('--i')
parser.add_argument("--rho_exp", action="store_true")
parser.add_argument("--run_algorithm", action="store_true")
parser.add_argument("--no_clip", action="store_true")
parser.add_argument("--no_noise", action="store_true")
parser.add_argument("--no_label_noise", action="store_true")
args = parser.parse_args()

i = int(args.i)
np.random.seed(i)
time.sleep(i)

save_dir = os.path.join('scaling_laws')
if not os.path.exists(save_dir):
    os.makedirs(save_dir)

ds = [1000]

gamma_minus_1s = np.logspace(1, 4, 16)
alphas = [-1, 0, 0.5, 1, 2]

phis = [-1, 0]
psis = [0]

cs = [0.1]

v_gammas = np.logspace(-0.5, 3.5, 20, endpoint=False)
v_gammas = [v_gammas[i]]
i = i // 20


if args.no_label_noise:
    zeta = 0
else:
    zeta = 0.3

rho_exp = float(args.rho_exp)  # privacy parameter

mu_c = lambda R: mu(R, c, zeta)
nu_c = lambda R: nu(R, c, zeta)

results_list = []
file_name = f"rho_exp_{args.rho_exp}_i_{args.i}.json"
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
                rho = gamma ** rho_exp
                     
                for v_gamma in v_gammas:
                    for c in cs:
                        for alpha in alphas:

                            if phi < 1:
                                K = kappa_f * (alpha + 1)
                                if phi * (alpha + 1) < 2:
                                    B = rho_exp * (alpha + 1)
                                    if rho_exp < K / (2 * K + 2):
                                        v = v_gamma * gamma**((K - alpha) / (K + 1)) / gamma
                                    else:
                                        v = v_gamma * gamma**((K + 2 * B - 2 * alpha) / (K + 2)) / gamma
                                else:
                                    if rho_exp < 1 - (kappa_f + phi) * (alpha + 1) / (2 * (K + 1)):
                                        v = v_gamma * gamma**(- (1 + alpha) / (K + 1))
                                    else:
                                        v = v_gamma * gamma**(- (2 * (1 - rho_exp)) / (kappa_f + phi))
                            else:
                                if rho_exp < 1:
                                    v = v_gamma * np.log(gamma_minus_1)
                            
                            
                            if args.run_algorithm and gamma_minus_1 < 10 ** 6:
                                test_interval = n // (points_plot - 1)
                                
                                C_clip = c * np.sqrt(theory_trace)
                
                                etas, sigmas = make_alpha_and_sigmas(n, v, alpha, rho)
                
                                _, losses = run_dp_sgd(n, lambdas, theta_star, zeta, etas, C_clip, sigmas, test_interval, no_clip=args.no_clip, no_noise=args.no_noise)
            
                            else:
                                losses = None
                            
                            tilde_eta = lambda t: min(v * ((1 - t) ** alpha), 2 * gamma_minus_1 * d / trace)

                            if alpha == 0:
                                tilde_sigma_2 = lambda t: 0
                            elif alpha >= 0.5:
                                tilde_sigma_2 = lambda t: (v**2) * 2 * alpha * ((1 - t) ** (2 * alpha - 1))
                                
                            R_t = simulate_coupled_ODE(lambdas, D0, mu_c, nu_c, tilde_eta, tilde_sigma_2, t_eval, zeta, gamma, c, rho, theory_trace, no_clip=args.no_clip, no_noise=args.no_noise)
                            
                            if alpha == 0:
                                final_R = R_t[-1] + 2 * (theory_trace / d)**2 * (c * v) ** 2 * gamma**2 / rho ** 2
                            elif alpha >= 0.5:
                                final_R = R_t[-1]
                            
                            results = {
                                "i": i,
                                "rho_exp": rho_exp,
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
                                "c": c,
                                "losses": losses,
                                "R_t": list(R_t),
                                "final_R": final_R,
                                "no_clip": args.no_clip,
                                "no_noise": args.no_noise,
                            }
                                        
                            results_list.append(results)
                    
                            with open(file_path, 'w') as json_file:
                                json.dump(results_list, json_file)
