import numpy as np
from scipy.special import erf
from scipy.integrate import solve_ivp


def F(z: float) -> float:
    return erf(z / np.sqrt(2)) - np.sqrt(2 / np.pi) * z * np.exp(-0.5 * z ** 2)


def mu(R, c, zeta):
    P = R + 0.5 * zeta ** 2
    return erf(c / (2 * np.sqrt(P)))


def nu(R, c, zeta):
    P = R + 0.5 * zeta ** 2
    term1 = (c ** 2) / (2 * P) * (1.0 - erf(c / (2 * np.sqrt(P))))
    term2 = F(c / np.sqrt(2 * P))
    return term1 + term2


def sample_power_law_spectrum(d, phi, method="quantiles"):
    if phi >= 1:
        lambdas = np.ones(d)
        return lambdas
    elif method == "quantiles":
        u = (np.arange(1, d + 1) - 0.5) / d
        lambdas = u ** (1.0 / (1.0 - phi))
    elif method == "sample":
        u = np.random.rand(d)
        lambdas = u ** (1.0 / (1.0 - phi))                    
    else:
        raise ValueError(f"Unknown method '{method}'. Use 'quantiles' or 'sample'.")

    lambdas_sorted = np.sort(lambdas)[::-1]
    return (2.0 - phi) / (1.0 - phi) * lambdas_sorted


def compute_trace(d, phi, lambdas):
    theory_trace = d
    trace = np.sum(lambdas)
    return trace, theory_trace


def compute_risk_zero(d, phi, psi, lambdas, theta_star):
    if phi >= 1:
        theory_R0 = 0.5
    else:
        c = (2 - phi) / (1 - phi)
        theory_R0 = (c ** (1 - psi)) * (1 - phi) / (2 - phi - psi)
        # theory_R0 = 0.5 * (1.0 - phi) / denom
    R0 = 0.5 * np.sum(lambdas * theta_star ** 2)
    return R0, theory_R0


def construct_theta_star(lambdas, psi):
    d = lambdas.size
    return lambdas ** (- 0.5 * psi) / np.sqrt(d)  # (θ*_i)^2 = lambda_i^{-psi} / d
    

def compute_loss(theta, theta_star, lambdas):
    diff = theta - theta_star
    return 0.5 * np.sum(lambdas * diff ** 2)


def sgd_step(theta, theta_star, lambdas, zeta, eta, C_clip, no_clip=False):
    
    d = theta.shape[0]
    sqrt_lambdas = np.sqrt(lambdas)

    z = np.random.normal(size=d)
    x = sqrt_lambdas * z
    y = np.dot(x, theta_star) + np.random.normal(0.0, zeta)  # this takes the standard deviation

    prediction = np.dot(x, theta)
    grad = (prediction - y) * x

    grad_norm = np.linalg.norm(grad)
    clipped_grad = grad / max(1.0, grad_norm / C_clip)

    x_norm_sq = np.dot(x, x)
    eta_k = min(eta, 2.0 / x_norm_sq) if x_norm_sq > 0 else eta

    if no_clip:
        theta_new = theta - eta_k * grad
    else:
        theta_new = theta - eta_k * clipped_grad
    return theta_new


def dp_sgd_step(theta, theta_star, lambdas, zeta, eta, C_clip, sigma_step, no_clip=False, no_noise=False):

    theta = sgd_step(theta, theta_star, lambdas, zeta, eta, C_clip, no_clip=no_clip)

    if no_noise:
        return theta
    else:
        d = theta.shape[0]
        noise = np.random.normal(0.0, 1.0, size=d)
        theta = theta + 2.0 * C_clip * sigma_step * noise
        return theta


def make_alpha_and_sigmas(n, v, alpha, rho):
    k = np.arange(1, n + 1)
    etas = v / n * (1.0 - k / n) ** alpha
    etas2 = etas ** 2
    diffs = etas2[:-1] - etas2[1:]
    last = etas2[-1]
    sigmas2 = np.concatenate([diffs, [last]]) / (rho ** 2)
    sigmas = np.sqrt(sigmas2)
    return etas, sigmas


def run_dp_sgd(n, lambdas, theta_star, zeta, etas, C_clip, sigmas, test_interval, no_clip=False, no_noise=False):

    d = lambdas.shape[0]
    theta = np.zeros(d)
    test_losses = [compute_loss(theta, theta_star, lambdas)]

    for k in range(n):
        eta_k = etas[k]
        sigma_k = sigmas[k]
        theta = dp_sgd_step(theta, theta_star, lambdas, zeta, eta_k, C_clip, sigma_k, no_clip=no_clip, no_noise=no_noise)

        if (k + 1) % test_interval == 0 or k == n - 1:
            test_losses.append(compute_loss(theta, theta_star, lambdas))

    return theta, test_losses


def simulate_coupled_ODE(lambdas, D0, mu_c, nu_c, tilde_eta, tilde_sigma_2, t_eval, zeta, gamma, c, rho, theory_trace, no_clip=False, no_noise=False, scaled_time=False, rtol=1e-2, atol=1e-9):

    if scaled_time:
        t_span=(0.0, 1. / gamma)
        stretch = gamma
    else:
        t_span=(0.0, 1.0)
        stretch = 1
    
    lambdas = np.asarray(lambdas, dtype=float)
    D0 = np.asarray(D0, dtype=float)
    d = lambdas.size

    assert D0.shape == (d,), "D0 must have same length as lambdas"

    def rhs(t, D):

        R = (lambdas * D).sum() / d

        eta_t = tilde_eta(t)
        sigma2_t = tilde_sigma_2(t)

        if no_clip:
            mu = 1
            nu = 1
        else:
            mu = mu_c(R)
            nu = nu_c(R)

        a = - 2.0 * eta_t * mu
        b = (eta_t ** 2) * nu * (R + 0.5 * zeta**2) * gamma / stretch
        
        if no_noise:
            c_term = 0
        else:    
            c_term = 2.0 * c**2 * sigma2_t * gamma**2 / rho**2 * theory_trace / d

        dDdt = a * lambdas * D + b * lambdas + c_term

        return dDdt

    sol = solve_ivp(rhs, t_span, D0, t_eval=t_eval, rtol=rtol, atol=atol, vectorized=False)

    D_t = sol.y
    R_t = (lambdas[:, None] * D_t).sum(axis=0) / lambdas.size

    return R_t
