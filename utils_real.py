import numpy as np


def load_california_housing(gamma_minus_1, seed=0, normalize=True, data_path="california_housing_scikit.npz"):
    data = np.load(data_path, allow_pickle=True)
    X = data["X"].astype(float)
    y = data["y"].astype(float)

    n_total, d = X.shape
    n_train = int(d * gamma_minus_1)

    rng = np.random.RandomState(seed)
    perm = rng.permutation(n_total)

    if normalize:

        n_remaining = n_total - n_train

        if n_remaining < 2:
            raise ValueError("Not enough samples left after choosing the training set.")

        n_norm = n_remaining // 2
        n_test = n_remaining - n_norm

        if n_norm == 0 or n_test == 0:
            raise ValueError("Need at least one sample for normalization and one for validation.")

        train_idx = perm[:n_train]
        norm_idx = perm[n_train:n_train + n_norm]
        test_idx = perm[n_train + n_norm:]

        X_train = X[train_idx]
        y_train = y[train_idx]

        X_norm = X[norm_idx]
        y_norm = y[norm_idx]

        X_test = X[test_idx]
        y_test = y[test_idx]

        X_mean = X_norm.mean(axis=0)
        X_std = X_norm.std(axis=0)
        X_std[X_std == 0.0] = 1.0

        y_mean = y_norm.mean()
        y_std = y_norm.std()
        if y_std == 0.0:
            y_std = 1.0

        X_train = (X_train - X_mean) / X_std
        X_test = (X_test - X_mean) / X_std

        y_train = (y_train - y_mean) / y_std
        y_test = (y_test - y_mean) / y_std

        stats = {
            "X_mean": X_mean,
            "X_std": X_std,
            "y_mean": y_mean,
            "y_std": y_std,
            "n_train": n_train,
            "n_norm": n_norm,
            "n_test": n_test,
            "d_raw": d,
        }

    else:
        if n_train >= n_total:
            raise ValueError("Training set is too large.")

        train_idx = perm[:n_train]
        test_idx = perm[n_train:]

        X_train = X[train_idx]
        y_train = y[train_idx]
        X_test = X[test_idx]
        y_test = y[test_idx]

        stats = {
            "X_mean": None,
            "X_std": None,
            "y_mean": None,
            "y_std": None,
            "n_train": n_train,
            "n_norm": 0,
            "n_test": n_total - n_train,
            "d_raw": d,
        }

    return X_train, y_train, X_test, y_test, stats


def load_mnist_binary(
    gamma_minus_1,
    seed=0,
    normalize=True,
    data_path="mnist.npz",
    class_neg=1,
    class_pos=7,
):
    data = np.load(data_path, allow_pickle=True)
    X = data["X"].astype(float)
    y = data["y"].astype(int)

    if X.ndim == 3:
        X = X.reshape(X.shape[0], -1)

    mask = (y == class_neg) | (y == class_pos)
    X = X[mask]
    y = y[mask]

    y = np.where(y == class_neg, -1.0, 1.0)

    n_total, d = X.shape
    n_train = int(d * gamma_minus_1)

    if n_train >= n_total:
        raise ValueError(
            f"Training set too large: n_train={n_train}, but only n_total={n_total} samples are available "
            f"for classes {class_neg} and {class_pos}."
        )

    rng = np.random.RandomState(seed)
    perm = rng.permutation(n_total)

    if normalize:
        n_remaining = n_total - n_train

        if n_remaining < 2:
            raise ValueError("Not enough samples left after choosing the training set.")

        n_norm = n_remaining // 2
        n_test = n_remaining - n_norm

        if n_norm == 0 or n_test == 0:
            raise ValueError("Need at least one sample for normalization and one for validation.")

        train_idx = perm[:n_train]
        norm_idx = perm[n_train:n_train + n_norm]
        test_idx = perm[n_train + n_norm:]

        X_train = X[train_idx]
        y_train = y[train_idx]

        X_norm = X[norm_idx]
        y_norm = y[norm_idx]

        X_test = X[test_idx]
        y_test = y[test_idx]

        X_mean = X_norm.mean(axis=0)
        X_std = X_norm.std(axis=0)
        X_std[X_std == 0.0] = 1.0

        y_mean = 0
        y_std = 1

        X_train = (X_train - X_mean) / X_std
        X_test = (X_test - X_mean) / X_std

        y_train = (y_train - y_mean) / y_std
        y_test = (y_test - y_mean) / y_std

        stats = {
            "X_mean": X_mean,
            "X_std": X_std,
            "y_mean": y_mean,
            "y_std": y_std,
            "n_train": n_train,
            "n_norm": n_norm,
            "n_test": n_test,
            "d_raw": d,
            "class_neg": class_neg,
            "class_pos": class_pos,
        }

    else:
        train_idx = perm[:n_train]
        test_idx = perm[n_train:]

        X_train = X[train_idx]
        y_train = y[train_idx]
        X_test = X[test_idx]
        y_test = y[test_idx]

        stats = {
            "X_mean": None,
            "X_std": None,
            "y_mean": None,
            "y_std": None,
            "n_train": n_train,
            "n_norm": 0,
            "n_test": n_total - n_train,
            "d_raw": d,
            "class_neg": class_neg,
            "class_pos": class_pos,
        }

    return X_train, y_train, X_test, y_test, stats


def make_alpha_and_sigmas_tau(n, v, alpha, rho, tau):
    k = np.arange(1, n + 1)
    
    if alpha == -1:
        etas = v / (n * (k / n + tau))
    else:
        etas = v / n * (1.0 - k / n) ** alpha
        
    etas2 = etas ** 2
    diffs = etas2[:-1] - etas2[1:]
    last = etas2[-1]
    sigmas2 = np.concatenate([diffs, [last]]) / (rho ** 2)
    sigmas = np.sqrt(sigmas2)
    return etas, sigmas


def compute_loss_dataset(theta, X, y):
    residuals = X @ theta - y
    return 0.5 * np.mean(residuals ** 2)


def sgd_step_dataset(theta, x, y, eta, C_clip, no_clip=False):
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


def dp_sgd_step_dataset(theta, x, y, eta, C_clip, sigma_step, no_clip=False, no_noise=False):
    theta = sgd_step_dataset(theta, x, y, eta, C_clip, no_clip=no_clip)

    if no_noise:
        return theta
    else:
        d = theta.shape[0]
        noise = np.random.normal(0.0, 1.0, size=d)
        theta = theta + 2.0 * C_clip * sigma_step * noise
        return theta


def run_dp_sgd_dataset(X_train, y_train, X_test, y_test, etas, C_clip, sigmas, test_interval, no_clip=False, no_noise=False):
    n, d = X_train.shape

    theta = np.zeros(d)
    test_losses = [compute_loss_dataset(theta, X_test, y_test)]

    perm = np.random.permutation(n)
    X_train = X_train[perm]
    y_train = y_train[perm]

    for k in range(n):
        eta_k = etas[k]
        sigma_k = sigmas[k]

        x = X_train[k]
        y = y_train[k]

        theta = dp_sgd_step_dataset(theta, x, y, eta_k, C_clip, sigma_k, no_clip=no_clip, no_noise=no_noise)

        if (k + 1) % test_interval == 0 or k == n - 1:
            test_losses.append(compute_loss_dataset(theta, X_test, y_test))

    return theta, test_losses