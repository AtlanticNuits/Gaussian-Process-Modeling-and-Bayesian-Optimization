import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm, ttest_rel
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel

# ------------------------------------------------
# 1. Branin function
# ------------------------------------------------
def branin(X):
    x1 = X[:, 0]
    x2 = X[:, 1]
    y = (x2 - 5.1/(4*np.pi*np.pi)*x1**2 + 5/np.pi*x1 - 6)**2 \
        + 10*(1 - 1/(8*np.pi))*np.cos(x1) + 10
    return y


# ------------------------------------------------
# 2. Acquisition functions
# ------------------------------------------------
def EI_min(mu, sig, fbest, eps=1e-12):
    sig = np.maximum(sig, eps)
    z = (fbest - mu) / sig
    ei = (fbest - mu) * norm.cdf(z) + sig * norm.pdf(z)
    return np.maximum(ei, 0)


def UCB(mu, sig, beta=2.0):
    return mu - beta * sig   # minimizing


# ------------------------------------------------
# 3. Safe gap calculation (prevents NaN)
# ------------------------------------------------
def safe_gap(best_init, best_found, global_best):
    den = best_init - global_best
    if abs(den) < 1e-12:
        return 0.0
    return (best_init - best_found) / den


# ------------------------------------------------
# 4. Generic Bayesian Optimization on tabular dataset
# ------------------------------------------------
def BO_on_table(Xall, yall, ker, acquisition, seed=67, T=30):
    np.random.seed(seed)

    # initial random 5 points
    idx0 = np.random.choice(len(Xall), 5, replace=False)
    X = Xall[idx0]
    y = yall[idx0]

    gp = GaussianProcessRegressor(kernel=ker,
                                  alpha=1e-6,
                                  normalize_y=True,
                                  n_restarts_optimizer=5,
                                  random_state=seed)
    gp.fit(X, y)

    besthist = [y.min()]

    for t in range(T):
        mu, sig = gp.predict(Xall, return_std=True)
        fbest = y.min()