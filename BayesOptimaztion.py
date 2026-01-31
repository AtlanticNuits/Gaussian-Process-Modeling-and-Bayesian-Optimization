import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from scipy.stats import qmc, norm
from scipy.stats import ttest_rel

from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel


# ==============================
# 0) Utilities
# ==============================
def EI_min(mu, sig, fbest, eps=1e-12):
    """Expected Improvement for MINIMIZATION."""
    sig = np.maximum(sig, eps)
    z = (fbest - mu) / sig
    ei = (fbest - mu) * norm.cdf(z) + sig * norm.pdf(z)
    return np.maximum(ei, 0.0)


def safe_gap(best_init, best_found, global_best, eps=1e-12):
    """
    gap = (best_init - best_found) / (best_init - global_best)
    Safe against division-by-zero / numerical issues.
    """
    denom = best_init - global_best
    if np.isfinite(denom) and abs(denom) > eps:
        g = (best_init - best_found) / denom
        # 数值上允许略超界，clip 一下更稳
        return float(np.clip(g, -1e3, 1e3))
    else:
        # 如果 init 已经等于全局最优（或几乎等于），那“改进空间”为 0；
        # 这时 gap 没意义，我们定义为 0（或你也可以定义为 np.nan）
        return 0.0


def best_so_far(y):
    """Return array of best-so-far values (minimization)."""
    y = np.asarray(y, dtype=float)
    out = np.empty_like(y)
    cur = np.inf
    for i, v in enumerate(y):
        if v < cur:
            cur = v
        out[i] = cur
    return out


def ensure_2d(X):
    X = np.asarray(X)
    if X.ndim == 1:
        X = X.reshape(1, -1)
    return X


# ==============================
# 1) Branin
# ==============================
def branin(X):
    X = ensure_2d(X)
    x1 = X[:, 0]
    x2 = X[:, 1]
    y = (x2 - 5.1/(4*np.pi*np.pi)*x1**2 + 5/np.pi*x1 - 6)**2 + 10*(1 - 1/(8*np.pi))*np.cos(x1) + 10
    return y


def branin_bo_one_run(seed=67, T=30, grid_n=200, alpha=1e-6):
    """
    Branin BO with EI on a grid.
    Returns:
      y_obs (len=5+T),
      besthist (len=1+T) with best-so-far after each new point,
      gap_hist (len=1+T) in terms of best-so-far gap
    """
    # ----- init 5 points Sobol -----
    sampler = qmc.Sobol(d=2, scramble=True, seed=seed)
    U = sampler.random(n=5)
    X = np.zeros_like(U)
    X[:, 0] = U[:, 0]*15 - 5
    X[:, 1] = U[:, 1]*15

    y = branin(X)
    ylog = np.log1p(y)

    ker = RBF(length_scale=1.0)
    gp = GaussianProcessRegressor(kernel=ker, alpha=alpha, normalize_y=True,
                                  n_restarts_optimizer=10, random_state=seed)
    gp.fit(X, ylog)

    # grid for EI
    x1 = np.linspace(-5, 10, grid_n)
    x2 = np.linspace(0, 15, grid_n)
    X1, X2 = np.meshgrid(x1, x2)
    Xcand = np.column_stack([X1.ravel(), X2.ravel()])

    # Branin global min (known)
    global_best = 0.397887

    # gap based on best-so-far in ORIGINAL y space (not log)
    y_best = y.min()
    best_init = y[:5].min()
    besthist = [y_best]
    gap_hist = [safe_gap(best_init, y_best, global_best)]

    for t in range(T):
        mu, sig = gp.predict(Xcand, return_std=True)
        fbest = ylog.min()
        ei = EI_min(mu, sig, fbest)

        # avoid selecting already evaluated points (grid-based approximate)
        d = ((Xcand[:, None, :] - X[None, :, :])**2).sum(axis=2)
        ei[np.min(d, axis=1) < 1e-8] = -1e30

        idx = int(np.argmax(ei))
        xnext = Xcand[idx:idx+1]
        ynext = branin(xnext)[0]

        X = np.vstack([X, xnext])
        y = np.append(y, ynext)
        ylog = np.log1p(y)

        # refit
        gp = GaussianProcessRegressor(kernel=gp.kernel_, alpha=alpha, normalize_y=True,
                                      n_restarts_optimizer=3, random_state=seed)
        gp.fit(X, ylog)

        y_best = y.min()
        besthist.append(y_best)
        gap_hist.append(safe_gap(best_init, y_best, global_best))

    return y, np.array(besthist), np.array(gap_hist)


# ==============================
# 2) BO / Random Search on tabular datasets (SVM / LDA)
# ==============================
def bo_on_table_one_run(Xall, yall, kernel, seed=67, T=30, alpha=1e-6):
    """
    BO(EI) over a finite table (candidate set = Xall).
    Returns:
      y_obs (len=5+T),
      besthist (len=1+T) best-so-far of observed y,
      gap_hist (len=1+T) with best-so-far gap
    """
    Xall = np.asarray(Xall, dtype=float)
    yall = np.asarray(yall, dtype=float)

    rng = np.random.default_rng(seed)
    idx0 = rng.choice(len(Xall), size=5, replace=False)
    X = Xall[idx0]
    y = yall[idx0]

    gp = GaussianProcessRegressor(
        kernel=kernel, alpha=alpha, normalize_y=True,
        n_restarts_optimizer=10, random_state=seed
    )
    gp.fit(X, y)

    global_best = float(np.min(yall))
    best_init = float(np.min(y[:5]))
    besthist = [float(np.min(y))]
    gap_hist = [safe_gap(best_init, besthist[-1], global_best)]

    for t in range(T):
        mu, sig = gp.predict(Xall, return_std=True)
        fbest = float(np.min(y))
        ei = EI_min(mu, sig, fbest)

        # avoid already selected points
        d = ((Xall[:, None, :] - X[None, :, :])**2).sum(axis=2)
        ei[np.min(d, axis=1) < 1e-12] = -1e30

        idx = int(np.argmax(ei))
        xnext = Xall[idx:idx+1]
        ynext = float(yall[idx])

        X = np.vstack([X, xnext])
        y = np.append(y, ynext)

        gp = GaussianProcessRegressor(
            kernel=gp.kernel_, alpha=alpha, normalize_y=True,
            n_restarts_optimizer=3, random_state=seed
        )
        gp.fit(X, y)

        cur_best = float(np.min(y))
        besthist.append(cur_best)
        gap_hist.append(safe_gap(best_init, cur_best, global_best))

    return y, np.array(besthist), np.array(gap_hist)


def random_search_one_run(Xall, yall, seed=67, budget=35):
    """
    Random search baseline with same initial 5 + (budget-5) random picks.
    Returns:
      y_obs (len=budget),
      besthist (len=budget-4) ??? 这里我们对齐 BO 的 1+T：只返回 1+T 的 best-so-far
    Note: we want to compare BO with 30 additional points => total 35 observations.
    We will return:
      besthist_1plusT length = 1 + T (where T=30), defined after each new point from 6..35
      gap_hist_1plusT length = 1 + T
    """
    Xall = np.asarray(Xall)
    yall = np.asarray(yall, dtype=float)

    rng = np.random.default_rng(seed)
    idx0 = rng.choice(len(Xall), size=5, replace=False)
    used = list(idx0)

    # pick remaining with replacement allowed (typical RS); can change to no-replace if you prefer
    while len(used) < budget:
        used.append(int(rng.integers(0, len(Xall))))

    y_obs = yall[used]
    # best after init+each step (aligned to BO’s 1+T points)
    # BO besthist is length 1+T starting from init best then each new point
    # RS here: init best at 5 obs, then after each of next T points
    init_best = float(np.min(y_obs[:5]))
    besthist = [init_best]
    for k in range(6, 5 + (budget-5) + 1):
        besthist.append(float(np.min(y_obs[:k])))

    besthist = np.array(besthist)  # length = 1 + (budget-5)
    return y_obs, besthist


def rs_gap_hist_from_besthist(besthist, best_init, global_best):
    return np.array([safe_gap(best_init, b, global_best) for b in besthist])


# ==============================
# 3) Plot + Stats
# ==============================
def plot_learning_curve(gap_bo_runs, gap_rs_runs, title):
    gap_bo_runs = np.asarray(gap_bo_runs)  # (R, 1+T)
    gap_rs_runs = np.asarray(gap_rs_runs)  # (R, 1+T)
    mean_bo = gap_bo_runs.mean(axis=0)
    mean_rs = gap_rs_runs.mean(axis=0)

    x = np.arange(0, mean_bo.shape[0])  # 0..T
    # x=0 表示初始5点后的 gap；x=30 表示总共 35 点后的 gap
    plt.figure()
    plt.plot(x, mean_bo, label="BO(EI)")
    plt.plot(x, mean_rs, label="Random")
    plt.xlabel("BO iterations (0 means after init 5 points)")
    plt.ylabel("Average gap")
    plt.title(title)
    plt.legend()
    plt.show()


def paired_ttest_at_T(gap_bo_runs, gap_rs_runs, name, T_index=-1):
    gap_bo_runs = np.asarray(gap_bo_runs)
    gap_rs_runs = np.asarray(gap_rs_runs)
    t, p = ttest_rel(gap_bo_runs[:, T_index], gap_rs_runs[:, T_index])
    print(f"\nPaired t-test {name} at final step: p-value = {p}")
    return p


def find_speedup_point(gap_bo_runs, gap_rs_runs, step=5):
    """
    Find smallest p such that RS at p has no significant difference vs BO at final (p-value>0.05).
    Here p is index in 0..T corresponding to init+steps.
    """
    gap_bo_runs = np.asarray(gap_bo_runs)
    gap_rs_runs = np.asarray(gap_rs_runs)

    bo_final = gap_bo_runs[:, -1]
    T = gap_rs_runs.shape[1] - 1

    for p in range(0, T+1, step):
        rs_p = gap_rs_runs[:, p]
        _, pval = ttest_rel(bo_final, rs_p)
        if pval > 0.05:
            return p, pval
    return None, None


# ==============================
# 4) MAIN: load data + run experiments
# ==============================
# ---- change these paths ----
SVM_CSV = Path("/Users/junlinwang/Desktop/Byesianfianls/svm.csv")
LDA_CSV = Path("/Users/junlinwang/Desktop/Byesianfianls/lda.csv")

svm_df = pd.read_csv(SVM_CSV, header=None)
lda_df = pd.read_csv(LDA_CSV, header=None)

X_svm = svm_df.iloc[:, :3].values
y_svm = svm_df.iloc[:, 3].values.astype(float)

X_lda = lda_df.iloc[:, :3].values
y_lda = lda_df.iloc[:, 3].values.astype(float)

ker_table = ConstantKernel(1.0) * RBF(length_scale=1.0)

NRUNS = 20
T = 30
RS_BUDGET =150  # 5 init + 30 more, aligned with BO

# store per-run gap curves (shape: (NRUNS, 1+T))
gap_bo_branin_runs = []
gap_rs_branin_runs = []

gap_bo_svm_runs = []
gap_rs_svm_runs = []

gap_bo_lda_runs = []
gap_rs_lda_runs = []

# also store final scalar gaps for boxplots
final_gap_bo_branin = []
final_gap_rs_branin = []

final_gap_bo_svm = []
final_gap_rs_svm = []

final_gap_bo_lda = []
final_gap_rs_lda = []

print("=== Running experiments ===")
for r in range(NRUNS):
    seed = 100 + r

    # -------- Branin --------
    _, _, gap_bo = branin_bo_one_run(seed=seed, T=T)
    # RS on Branin: sample points uniformly from domain
    # For fairness, we do random search on continuous domain by sampling Sobol/Uniform
    # but easiest: just use Sobol/Uniform and evaluate directly (budget=35)
    rng = np.random.default_rng(seed)
    U = rng.random((RS_BUDGET, 2))
    Xrs = np.zeros_like(U)
    Xrs[:, 0] = U[:, 0]*15 - 5
    Xrs[:, 1] = U[:, 1]*15
    yrs = branin(Xrs)

    global_best_branin = 0.397887
    best_init_branin = float(np.min(yrs[:5]))
    besthist_rs = [best_init_branin]
    for k in range(6, RS_BUDGET + 1):
        besthist_rs.append(float(np.min(yrs[:k])))
    gap_rs = np.array([safe_gap(best_init_branin, b, global_best_branin) for b in besthist_rs])

    gap_bo_branin_runs.append(gap_bo)
    gap_rs_branin_runs.append(gap_rs)

    final_gap_bo_branin.append(float(gap_bo[-1]))
    final_gap_rs_branin.append(float(gap_rs[-1]))

    # -------- SVM --------
    y_obs_bo, besthist_bo, gap_bo = bo_on_table_one_run(X_svm, y_svm, ker_table, seed=seed, T=T)
    y_obs_rs, besthist_rs = random_search_one_run(X_svm, y_svm, seed=seed, budget=RS_BUDGET)

    global_best = float(np.min(y_svm))
    best_init = float(np.min(y_obs_rs[:5]))  # 用 RS 的 init 定义，和你原逻辑一致（同一个 seed 下两者 init 分布相似）
    gap_rs = rs_gap_hist_from_besthist(besthist_rs, best_init, global_best)

    gap_bo_svm_runs.append(gap_bo)
    gap_rs_svm_runs.append(gap_rs)

    final_gap_bo_svm.append(float(gap_bo[-1]))
    final_gap_rs_svm.append(float(gap_rs[-1]))

    # -------- LDA --------
    y_obs_bo, besthist_bo, gap_bo = bo_on_table_one_run(X_lda, y_lda, ker_table, seed=seed, T=T)
    y_obs_rs, besthist_rs = random_search_one_run(X_lda, y_lda, seed=seed, budget=RS_BUDGET)

    global_best = float(np.min(y_lda))
    best_init = float(np.min(y_obs_rs[:5]))
    gap_rs = rs_gap_hist_from_besthist(besthist_rs, best_init, global_best)

    gap_bo_lda_runs.append(gap_bo)
    gap_rs_lda_runs.append(gap_rs)

    final_gap_bo_lda.append(float(gap_bo[-1]))
    final_gap_rs_lda.append(float(gap_rs[-1]))

print("\n=== Final mean gaps (scalar, last step) ===")
print("Branin BO mean =", np.mean(final_gap_bo_branin))
print("Branin RS mean =", np.mean(final_gap_rs_branin))
print("SVM    BO mean =", np.mean(final_gap_bo_svm))
print("SVM    RS mean =", np.mean(final_gap_rs_svm))
print("LDA    BO mean =", np.mean(final_gap_bo_lda))
print("LDA    RS mean =", np.mean(final_gap_rs_lda))

# ==============================
# 5) Boxplots (final scalar gaps)
# ==============================
#plt.figure()
#plt.boxplot([final_gap_bo_branin, final_gap_rs_branin], labels=["BO", "Random"])
#plt.title("Final gap comparison on Branin")
#plt.show()

#plt.figure()
#plt.boxplot([final_gap_bo_svm, final_gap_rs_svm], labels=["BO", "Random"])
#plt.title("Final gap comparison on SVM")
#plt.show()

#plt.figure()
#plt.boxplot([final_gap_bo_lda, final_gap_rs_lda], labels=["BO", "Random"])
#plt.title("Final gap comparison on LDA")
#plt.show()

# ==============================
# 6) Learning curves (mean gap vs iterations)
# ==============================
#plot_learning_curve(gap_bo_branin_runs, gap_rs_branin_runs, "Learning curve (gap) on Branin")
#plot_learning_curve(gap_bo_svm_runs, gap_rs_svm_runs, "Learning curve (gap) on SVM")
#plot_learning_curve(gap_bo_lda_runs, gap_rs_lda_runs, "Learning curve (gap) on LDA")

# ==============================
# 6.5) Mean gap at specific observation counts
# ==============================
def mean_gap_at_points(gap_runs, points, name):
    gap_runs = np.asarray(gap_runs)  # shape: (NRUNS, 1+T)
    print(f"\n{name}")
    for p in points:
        if p < gap_runs.shape[1]:
            print(f"mean gap at {p} obs = {gap_runs[:, p].mean():.4f}")
        else:
            print(f"mean gap at {p} obs = N/A")

points = [30, 60, 90, 120, 150]

# Branin
mean_gap_at_points(gap_bo_branin_runs, points, "Branin BO")
mean_gap_at_points(gap_rs_branin_runs, points, "Branin Random")

# SVM
mean_gap_at_points(gap_bo_svm_runs, points, "SVM BO")
mean_gap_at_points(gap_rs_svm_runs, points, "SVM Random")

# LDA
mean_gap_at_points(gap_bo_lda_runs, points, "LDA BO")
mean_gap_at_points(gap_rs_lda_runs, points, "LDA Random")

# ==============================
# 7) Paired t-tests at final step
# ==============================
paired_ttest_at_T(gap_bo_branin_runs, gap_rs_branin_runs, "Branin", T_index=-1)
paired_ttest_at_T(gap_bo_svm_runs, gap_rs_svm_runs, "SVM", T_index=-1)
paired_ttest_at_T(gap_bo_lda_runs, gap_rs_lda_runs, "LDA", T_index=-1)

# ==============================
# 8) Speedup point (RS needs how many steps to match BO final?)
# ==============================
p, pval = find_speedup_point(gap_bo_branin_runs, gap_rs_branin_runs, step=5)
print(f"\nBranin speedup: RS reaches BO-final (ns) at step={p}, p-value={pval}")

p, pval = find_speedup_point(gap_bo_svm_runs, gap_rs_svm_runs, step=5)
print(f"SVM speedup:    RS reaches BO-final (ns) at step={p}, p-value={pval}")

p, pval = find_speedup_point(gap_bo_lda_runs, gap_rs_lda_runs, step=5)
print(f"LDA speedup:    RS reaches BO-final (ns) at step={p}, p-value={pval}")