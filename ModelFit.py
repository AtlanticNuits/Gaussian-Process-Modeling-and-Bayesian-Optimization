import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import qmc
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel
import pandas as pd

#1 Sample 32 points from branin function with sobol method
sampler=qmc.Sobol(d=2,scramble=True,seed=67)
D_sample_unit=sampler.random(n=32)
D_sample=np.zeros_like(D_sample_unit)
D_sample[:,0]=D_sample_unit[:,0]*15-5
D_sample[:,1]=D_sample_unit[:,1]*15

#2 Fit gaussian process model
kernel=ConstantKernel(1.0)*RBF(length_scale=1.0)
gp=GaussianProcessRegressor(kernel,alpha=1e-6,normalize_y=True)
D_sample_y=np.zeros(32)

X1=D_sample[:,0]
X2=D_sample[:,1]
D_sample_y=(X2-5.1/(4*np.pi*np.pi)*X1*X1+5/np.pi*X1-6)**2+10*(1-1/(8*np.pi))*np.cos(X1)+10

gp.fit(D_sample,D_sample_y)
print(gp.kernel_)

#3 GaussianProcess Posterior mean heatmap
x1 = np.linspace(-5, 10, 200)
x2 = np.linspace(0, 15, 200)
X1g, X2g = np.meshgrid(x1, x2)
X_test = np.column_stack([X1g.ravel(), X2g.ravel()])
X_test.shape == (200*200, 2)
mu, sigma = gp.predict(X_test, return_std=True)
mu_grid = mu.reshape(X1g.shape)        
sigma_grid = sigma.reshape(X1g.shape)  
plt.figure(figsize=(7,5))
plt.imshow(
    mu_grid,
    extent=[x1.min(), x1.max(), x2.min(), x2.max()],
    origin="lower",
    aspect="auto"
)
plt.colorbar(label="Posterior mean")
plt.scatter(D_sample[:,0], D_sample[:,1],
            c="red", s=15, edgecolors="k", label="train pts")
plt.xlabel("x1")
plt.ylabel("x2")
plt.title("GP posterior mean heatmap")
plt.legend()
plt.show()


#4 GaussianProcess Posterior std
mu_grid = mu.reshape(X1g.shape) 
sigma_grid = sigma.reshape(X1g.shape)
plt.figure(figsize=(7,5))
plt.imshow(
    sigma_grid,
    extent=[x1.min(), x1.max(), x2.min(), x2.max()],
    origin="lower",
    aspect="auto"
)
plt.colorbar(label="Posterior std (sigma)")
plt.scatter(D_sample[:,0], D_sample[:,1], s=20, c="red", edgecolors="k", label="train pts")
plt.xlabel("x1")
plt.ylabel("x2")
plt.title("GP posterior standard deviation heatmap")
plt.legend()
plt.show()

#5 kernel density estimate of the z-scores of the residuals
# True Branin on the same grid points
x1t = X_test[:, 0]
x2t = X_test[:, 1]
y_true = (x2t - 5.1/(4*np.pi*np.pi)*x1t**2 + 5/np.pi*x1t - 6)**2 + 10*(1-1/(8*np.pi))*np.cos(x1t) + 10

# residuals between posterior mean and true values
resid = mu-y_true

# z-scores: standardize by predictive std (add tiny eps to avoid divide-by-zero)
eps=1e-12
z=resid / (sigma + eps)
from scipy.stats import gaussian_kde, norm

# KDE
kde = gaussian_kde(z)
xs = np.linspace(-5, 5, 400)

plt.figure(figsize=(7,5))
plt.plot(xs, kde(xs), label="KDE of z-scores")
plt.plot(xs, norm.pdf(xs), '--', label="N(0,1) pdf")
plt.xlabel("z-score = (mu - y_true) / sigma")
plt.ylabel("density")
plt.title("Calibration check: z-score KDE vs Standard Normal")
plt.legend()
plt.show()

print("z mean =", z.mean(), "z std =", z.std())


6#log transformation to the output of the Branin function
#6.1 log-transform training outputs (use log1p for numerical safety)
D_sample_y_log = np.log1p(D_sample_y)

#6.2 Fit GP in log-output space
kernel_log = ConstantKernel(1.0, (1e-2, 1e3)) * RBF(length_scale=1.0, length_scale_bounds=(1e-2, 1e2))
gp_log = GaussianProcessRegressor(
    kernel=kernel_log,
    alpha=1e-6,
    normalize_y=True,
    n_restarts_optimizer=10,
    random_state=67
)
gp_log.fit(D_sample, D_sample_y_log)

print("Learned kernel (log space):", gp_log.kernel_)
print("Log marginal likelihood (original y):",
      gp.log_marginal_likelihood(gp.kernel_.theta))
print("Log marginal likelihood (log y):",
      gp_log.log_marginal_likelihood(gp_log.kernel_.theta))


#6.3 Posterior prediction in log space
mu_log, sigma_log = gp_log.predict(X_test, return_std=True)
mu_log_grid = mu_log.reshape(X1g.shape)
sigma_log_grid = sigma_log.reshape(X1g.shape)

#6.4 Posterior mean heatmap (log space)
plt.figure(figsize=(7,5))
plt.imshow(
    mu_log_grid,
    extent=[x1.min(), x1.max(), x2.min(), x2.max()],
    origin="lower",
    aspect="auto"
)
plt.colorbar(label="Posterior mean (log1p y)")
plt.scatter(D_sample[:,0], D_sample[:,1],
            c="red", s=15, edgecolors="k", label="train pts")
plt.xlabel("x1")
plt.ylabel("x2")
plt.title("GP posterior mean heatmap (log-transformed output)")
plt.legend()
plt.show()

#6.5 Posterior std heatmap (log space)
plt.figure(figsize=(7,5))
plt.imshow(
    sigma_log_grid,
    extent=[x1.min(), x1.max(), x2.min(), x2.max()],
    origin="lower",
    aspect="auto"
)
plt.colorbar(label="Posterior std (log1p y)")
plt.scatter(D_sample[:,0], D_sample[:,1],
            c="red", s=15, edgecolors="k", label="train pts")
plt.xlabel("x1")
plt.ylabel("x2")
plt.title("GP posterior std heatmap (log-transformed output)")
plt.legend()
plt.show()


#6.6 Calibration check in log space (z-score KDE)
y_true_log=np.log1p(y_true)
resid_log=mu_log - y_true_log
z_log=resid_log/(sigma_log + 1e-12)

kde_log = gaussian_kde(z_log)
xs = np.linspace(-5, 5, 400)

plt.figure(figsize=(7,5))
plt.plot(xs, kde_log(xs), label="KDE of z-scores (log space)")
plt.plot(xs, norm.pdf(xs), '--', label="N(0,1) pdf")
plt.xlabel("z-score (log space)")
plt.ylabel("density")
plt.title("Calibration check (log-transformed output)")
plt.legend()
plt.show()

print("z_log mean =", z_log.mean(), "z_log std =", z_log.std())

#7 Bayesian Information Criterion (BIC)
def compute_BIC(gp_model, n_samples):
    log_marginal_likelihood = gp_model.log_marginal_likelihood(
        gp_model.kernel_.theta
    )
    num_params = len(gp_model.kernel_.theta)
    BIC = num_params * np.log(n_samples) - 2 * log_marginal_likelihood
    return BIC

n_samples = D_sample.shape[0]

bic_log_baseline = compute_BIC(gp_log, n_samples)
print("Baseline log-GP kernel:", gp_log.kernel_)
print("Baseline log-GP BIC:", bic_log_baseline)
kernels_to_try = {
    "RBF": RBF(length_scale=1.0),
    "Const * RBF": ConstantKernel(1.0) * RBF(length_scale=1.0),
}
bic_results = {}

for name, kernel in kernels_to_try.items():
    gp_tmp = GaussianProcessRegressor(
        kernel=kernel,
        alpha=1e-6,
        normalize_y=True,
        n_restarts_optimizer=5,
        random_state=67
    )
    gp_tmp.fit(D_sample, D_sample_y_log)
    
    bic=compute_BIC(gp_tmp, n_samples)
    bic_results[name]=bic
    
    print("\nModel:", name)
    print("Learned kernel:", gp_tmp.kernel_)
    print("BIC:", bic)
best_model_name=min(bic_results, key=bic_results.get)
best_bic=bic_results[best_model_name]

print("\nBest GP model based on BIC:")
print("  Model:", best_model_name)
print("  BIC:", best_bic)


#8outcomes of  SVM and LDA datasets
import pandas as pd

#8.1load SVM dataset
svm_df=pd.read_csv("/Users/junlinwang/Desktop/Byesianfianls/svm.csv", header=None)
X_svm=svm_df.iloc[:, :3].values
y_svm=svm_df.iloc[:, 3].values

#8.2load LDA dataset
lda_df=pd.read_csv("/Users/junlinwang/Desktop/Byesianfianls/lda.csv", header=None)
X_lda=lda_df.iloc[:, :3].values
y_lda=lda_df.iloc[:, 3].values

def gp_model_search_32(X, y, seed=67):
    np.random.seed(seed)
    idx = np.random.choice(len(X), 32, replace=False)
    X_sub = X[idx]
    y_sub = y[idx]

    kernels = {
        "RBF": RBF(length_scale=1.0),
        "Const * RBF": ConstantKernel(1.0) * RBF(length_scale=1.0),
    }

    bic_results = {}

    for name, kernel in kernels.items():
        gp = GaussianProcessRegressor(
            kernel=kernel,
            alpha=1e-6,
            normalize_y=True,
            n_restarts_optimizer=5,
            random_state=seed
        )
        gp.fit(X_sub, y_sub)

        log_ml = gp.log_marginal_likelihood(gp.kernel_.theta)
        num_params = len(gp.kernel_.theta)
        bic = num_params * np.log(32) - 2 * log_ml
        bic_results[name] = bic

        print("\nModel:", name)
        print("  Learned kernel:", gp.kernel_)
        print("  BIC:", bic)

    best_model = min(bic_results, key=bic_results.get)
    print("\nBest GP model:", best_model)
    print("Best BIC:", bic_results[best_model])

    return best_model, bic_results


print("\n===== SVM dataset =====")
best_svm_model, svm_bic = gp_model_search_32(X_svm, y_svm)

print("\n===== LDA dataset =====")
best_lda_model, lda_bic = gp_model_search_32(X_lda, y_lda)