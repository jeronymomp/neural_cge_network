# =============================================================================
# Packages
# =============================================================================
import numpy as np
from statsmodels.tsa.arima_process import ArmaProcess


# =============================================================================
# Ground truth
# =============================================================================
def elasticity_at_means(mean_fn, X, rel_step=1e-5):
    """Elasticity of the noiseless conditional mean m(x) at the sample means.

        e_j = dm/dx_j (x_bar) * x_bar_j / m(x_bar)

    computed by central finite differences.  This single definition is used
    as the ground truth in every DGP:
      * linear / factor / dynamic:  e_j = beta_j x_bar_j / (x_bar' beta)
      * Cobb-Douglas:               e_j = alpha_j (exactly)
      * interactions:               e = (b1 x1, 2 b2 x2^2, b3 x3) / m   at x_bar
      * irrelevant features:        e_j = 0
    """
    x_bar = X.mean(axis=0).astype(float)
    m0 = float(mean_fn(x_bar[None, :])[0])
    e = np.zeros(X.shape[1])
    for j in range(X.shape[1]):
        h = rel_step * max(abs(x_bar[j]), 1e-8)
        up, dn = x_bar.copy(), x_bar.copy()
        up[j] += h
        dn[j] -= h
        d = (mean_fn(up[None, :])[0] - mean_fn(dn[None, :])[0]) / (2 * h)
        e[j] = d * x_bar[j] / m0
    return e


def local_elasticities(mean_fn, X, rel_step=1e-5):
    """Pointwise elasticities of m(x) at every row of X (central finite differences):
    e_ij = dm/dx_j (x_i) * x_ij / m(x_i)."""
    X = np.asarray(X, float)
    m0 = mean_fn(X)
    E = np.zeros_like(X)
    for j in range(X.shape[1]):
        h = rel_step * np.maximum(np.abs(X[:, j]), 1e-8)
        up, dn = X.copy(), X.copy()
        up[:, j] += h
        dn[:, j] -= h
        E[:, j] = (mean_fn(up) - mean_fn(dn)) / (2 * h) * X[:, j] / m0
    return E


# =============================================================================
# Class for DGPs
# =============================================================================
class DGPGenerator:
    """Synthetic Data Generating Processes used in Section 4 of the paper.

    Every generator returns (X, y, mean_fn, coefs) where mean_fn(X) is the
    noiseless conditional mean E[y | X] used to compute the ground truth with
    `elasticity_at_means`.  Irrelevant features (distractors) have a zero
    coefficient; in the linear-type DGPs they come from the same feature
    process as the relevant ones.
    """

    # -------------------------------------------------------------------------
    # Coefficient generators
    # -------------------------------------------------------------------------
    @staticmethod
    def generate_betas_sum_1(p, rng):
        b = rng.random(p)
        return b / b.sum()

    @staticmethod
    def generate_betas_positive(p, rng, low=0.1, high=1.0):
        return rng.uniform(low, high, size=p)

    # -------------------------------------------------------------------------
    # Feature generators
    # -------------------------------------------------------------------------
    @staticmethod
    def uniform_features(n, p, rng, eps=1e-6):
        return rng.uniform(eps, 1, size=(n, p))

    @staticmethod
    def factor_features(n, p, rng, k=2):
        F = rng.normal(0, 1, size=(n, k))
        Lambda = rng.uniform(0.5, 1.5, size=(k, p))
        V = rng.normal(0, 0.5, size=(n, p))
        return np.abs(F @ Lambda + V)

    @staticmethod
    def _stationary_ar(p, rng):
        while True:
            coefs = rng.uniform(-0.9, 0.9, size=p)
            if ArmaProcess(np.r_[1, -coefs], np.array([1.0])).isstationary:
                return coefs

    @staticmethod
    def time_series_features(n, p, rng, ma=True, level=3.0, burnin=200, floor=0.05):
        """AR(p_i) or ARMA(p_i, 1) features, p_i in {1,2,3}.

        Each series is standardised to unit variance and shifted to mean
        `level` so that features are strictly positive (needed for
        elasticities and for the Cobb-Douglas log transform); the rare values
        below `floor` (P ~ 0.2%) are clipped.
        """
        cols = []
        for _ in range(p):
            lags = int(rng.integers(1, 4))
            ar = DGPGenerator._stationary_ar(lags, rng)
            ma_coef = [rng.uniform(-0.5, 0.5)] if ma else []
            proc = ArmaProcess(np.r_[1, -ar], np.r_[1, np.array(ma_coef)])
            z = proc.generate_sample(nsample=n + burnin,
                                     distrvs=lambda size: rng.standard_normal(size))[burnin:]
            z = (z - z.mean()) / z.std()
            cols.append(np.maximum(level + z, floor))
        return np.column_stack(cols)

    # -------------------------------------------------------------------------
    # DGPs
    # -------------------------------------------------------------------------
    @staticmethod
    def linear(n, p, rng, features="uniform", n_irrelevant=0):
        """y = X beta + e.  The last `n_irrelevant` columns have beta = 0 and are
        generated jointly with the relevant ones (so, in the factor design,
        distractors share the common factors and are correlated with them)."""
        q = p + n_irrelevant
        if features == "uniform":
            X = DGPGenerator.uniform_features(n, q, rng)
        elif features == "factor":
            X = DGPGenerator.factor_features(n, q, rng)
        elif features == "arma":
            X = DGPGenerator.time_series_features(n, q, rng, ma=True)
        elif features == "ar":
            X = DGPGenerator.time_series_features(n, q, rng, ma=False)
        else:
            raise ValueError(features)
        beta = np.r_[DGPGenerator.generate_betas_positive(p, rng), np.zeros(n_irrelevant)]
        mean_fn = lambda Z: Z @ beta
        y = mean_fn(X) + rng.normal(0, 0.1, size=n)
        return X, y, mean_fn, beta

    @staticmethod
    def cobb_douglas(n, p, rng, eps=1e-6):
        X = DGPGenerator.uniform_features(n, p, rng, eps)
        alphas = DGPGenerator.generate_betas_sum_1(p, rng)
        mean_fn = lambda Z: np.exp(np.log(Z) @ alphas)
        y = mean_fn(X)
        return X, y, mean_fn, alphas

    @staticmethod
    def nonlinear_interactions(n, rng):
        X = DGPGenerator.uniform_features(n, 2, rng)
        X = np.column_stack((X, X[:, 0] * X[:, 1]))   # observed features: x1, x2, x1*x2
        b = DGPGenerator.generate_betas_positive(3, rng)
        mean_fn = lambda Z: b[0] * Z[:, 0] + b[1] * Z[:, 1] ** 2 + b[2] * Z[:, 2]
        y = mean_fn(X) + rng.normal(0, 0.1, size=n)
        return X, y, mean_fn, b

    # -------------------------------------------------------------------------
    # Constant-elasticity DGPs with multiplicative error (revised Section 4)
    # -------------------------------------------------------------------------
    @staticmethod
    def lognormal_features(n, q, rng, rho=0.0, sd=0.5):
        """x = exp(z), z ~ N(0, sd^2 [(1-rho) I + rho 11']) (equicorrelated)."""
        C = sd ** 2 * ((1 - rho) * np.eye(q) + rho * np.ones((q, q)))
        return np.exp(rng.multivariate_normal(np.zeros(q), C, size=n))

    @staticmethod
    def multiplicative_cd(n, p, rng, n_irrelevant=0, rho=0.0, hetero=False,
                          translog=False, sigma=0.5):
        """y = m(x) * eta,  E[eta | x] = 1,  ln eta ~ N(-s2(x)/2, s2(x)).

        m(x) = exp(sum_j alpha_j ln x_j [+ 1/2 sum_jk gamma_jk ln x_j ln x_k])
        alpha_j ~ U(0.1, 0.6); gamma symmetric, U(-0.25, 0.25) (translog only).
        Homoskedastic: s2 = sigma^2.  Heteroskedastic: s2(x) = max(0.05, 0.4 + 0.4 ln x_1),
        so E[ln eta | x] depends on x_1 and OLS on logs is biased for alpha_1 by about -0.2
        (Santos Silva and Tenreyro, 2006), while estimators of the conditional mean are not.
        """
        q = p + n_irrelevant
        X = DGPGenerator.lognormal_features(n, q, rng, rho=rho)
        alpha = rng.uniform(0.1, 0.6, size=p)
        G = np.zeros((p, p))
        if translog:
            G = rng.uniform(-0.25, 0.25, size=(p, p))
            G = (G + G.T) / 2

        def mean_fn(Z):
            L = np.log(Z[:, :p])
            return np.exp(L @ alpha + 0.5 * np.einsum("ij,jk,ik->i", L, G, L))

        if hetero:
            s2 = np.maximum(0.05, 0.4 + 0.4 * np.log(X[:, 0]))
        else:
            s2 = np.full(n, sigma ** 2)
        u = rng.standard_normal(n) * np.sqrt(s2) - s2 / 2
        y = mean_fn(X) * np.exp(u)
        return X, y, mean_fn, alpha

    @staticmethod
    def ces(n, p, rng, n_irrelevant=2, sigma_range=(0.2, 0.4), noise=0.1):
        """CES with constant returns, y = m(x) * eta, E[eta | x] = 1:

            m(x) = (sum_j a_j x_j^r)^(1/r),  r = (s - 1)/s,  s ~ U(sigma_range),
            a_j ~ U(0.1, 0.6) normalised to sum to one; ln eta ~ N(-noise^2/2, noise^2).

        With s well below one (strong complementarity) the elasticities
        e_j(x) = a_j x_j^r / sum_k a_k x_k^r vary strongly across observations, so the
        constant-elasticity model is misspecified locally.  n_irrelevant extra inputs."""
        X = DGPGenerator.lognormal_features(n, p + n_irrelevant, rng)
        a = rng.uniform(0.1, 0.6, size=p)
        a = a / a.sum()
        s = rng.uniform(*sigma_range)
        r = (s - 1.0) / s

        def mean_fn(Z):
            return (Z[:, :p] ** r @ a) ** (1.0 / r)

        u = rng.standard_normal(n) * noise - noise ** 2 / 2
        return X, mean_fn(X) * np.exp(u), mean_fn

    # -------------------------------------------------------------------------
    # Distractors
    # -------------------------------------------------------------------------
    @staticmethod
    def add_distractors(X, mean_fn, k, rng):
        """Appends k irrelevant U(0,1) columns (Cobb-Douglas and interaction DGPs)."""
        n, p = X.shape
        Z = DGPGenerator.uniform_features(n, k, rng)
        new_mean = lambda W: mean_fn(W[:, :p])
        return np.hstack((X, Z)), new_mean

# =============================================================================
# =============================================================================
