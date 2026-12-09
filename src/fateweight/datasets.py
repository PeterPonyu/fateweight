"""Deterministic synthetic bifurcation dataset generator and bundled example loader."""

from __future__ import annotations

from importlib import resources

import anndata as ad
import numpy as np
import pandas as pd


def make_synthetic_bifurcation(
    *,
    n_progenitor: int = 160,
    n_transition_per_branch: int = 70,
    n_terminal_per_fate: int = 100,
    n_vars: int = 55,
    noise_scale: float = 0.85,
    seed: int = 0,
) -> ad.AnnData:
    """Generate a lightweight synthetic bifurcating differentiation dataset as ``AnnData``.

    Creates a continuous Y-shaped differentiation manifold where a progenitor population
    (``"progenitor"``) bifurcates through intermediate states (``"transition"``) into two
    terminal fates (``"fate_A"`` and ``"fate_B"``), embedded into ``n_vars`` log-expression
    features via smooth latent loadings plus isotropic Gaussian noise.

    The default dimensions (500 cells x 55 genes) support the default ``n_comps=50`` PCA
    setting directly, execute in a fraction of a second, and exhibit clear thinning bias
    and inverse-probability recovery when either terminal population is selectively thinned.

    Parameters
    ----------
    n_progenitor
        Number of progenitor cells near the stem and bifurcation (default ``160``).
    n_transition_per_branch
        Number of intermediate cells per branch between progenitors and terminal fates
        (default ``70``, giving ``140`` transition cells total).
    n_terminal_per_fate
        Number of terminal cells per fate (default ``100`` for each of ``"fate_A"`` and
        ``"fate_B"``).
    n_vars
        Number of simulated gene features (default ``55``; must be ``>= 4``).
    noise_scale
        Standard deviation of additive Gaussian gene-expression noise (default ``0.85``).
    seed
        Random seed for deterministic generation (default ``0``).

    Returns
    -------
    anndata.AnnData
        Simulated dataset with:

        - ``X``: ``float32`` expression matrix of shape ``(n_obs, n_vars)``
        - ``obs["state"]``: categorical labels ``"progenitor"``, ``"transition"``,
          ``"fate_A"``, ``"fate_B"``
        - ``obs["branch"]``: underlying branch assignment (``"stem"``, ``"A"``, ``"B"``)
        - ``obs["pseudotime"]``: ground-truth developmental progress in ``[0, 1]``
        - ``obs["is_progenitor"]``: boolean indicator of progenitor cells
        - ``obs["true_fate_A"]``, ``obs["true_fate_B"]``: smooth latent fate propensities
        - ``uns["synthetic_params"]``: generation parameters
    """
    if n_progenitor < 10 or n_transition_per_branch < 10 or n_terminal_per_fate < 10:
        raise ValueError("n_progenitor, n_transition_per_branch, and n_terminal_per_fate must each be >= 10.")
    if n_vars < 4:
        raise ValueError(f"n_vars must be >= 4, got {n_vars}.")
    if noise_scale < 0.0 or not np.isfinite(noise_scale):
        raise ValueError(f"noise_scale must be finite and >= 0, got {noise_scale}.")

    rng = np.random.default_rng(int(seed))

    # 1. Progenitor stem cells: progress t in [0.0, 0.42], lateral spread around y = 0
    t_prog = rng.uniform(0.0, 0.42, size=n_progenitor)
    y_prog = rng.normal(0.0, 0.25, size=n_progenitor)
    z_prog = rng.normal(0.0, 0.15, size=n_progenitor)
    st_prog = np.full(n_progenitor, "progenitor", dtype=object)
    br_prog = np.full(n_progenitor, "stem", dtype=object)

    # 2. Transition branch cells: progress t in [0.36, 0.70], smooth divergence toward +/- y
    t_tr_a = rng.uniform(0.36, 0.70, size=n_transition_per_branch)
    y_tr_a = 0.12 + 0.85 * (t_tr_a - 0.36) + rng.normal(0.0, 0.20, size=n_transition_per_branch)
    z_tr_a = 0.25 * (t_tr_a - 0.36) + rng.normal(0.0, 0.15, size=n_transition_per_branch)

    t_tr_b = rng.uniform(0.36, 0.70, size=n_transition_per_branch)
    y_tr_b = -(0.12 + 0.85 * (t_tr_b - 0.36)) + rng.normal(0.0, 0.20, size=n_transition_per_branch)
    z_tr_b = -0.25 * (t_tr_b - 0.36) + rng.normal(0.0, 0.15, size=n_transition_per_branch)

    # 3. Terminal fate clusters: progress t in [0.66, 1.0], bordering transition zone
    t_fa = rng.uniform(0.66, 1.0, size=n_terminal_per_fate)
    y_fa = 0.40 + 0.70 * (t_fa - 0.66) + rng.normal(0.0, 0.20, size=n_terminal_per_fate)
    z_fa = 0.10 + 0.25 * (t_fa - 0.66) + rng.normal(0.0, 0.15, size=n_terminal_per_fate)

    t_fb = rng.uniform(0.66, 1.0, size=n_terminal_per_fate)
    y_fb = -(0.40 + 0.70 * (t_fb - 0.66)) + rng.normal(0.0, 0.20, size=n_terminal_per_fate)
    z_fb = -(0.10 + 0.25 * (t_fb - 0.66)) + rng.normal(0.0, 0.15, size=n_terminal_per_fate)

    t = np.concatenate([t_prog, t_tr_a, t_tr_b, t_fa, t_fb])
    y = np.concatenate([y_prog, y_tr_a, y_tr_b, y_fa, y_fb])
    z = np.concatenate([z_prog, z_tr_a, z_tr_b, z_fa, z_fb])
    states = np.concatenate([
        st_prog,
        np.full(n_transition_per_branch, "transition", dtype=object),
        np.full(n_transition_per_branch, "transition", dtype=object),
        np.full(n_terminal_per_fate, "fate_A", dtype=object),
        np.full(n_terminal_per_fate, "fate_B", dtype=object),
    ])
    branches = np.concatenate([
        br_prog,
        np.full(n_transition_per_branch, "A", dtype=object),
        np.full(n_transition_per_branch, "B", dtype=object),
        np.full(n_terminal_per_fate, "A", dtype=object),
        np.full(n_terminal_per_fate, "B", dtype=object),
    ])

    # 4D latent biological basis: progress, bifurcation coordinate, orthogonal branch module, quadratic curve
    latent = np.column_stack([
        1.8 * t,
        2.0 * y,
        1.3 * z,
        1.0 * (t ** 2 - 0.5),
    ])

    # Orthonormal gene loading matrix so Euclidean distances in gene space preserve manifold structure
    raw_loadings = rng.normal(0.0, 1.0, size=(n_vars, latent.shape[1]))
    Q, _ = np.linalg.qr(raw_loadings)
    signal = latent @ (Q * np.sqrt(n_vars / 4.0)).T
    X = signal + rng.normal(0.0, noise_scale, size=signal.shape)

    # Smooth ground-truth fate propensity along bifurcation coordinate
    true_a = 1.0 / (1.0 + np.exp(-3.5 * y))
    true_a[states == "fate_A"] = 1.0
    true_a[states == "fate_B"] = 0.0
    true_b = 1.0 - true_a

    n_obs = X.shape[0]
    obs = pd.DataFrame(
        {
            "state": pd.Categorical(states, categories=["progenitor", "transition", "fate_A", "fate_B"]),
            "branch": pd.Categorical(branches, categories=["stem", "A", "B"]),
            "pseudotime": t.astype(np.float64),
            "is_progenitor": (states == "progenitor"),
            "true_fate_A": true_a.astype(np.float64),
            "true_fate_B": true_b.astype(np.float64),
        },
        index=[f"cell_{i:04d}" for i in range(n_obs)],
    )
    var = pd.DataFrame(index=[f"gene_{j:03d}" for j in range(n_vars)])

    adata = ad.AnnData(X=X.astype(np.float32), obs=obs, var=var)
    adata.obsm["X_latent"] = latent.astype(np.float32)
    adata.uns["synthetic_params"] = {
        "n_progenitor": int(n_progenitor),
        "n_transition_per_branch": int(n_transition_per_branch),
        "n_terminal_per_fate": int(n_terminal_per_fate),
        "n_vars": int(n_vars),
        "noise_scale": float(noise_scale),
        "seed": int(seed),
    }
    return adata


def load_synthetic_bifurcation() -> ad.AnnData:
    """Load the bundled synthetic bifurcating differentiation dataset shipped with ``fateweight``.

    Returns
    -------
    anndata.AnnData
        Copy of the bundled ``synthetic_bifurcation.h5ad`` dataset (500 cells x 55 genes).
    """
    data_ref = resources.files("fateweight.data").joinpath("synthetic_bifurcation.h5ad")
    with resources.as_file(data_ref) as path:
        return ad.read_h5ad(path)
