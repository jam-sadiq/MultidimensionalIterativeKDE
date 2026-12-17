import sys
import numpy as np
import argparse
import h5py as h5
from scipy.integrate import quad, simpson
from scipy.interpolate import RegularGridInterpolator
from matplotlib import use
use('Agg')
from matplotlib import rcParams
from popde import density_estimate as kde, adaptive_kde as akde
import utils_plot as u_plot
import m1m2plot as m_plot
import warnings

rcParams.update({
    "text.usetex": True,
    "font.serif": "Computer Modern",
    "font.family": "Serif",
    "xtick.labelsize": 14,
    "ytick.labelsize": 14,
    #"xtick.direction": "in",
    #"ytick.direction": "in",
    "legend.fontsize": 14,
    "axes.labelsize": 14,
    "axes.grid": True,
    "grid.color": 'grey',
    "grid.linewidth": 1.0,
    "grid.alpha": 0.6
})


parser = argparse.ArgumentParser(description=__doc__)
# Input data
parser.add_argument('--iterative-result', required=True)
parser.add_argument('--samplesx1', help='h5 file containing N samples of m1 for each event')
parser.add_argument('--samplesx2', help='h5 file containing N samples of m2 for each event')
parser.add_argument('--samplesx3', help='h5 file containing N samples of chi_eff for each event')
parser.add_argument('--vt-file', help='VT grid hdf file')
parser.add_argument('--vt-multiplier', type=float, help='Multiplier to scale VTs up/down')
parser.add_argument('--grid-minima', type=float, nargs='*', help='Minima of m1, m2, chieff for grid evaluation')
parser.add_argument('--grid-maxima', type=float, nargs='*', help='Maxima of m1, m2, chieff for grid evaluation')
parser.add_argument('--grid-npoints', type=int, nargs='*', help='Number of grid points over m1, m2, chieff')

# Iterative options
parser.add_argument('--discard', default=0, type=int, help='discard first DISCARD iterations')
parser.add_argument('--start-iter', type=int, help='start at iteration START_ITER after discards')
parser.add_argument('--end-iter', type=int, help='end at iteration END_ITER after discards')
parser.add_argument('--integrate-kde', type=str, default='marginalized', choices=['marginalized', 'numeric'], help='KDE integration method: "marginalized" (integrate analytically) or "numeric" (3D KDE then numerical integration)')
# Plots and saving data
parser.add_argument('--pathplot', default='./', help='public_html path for plots')
parser.add_argument('--output-tag', required=True)
parser.add_argument('--popsummary', action='store_true', help='If given, also save results in popsummary format ''({output_tag}_popsummary.h5): 2D rates on grids for ''(m1, m2), (m1, chieff), (m2, chieff) plus event and ''hyperparameter metadata. Requires the popsummary package.')

opts = parser.parse_args()

if opts.popsummary:
    import os
    import re  
    from popsummary.popresult import PopulationResult

if opts.grid_maxima or opts.grid_minima or opts.grid_npoints:
    assert len(opts.grid_minima) == 3
    assert len(opts.grid_maxima) == 3
    assert len(opts.grid_npoints) == 3
else:
    assert opts.vt_file is not None, 'Need a VT file for the evaluation grid!'


#################Integration functions######################
def integral_wrt_chieff(cf_mesh, cf_grid, Rate_3d):
    """
    Compute moments of chieff distribution at each point over m1, m2.
    Rate_3d is stored with indexing 'ij' way
    """
    integm1m2 = simpson(Rate_3d, x=cf_grid, axis=2)
    integchi_m1m2 = simpson(Rate_3d * cf_mesh, x=cf_grid, axis=2)
    integchisq_m1m2 = simpson(Rate_3d * cf_mesh * cf_mesh, x=cf_grid, axis=2)

    return integm1m2, integchi_m1m2, integchisq_m1m2


def get_m_chieff_rate_at_fixed_q(m1grid, m2grid, chieffgrid, Rate_3d, q=1.0):
    """
    q must be <=1 as m2 = q * m1mesh
    """
    M, _ = np.meshgrid(m1grid, chieffgrid, indexing='ij')
    m2values = q * M
    Rate2Dfixed_q = np.zeros_like(M)
    interpolator = RegularGridInterpolator((m1grid, m2grid, chieffgrid), Rate_3d, bounds_error=False, fill_value=None)
    for ix, m1val in enumerate(m1grid):
        Rate2Dfixed_q[ix, :] = interpolator((m1val, m2_values[ix, :], chieffgrid))
    return Rate2Dfixed_q


def get_rate_m_oneD(m1_query, m2_query, Rate):
    ratem1 = np.zeros(len(m1_query))
    ratem2 = np.zeros(len(m2_query))
    for xid, m1 in enumerate(m1_query):
        y_valid = m2_query <= m1_query[xid]  # Only accept points with y <= x
        rate_vals = Rate[y_valid, xid]
        #print(rate_vals, m2_query[y_valid])
        ratem1[xid] = simpson(rate_vals, m2_query[y_valid])
    for yid, m2 in enumerate(m2_query):
        x_valid = m1_query >= m2_query[yid]
        rate_vals = Rate[x_valid, yid]
        ratem2[yid] = simpson(rate_vals,  m1_query[x_valid])
    return ratem1, ratem2


def get_rate_m_chieff2D(m1_query, m2_query, Rate):
    ratem1 = np.zeros((len(m1_query), Rate.shape[2]))
    ratem2 = np.zeros((len(m2_query), Rate.shape[2]))

    # Iterate over each slice along the third dimension
    for i in range(Rate.shape[2]):
        # Extract the 2D slice
        Rate_slice = Rate[:, :, i]

        # Compute ratem1
        for xid, m1 in enumerate(m1_query):
            y_valid = m2_query <= m1_query[xid]  # Only accept points with y <= x
            rate_vals = Rate_slice[y_valid, xid]
            ratem1[xid, i] = simpson(rate_vals, x=m2_query[y_valid])

        # Compute ratem2
        for yid, m2 in enumerate(m2_query):
            x_valid = m1_query >= m2_query[yid]  # Only accept points with y <= x
            rate_vals = Rate_slice[x_valid, yid]
            ratem2[yid, i] = simpson(rate_vals, x=m1_query[x_valid])

    return ratem1, ratem2

#####################################################################
# Marginalization
def marginalize_kde_data(data_nd, per_point_bw, keep_dims,
                         input_transf=None, rescale_factors=None, weights=None,
                         dimension_names=None):
    """
    Marginalize N-dimensional KDE data.

    Parameters
    ----------
    data_nd : np.ndarray, shape (n_samples, n_dims)
        Original N-dimensional data points
    per_point_bw : np.ndarray, shape (n_samples,)
        Scalar per-point bandwidth factors
    keep_dims : list or array-like
        Indices of dimensions to keep (others integrated out)
    input_transf : tuple, optional
        Transformations per dimension (e.g., ('log', 'log', 'none'))
    rescale_factors : list, optional
        Rescale factors per dimension
    weights : np.ndarray, optional
        Sample weights
    dimension_names : list, optional
        Names for dimensions (e.g., ['m1', 'm2', 'chieff'])

    Returns
    -------
    dict with marginalized parameters
    """
    keep_dims = np.atleast_1d(keep_dims).astype(int)
    n_samples, n_dims = data_nd.shape
    n_keep = len(keep_dims)

    if dimension_names is None:
        dimension_names = [f"dim{i}" for i in range(n_dims)]

    # Validate keep_dims
    if np.any(keep_dims < 0) or np.any(keep_dims >= n_dims):
        raise ValueError(f"keep_dims must be in range [0, {n_dims-1}]")

    kept_names = [dimension_names[i] for i in keep_dims]

    # Marginalize data by just selecting columns
    data_marginalized = data_nd[:, keep_dims]

    # Marginalize transformations
    if input_transf is not None:
        input_transf_marg = tuple(input_transf[i] for i in keep_dims)
    else:
        input_transf_marg = None

    # Marginalize rescale factors
    if rescale_factors is not None:
        rescale_marg = [rescale_factors[i] for i in keep_dims]
    else:
        rescale_marg = None

    return {
        'data': data_marginalized,
        'bandwidth': per_point_bw,
        'input_transf': input_transf_marg,
        'rescale': rescale_marg,
        'weights': weights,
        'kept_dims': list(keep_dims),
        'dimension_names': kept_names,
        'original_dims': n_dims
    }


def create_marginalized_kde(
    samples,
    per_point_bw,
    keep_dims,
    input_transf,
    rescale_factors,
    weights,
    m1grid,
    m2grid,
    cfgrid,
    alpha,
    dimension_names=None
):
    """
    Create and evaluate a marginalized KDE for specified dimensions.
    Uses symmetrize_dims in KDE objects when both m1 and m2 are present.

    Parameters
    ----------
    samples : np.ndarray, shape (n_samples, 3)
        Original 3D samples
    per_point_bw : np.ndarray of shape (n_samples,) or None
        Scalar per-point bandwidth for each sample.
    keep_dims : list of int
        Dimensions to keep, e.g. [0] for 1D, [0,1] for 2D, [0,1,2] for 3D
    input_transf : tuple
        Input transformations for all dimensions
    rescale_factors : list
        Rescale factors for all dimensions
    weights : np.ndarray or None
        Sample weights
    m1grid, m2grid, cfgrid : np.ndarray
        Grid arrays for each dimension
    alpha : float or None
        Adaptive bandwidth parameter, used if per_point_bw is None
    dimension_names : list, optional
        Names of dimensions (default: ['m1', 'm2', 'chieff'])

    Returns
    -------
    dict with keys:
        'kde_values': Evaluated KDE on grid of remaining dimentions
        'grid_shape': Shape of the grid
        'eval_samples': Evaluation samples for KDE
        'marginalized_result': Output from marginalize_kde_data
        'kde_object': The trained KDE object
    """
    if dimension_names is None:
        dimension_names = ['m1', 'm2', 'chieff']
    keep_dims = list(keep_dims)
    n_dims = len(keep_dims)

    if (per_point_bw is not None) and (alpha is not None):
        raise ValueError("Can't provide both per-point bandwidths and alpha!")

    marg_data = marginalize_kde_data(
        data_nd=samples,
        per_point_bw=per_point_bw,
        keep_dims=keep_dims,
        input_transf=input_transf,
        rescale_factors=rescale_factors,
        weights=weights,
        dimension_names=dimension_names
    )

    # We need symmetrization when both dimensions 0 and 1 are present in keep_dims
    # and when they're the first two dimensions in the marginalized space
    if (0 in keep_dims) and (1 in keep_dims):
        # Map original dims 0,1 to their positions in the marginalized space
        sym_dim_0 = keep_dims.index(0)
        sym_dim_1 = keep_dims.index(1)
        symmetrize_dims = [sym_dim_0, sym_dim_1]
    else:
        symmetrize_dims = None

    # Create evaluation grid
    grid_map = {0: m1grid, 1: m2grid, 2: cfgrid}
    grids_to_use = [grid_map[dim] for dim in keep_dims]

    if n_dims == 1:
        eval_samples = grids_to_use[0].reshape(-1, 1)
        grid_shape = (len(grids_to_use[0]),)
    elif n_dims == 2:
        mesh_grids = np.meshgrid(grids_to_use[0], grids_to_use[1], indexing='ij')
        eval_samples = np.column_stack([g.ravel() for g in mesh_grids])
        grid_shape = mesh_grids[0].shape
    elif n_dims == 3:
        mesh_grids = np.meshgrid(grids_to_use[0], grids_to_use[1],
                                  grids_to_use[2], indexing='ij')
        eval_samples = np.column_stack([g.ravel() for g in mesh_grids])
        grid_shape = mesh_grids[0].shape
    else:
        raise ValueError(f"Unsupported number of dimensions: {n_dims}")

    # Create KDE with symmetrization if needed
    if per_point_bw is not None:
        train_kde = kde.VariableBwKDEPy(
            marg_data['data'],
            marg_data['weights'],
            input_transf=marg_data['input_transf'],
            stdize=True,
            rescale=marg_data['rescale'],
            bandwidth=marg_data['bandwidth'],
            symmetrize_dims=symmetrize_dims
        )
    else:
        train_kde = akde.AdaptiveBwKDE(
            marg_data['data'],
            marg_data['weights'],
            input_transf=marg_data['input_transf'],
            stdize=True,
            rescale=marg_data['rescale'],
            alpha=alpha,
            symmetrize_dims=symmetrize_dims
        )

    # Evaluate KDE
    eval_kde = train_kde.evaluate_with_transf(eval_samples)

    if n_dims == 1:
        KDE_values = eval_kde.ravel()
    else:
        KDE_values = eval_kde.reshape(grid_shape)

    return {
        'kde_values': KDE_values,
        'grid_shape': grid_shape,
        'eval_samples': eval_samples,
        'marginalized_result': marg_data,
        'kde_object': train_kde
    }


def create_marginalized_kde_with_mean(
    samples,
    per_point_bw,
    keep_dims,
    input_transf,
    rescale_factors,
    weights,
    m1grid,
    m2grid,
    cfgrid,
    alpha,
    dimension_names=None,
    marg_dim=2,
    log_correction=False,
    chi_threshold=0.0,
    chi_bounds=(-1.0, 1.0),
):
    """
    Train a KDE on the projected (m1, m2) space and compute, all from the same
    2-D kernels:

      * the standard marginal KDE           p(m1, m2)      = ∫ p(m1,m2,chi) dchi
      * the analytic first moment           ∫ chi p dchi   -> <chi | m1, m2>
      * the analytic negative fraction      P(chi < chi_threshold | m1, m2),
        with the marginal truncated to the physical support chi_bounds.

    All three use the *same* trained kernels and differ only in the per-sample
    weight. This works because chi_eff uses a linear ('none') transform, so its
    Gaussian kernel factorizes out of the (m1, m2) kernel:

        p(m1,m2,chi) = (1/Σ w_i) Σ_i w_i K_i(m1,m2) N(chi; chi_i, sigma_i)

    Applying a functional f(chi) under the chi-integral just replaces the weight
    w_i by  w_i · ∫ f(chi) N(chi; chi_i, sigma_i) dchi :

        f(chi) = 1                    -> factor 1                 (marginal)
        f(chi) = chi                  -> factor chi_i             (mean)
        f(chi) = chi^2                -> factor chi_i^2 + sigma_i^2 (second moment)

        f(chi) = 1_[chi_lo, chi_thr]  -> factor Φ((chi_thr - chi_i)/sigma_i)
                                                - Φ((chi_lo - chi_i)/sigma_i) (fraction inside range)


    where Φ is the standard-normal CDF. Only the last one needs the physical
    per-sample width sigma_i, reconstructed from the transform chain (below).

    The two "mean" KDEs trained are identical in architecture (same data,
    bandwidth, transforms) and differ only in their per-sample weights:
        kde_keep   : weights = w_i            --> p(m1, m2)
        kde_timesz : weights = w_i * chi_i    --> chieff-weighted marginal
    The fraction adds two more with weights w_i * (Gaussian mass in an interval).

    The standard deviation uses the same separable-kernel trick with f(chi) = chi^2.
    The analytic second raw moment of each sample's Gaussian is
    ∫ chi^2 N(chi; chi_i, sigma_i) dchi = chi_i^2 + sigma_i^2. This gives the
    raw second-moment field rho2 = ∫ chi^2 p dchi (moment2_values). 
    With the raw first-moment field rho1 = ∫ chi p dchi (moment1_values) and
    the marginal rho0 = kde_values, we have :

        <chi>(m1, m2)    = rho1 / rho0
        <chi^2>(m1, m2)  = rho2 / rho0                     (second_moment)
        Var(chi)(m1, m2) = <chi^2> - <chi>^2               (var_marg_value)
        std(chi)(m1, m2) = sqrt(Var)                       (std_marg_value)

    Parameters
    ----------
    samples : np.ndarray, shape (n_samples, 3)
        Full 3-D data.
    per_point_bw : np.ndarray (n_samples,) or None
        Per-sample bandwidth (VariableBwKDEPy). Mutually exclusive with alpha.
        Required for the analytic negative fraction (see Notes).
    keep_dims : list of int
        Dimensions to keep, e.g. [0, 1] for (m1, m2).
    input_transf, rescale_factors, weights
        Passed directly to the KDE (for the keep_dims KDE only, sliced below).
    rescale_factors : list
        Per-dimension rescale factors (full length n_dims, e.g. [1/bwx,1/bwy,1/bwz]).
    weights : np.ndarray or None
        Per-sample weights.
    m1grid, m2grid, cfgrid : np.ndarray
        Evaluation grids.
    alpha : float or None
        Adaptive bandwidth parameter. Mutually exclusive with per_point_bw.
    dimension_names : list, optional
        Default ['m1', 'm2', 'chieff'].
    marg_dim : int
        Single dimension to marginalize out, e.g. 2 for chieff.
    log_correction : bool
        If True and the marg_dim uses a log transform, multiply the modified
        weights by exp(sigma_i**2 / 2) to correct for the log-normal first moment.
        Requires per_point_bw to be supplied. (Affects the MEAN only.)
    chi_threshold : float
        Upper edge of the "negative" region for the fraction, default 0.0.
        The fraction returned is P(chi_lo < chi < chi_threshold | kept dims).
    chi_bounds : (float, float)
        Physical support (chi_lo, chi_hi) of the marginalized dimension, default
        (-1.0, 1.0). The fraction denominator is the marginal truncated to this
        interval, so 0 <= fraction <= 1.

    Returns
    -------
    dict with keys
        'kde_values'          : p(m1, m2) marginal KDE on keep_dims grid
        'mean_marg_value'     : rate-weighted mean of the marginalized dim
        'frac_neg_marg_value' : P(chi < chi_threshold | m1, m2), truncated to
                                chi_bounds; np.nan where the truncated marginal
                                is zero; None if it could not be computed
        'kde_neg_values'      : ∫_{chi_lo}^{chi_thr} p dchi on the keep_dims grid
                                with the same normalization as 'kde_values';
                                None if not computed
        'kde_trunc_values'    : ∫_{chi_lo}^{chi_hi}  p dchi  (fraction denominator);
                                None if not computed
        'kde_keep'            : trained KDE object for marginal
        'kde_timesz'          : trained KDE object with marg-dim weighting
        'marg_values'         : per-sample marg_dim values (chi_i)
        'moment1_values'      : rho1 = ∫ chi   p dchi  
        'moment2_values'      : rho2 = ∫ chi^2 p dchi  
        'second_moment'       : <chi^2>(m1, m2) = rho2 / rho0  - NB rho0 is p(m1, m2)
        'var_marg_value'      : Var(chi)(m1, m2) = <chi^2> - <chi>^2
        'std_marg_value'      : std(chi)(m1, m2) = sqrt(Var)
    """
    if dimension_names is None:
        dimension_names = ['m1', 'm2', 'chieff']

    keep_dims = list(keep_dims)

    if (per_point_bw is not None) and (alpha is not None):
        raise ValueError("Provide either per_point_bw OR alpha, not both.")

    # ── per-sample values of the marginalized dimension ───────────────────────
    marg_values = samples[:, marg_dim].copy()   # shape (n_samples,)  — physical cf_i

    # ── optional log-normal correction (MEAN only) ───────────────────────────
    # Only relevant when marg_dim uses a log transform AND per_point_bw given.
    correction = np.ones(len(marg_values))
    if log_correction and input_transf is not None:
        if input_transf[marg_dim] == 'log' and per_point_bw is not None:
            warnings.warn(
                "You are attempting to do analytic marginalization over a log scaled"
                " dimension, be aware that this is not yet tested!",
                UserWarning,
                stacklevel=2,
            )
            # sigma_i in the standardised+rescaled space equals per_point_bw[i]
            # (the KDE internally stdizes; this is an approximation)
            sigma_i = per_point_bw
            correction = np.exp(0.5 * sigma_i ** 2)

    # ── modified weights: w_i * cf_i (* correction) ──────────────────────────
    base_weights     = weights if weights is not None else np.ones(len(marg_values))
    modified_weights = base_weights * marg_values * correction  # shape (n_samples,)

    # ── slice transformations and rescale to keep_dims only ──────────────────
    input_transf_keep   = tuple(input_transf[d] for d in keep_dims) \
                          if input_transf is not None else None
    rescale_keep        = [rescale_factors[d] for d in keep_dims] \
                          if rescale_factors is not None else None

    data_keep = samples[:, keep_dims]   # Project data to shape (n_samples, n_keep)

    # ── symmetrize m1 ↔ m2 when both kept ────────────────────────────────────
    if (0 in keep_dims) and (1 in keep_dims):
        sym_dims = [keep_dims.index(0), keep_dims.index(1)]
    else:
        sym_dims = None

    # ── helper: build one KDE ────────────────────────────────────────────────
    def _build_kde(w):
        if per_point_bw is not None:
            return kde.VariableBwKDEPy(
                data_keep, w,
                input_transf=input_transf_keep,
                stdize=True,
                rescale=rescale_keep,
                bandwidth=per_point_bw,
                symmetrize_dims=sym_dims,
            )
        else:
            return akde.AdaptiveBwKDE(
                data_keep, w,
                input_transf=input_transf_keep,
                stdize=True,
                rescale=rescale_keep,
                alpha=alpha,
                symmetrize_dims=sym_dims,
            )

    # ── train both mean KDEs (same samples, different weights) ───────────────
    kde_keep = _build_kde(base_weights)       # standard marginal
    kde_timesz = _build_kde(modified_weights)   # chieff-weighted marginal

    # ── build evaluation grid for keep_dims ──────────────────────────────────
    grid_map = {0: m1grid, 1: m2grid, 2: cfgrid}
    grids    = [grid_map[d] for d in keep_dims]

    if len(keep_dims) == 1:
        eval_pts   = grids[0].reshape(-1, 1)
        grid_shape = (len(grids[0]),)
    elif len(keep_dims) == 2:
        mg         = np.meshgrid(grids[0], grids[1], indexing='ij')
        eval_pts   = np.column_stack([g.ravel() for g in mg])
        grid_shape = mg[0].shape
    elif len(keep_dims) == 3:
        mg         = np.meshgrid(*grids, indexing='ij')
        eval_pts   = np.column_stack([g.ravel() for g in mg])
        grid_shape = mg[0].shape
    else:
        raise ValueError("keep_dims must have 1-3 elements.")

    # ── evaluate mean quantities ─────────────────────────────────────────────
    # Normalized KDE  (sum_i w_i)^-1 * sum_i w_i K(x - x_i)
    kde_values = kde_keep.evaluate_with_transf(eval_pts).reshape(grid_shape)
    # Normalized z-weighted KDE  (sum_i w_i z_i)^-1 * sum_i w_i z_i K(x - x_i)
    kde_zweighted_values = kde_timesz.evaluate_with_transf(eval_pts).reshape(grid_shape)
    # rho1 = ∫ chi p dchi : first-moment field, without normalization
    moment1_values = kde_zweighted_values * (modified_weights.sum() / base_weights.sum())
    # Correction factor for rate-based mean z : we want
    #  [sum_i w_i z_i K(x - x_i)] / [sum_i w_i K(x - x_i)]
    mean_marg_value = kde_zweighted_values / kde_values * \
                      (modified_weights.sum() / base_weights.sum())

    # ==========================================================================
    #  Analytic fraction  P(chi_lo < chi < chi_threshold | kept dims)
    #  --------------------------------------------------------------------------
    #  Same separable-kernel trick as the mean, but the analytic chi-integral of
    #  each sample's Gaussian kernel over a finite interval is a probability mass
    #  (difference of standard-normal CDFs) rather than the kernel centre.
    # ==========================================================================
    chi_lo, chi_hi = chi_bounds
    frac_neg_marg_value = None    # P(chi < chi_threshold | kept dims), in [0, 1]
    kde_neg_values      = None    # ∫_{chi_lo}^{chi_thr} p dchi  (marginal density)
    kde_trunc_values    = None    # ∫_{chi_lo}^{chi_hi}  p dchi  (truncated marginal)
    # ── second moment  ρ2 = ∫ χ² p dχ   (∫ χ² N(χ;χ_i,σ_i)dχ = χ_i² + σ_i²) ──
    moment2_values = second_moment = var_marg_value = std_marg_value = None
    marg_is_linear = (input_transf is None) or \
                     (input_transf[marg_dim] in ('none', 'None'))

    if per_point_bw is None:
        warnings.warn(
            "Analytic P(chi < threshold) needs per-point bandwidths; the true "
            "per-sample chi width is set by the 3-D pilot in the adaptive-alpha "
            "branch and cannot be recovered from this 2-D projection. "
            "Skipping the negative fraction.",
            UserWarning, stacklevel=2,
        )
    elif not marg_is_linear:
        warnings.warn(
            f"Analytic P(chi < threshold) assumes a linear ('none') transform on "
            f"marg_dim={marg_dim}; got '{input_transf[marg_dim]}'. "
            f"Skipping the negative fraction.",
            UserWarning, stacklevel=2,
        )
    else:
        from scipy.stats import norm

        # (1) Physical per-sample width of the marg_dim (chi_eff) Gaussian kernel.
        #     The KDE works in the standardized+rescaled coordinate
        #         w = chi * r_chi / s_chi,          r_chi = rescale_factors[marg_dim],
        #                                           s_chi = std(chi samples),
        #     in which every kernel has width h_i = per_point_bw[i]. Mapping the
        #     Gaussian back to physical chi (chi = w * s_chi / r_chi) gives
        #         sigma_i = h_i * s_chi / r_chi.
        #     (chi_eff uses a 'none' transform, so there is no extra log Jacobian.)
        s_chi = np.std(marg_values)   
        r_chi = rescale_factors[marg_dim] if rescale_factors is not None else 1.0
        sigma_i = np.asarray(per_point_bw, dtype=float) * s_chi / r_chi  # (n_samples,)

        if s_chi <= 0 or np.any(sigma_i <= 0):
            raise ValueError(
                "Non-positive marg_dim kernel width: check per_point_bw, "
                "rescale_factors[marg_dim] and the marg_dim data spread."
            )

        # (2) Analytic Gaussian masses per sample (dimensionless, in [0, 1]).
        #     mass_neg   : kernel probability in [chi_lo, chi_threshold]  (numerator)
        #     mass_trunc : kernel probability in [chi_lo, chi_hi]         (denominator)
        Phi = norm.cdf
        cdf_lo  = Phi((chi_lo        - marg_values) / sigma_i)
        cdf_thr = Phi((chi_threshold - marg_values) / sigma_i)
        cdf_hi  = Phi((chi_hi        - marg_values) / sigma_i)

        mass_neg   = cdf_thr - cdf_lo
        mass_trunc = cdf_hi  - cdf_lo

        # (3) Two extra KDEs, same architecture, reweighted by these masses.
        w_neg   = base_weights * mass_neg
        w_trunc = base_weights * mass_trunc

        # (4) Store KDEpy's internal (sum of weights) normalization
        #     in order to divide by it later
        norm_denom = base_weights.sum()

        # Only do the calculation if some weights are nonzero
        if w_neg.sum() > 0.0:
            kde_neg = _build_kde(w_neg)
            kde_neg_values = kde_neg.evaluate_with_transf(eval_pts).reshape(grid_shape) \
                             * (w_neg.sum() / norm_denom)
        else:
            kde_neg = None
            kde_neg_values = np.zeros(grid_shape)

        if w_trunc.sum() > 0.0:
            kde_trunc = _build_kde(w_trunc)
            kde_trunc_values = kde_trunc.evaluate_with_transf(eval_pts).reshape(grid_shape) \
                               * (w_trunc.sum() / norm_denom)
        else:
            kde_trunc = None
            kde_trunc_values = np.zeros(grid_shape)

        # (5) Fraction = truncated conditional probability.
        with np.errstate(divide='ignore', invalid='ignore'):
            frac_neg_marg_value = np.where(
                kde_trunc_values > 0.0,
                kde_neg_values / kde_trunc_values,
                np.nan,
            )
        # ==================================================================
        #  Analytic standard deviation  std(chi | m1, m2)
        #  ------------------------------------------------------------------
        #  second moment  rho2 = int chi^2 p dchi , with the per-sample
        #  Gaussian 2nd raw moment  int chi^2 N(chi; chi_i, sigma_i) dchi
        #                          = chi_i^2 + sigma_i^2.
        # ==================================================================
        w_z2 = base_weights * (marg_values ** 2 + sigma_i ** 2)
        if w_z2.sum() > 0.0:
            moment2_values = _build_kde(w_z2).evaluate_with_transf(eval_pts).reshape(grid_shape) \
                            * (w_z2.sum() / norm_denom)
            with np.errstate(divide='ignore', invalid='ignore'):
                second_moment = np.where(kde_values > 0.0,
                                         moment2_values / kde_values, np.nan)
            var_marg_value = second_moment - mean_marg_value ** 2
            std_marg_value = np.sqrt(np.clip(var_marg_value, 0.0, None))  # clip round-off


    return {
        'kde_values'          : kde_values,
        'mean_marg_value'     : mean_marg_value,
        'frac_neg_marg_value' : frac_neg_marg_value,
        'kde_neg_values'      : kde_neg_values,
        'kde_trunc_values'    : kde_trunc_values,
        'kde_keep'            : kde_keep,
        'kde_timesz'          : kde_timesz,
        'marg_values'         : marg_values,
        'second_moment'       : second_moment,
        'var_marg_value'      : var_marg_value,
        'std_marg_value'      : std_marg_value,
        'moment1_values'      : moment1_values,
        'moment2_values'      : moment2_values,
    }
    

def oneD_negfrac_from_twoD(m1grid, m2grid, kde_neg_values, kde_trunc_values):
    """
    Reduce the 2D analytic negative-chi_eff or truncated KDEs to 1D fractions vs m1 and vs m2.

    Get the 1d negative KDEs and truncated KDEs separately by integrating
    the 2d KDEs over m1 or m2, then calculate the fraction.

        P(chi<0 | m1) = int kde_neg(m1,m2)  dm2  /  int kde_trunc(m1,m2)  dm2
        P(chi<0 | m2) = int kde_neg(m1,m2)  dm1  /  int kde_trunc(m1,m2)  dm1

    Parameters
    ----------
    m1grid, m2grid : np.ndarray
        1D arrays of mass grid points of length Nm1 and Nm2 respectively.
    kde_neg_values : np.ndarray, shape (Nm1, Nm2)
        int_{-1}^{0} p(m1,m2,chi) dchi   ('kde_neg_values' from the KDE dict).
    kde_trunc_values : np.ndarray, shape (Nm1, Nm2)
        int_{-1}^{1} p(m1,m2,chi) dchi   ('kde_trunc_values' from the KDE dict).

    Returns
    -------
    fracneg_m1 : np.ndarray, shape (Nm1,)    P(chi_eff < 0 | m1)
    fracneg_m2 : np.ndarray, shape (Nm2,)    P(chi_eff < 0 | m2)
    pieces : dict
        {'neg_m1','trunc_m1','neg_m2','trunc_m2'} the mass-integrated numerator
        and (truncated) denominator distributions, for plotting/debugging.
    """
    m1grid = np.asarray(m1grid)
    m2grid = np.asarray(m2grid)
    Nm1, Nm2 = len(m1grid), len(m2grid)
    if kde_neg_values.shape != (Nm1, Nm2) or kde_trunc_values.shape != (Nm1, Nm2):
        raise ValueError(
            f"Expected maps of shape {(Nm1, Nm2)} (axis 0 = m1); got "
            f"{kde_neg_values.shape} and {kde_trunc_values.shape}."
        )

    neg_m1   = np.zeros(Nm1)
    trunc_m1 = np.zeros(Nm1)
    neg_m2   = np.zeros(Nm2)
    trunc_m2 = np.zeros(Nm2)

    # vs m1: at each m1, integrate over m2 in [m2min, m1]  (wedge m2 <= m1)
    for ix in range(Nm1):
        m2_valid = m2grid <= m1grid[ix]
        if np.count_nonzero(m2_valid) < 2:      # need >= 2 nodes for Simpson
            continue
        neg_m1[ix]   = simpson(kde_neg_values[ix,   m2_valid], x=m2grid[m2_valid])
        trunc_m1[ix] = simpson(kde_trunc_values[ix, m2_valid], x=m2grid[m2_valid])

    # vs m2: at each m2, integrate over m1 in [m2, m1max]  (wedge m1 >= m2)
    for jy in range(Nm2):
        m1_valid = m1grid >= m2grid[jy]
        if np.count_nonzero(m1_valid) < 2:
            continue
        neg_m2[jy]   = simpson(kde_neg_values[m1_valid,   jy], x=m1grid[m1_valid])
        trunc_m2[jy] = simpson(kde_trunc_values[m1_valid, jy], x=m1grid[m1_valid])

    with np.errstate(divide='ignore', invalid='ignore'):
        fracneg_m1 = np.where(trunc_m1 > 0.0, neg_m1 / trunc_m1, np.nan)
        fracneg_m2 = np.where(trunc_m2 > 0.0, neg_m2 / trunc_m2, np.nan)

    pieces = {'neg_m1': neg_m1, 'trunc_m1': trunc_m1,
              'neg_m2': neg_m2, 'trunc_m2': trunc_m2}
    return fracneg_m1, fracneg_m2, pieces


def oneD_mean_std_from_twoD(m1grid, m2grid, rho0, rho1, rho2):
    """
    1D conditional std of chi_eff vs each mass, from the 2D chi-moment fields.
    Integrates the raw moment fields over the other mass on the physical wedge
    m2 <= m1, then combines: Std(chi|m1) = sqrt(R2/R0 - (R1/R0)^2),
    R_k(m1) = int rho_k(m1,m2) dm2.

    rho0, rho1, rho2 : (Nm1, Nm2) raw moments = int p, int chi p, int chi^2 p dchi
        (kde_trunc_values, moment1_values, moment2_values).
        All truncated to the same chi range so R0 is consistent with the moment numerators.
    Returns std_m1, std_m2, mean_m1, mean_m2.
    """
    Nm1, Nm2 = rho0.shape
    std_m1  = np.full(Nm1, np.nan); mean_m1 = np.full(Nm1, np.nan)
    std_m2  = np.full(Nm2, np.nan); mean_m2 = np.full(Nm2, np.nan)

    for ix in range(Nm1):                      # vs m1: integrate over m2 <= m1
        v = m2grid <= m1grid[ix]
        if v.sum() < 2:
            continue
        x = m2grid[v]
        R0 = simpson(rho0[ix, v], x=x)
        R1 = simpson(rho1[ix, v], x=x)
        R2 = simpson(rho2[ix, v], x=x)
        if R0 > 0:
            mean_m1[ix] = R1 / R0
            std_m1[ix]  = np.sqrt(max(R2 / R0 - (R1 / R0) ** 2, 0.0))

    for jy in range(Nm2):                      # vs m2: integrate over m1 >= m2
        v = m1grid >= m2grid[jy]
        if v.sum() < 2:
            continue
        x = m1grid[v]
        R0 = simpson(rho0[v, jy], x=x)
        R1 = simpson(rho1[v, jy], x=x)
        R2 = simpson(rho2[v, jy], x=x)
        if R0 > 0:
            mean_m2[jy] = R1 / R0
            std_m2[jy]  = np.sqrt(max(R2 / R0 - (R1 / R0) ** 2, 0.0))

    return std_m1, std_m2, mean_m1, mean_m2


def compute_rate_from_kde(KDE, VT=None, weights_over_VT=None, N=None, vt_weights=True):
    """
    Compute merger rate from KDE using the same weighting scheme.
    
    Parameters
    ---------
    KDE : np.ndarray
        KDE values on grid (can be 1D, 2D, or 3D)
    VT : np.ndarray or None
        Survey volume-time on the same grid (required when vt_weights=False)
    weights_over_VT : np.ndarray or None
        Bootstrap weights divided by VT (if using VT weighting)
    N : int or None
        Number of events (if not using VT weighting)
    vt_weights : bool
        Whether to use VT weighting scheme
        
    Returns
    -------
    Rate : np.ndarray
        Merger rate on the same grid as KDE
        
    Examples
    --------
    # With VT weighting:
    >>> Rate = compute_rate_from_kde(KDE_2d, VT_2d, 
    ...                               weights_over_VT=weights_over_VT, 
    ...                               vt_weights=True)
    
    # Without VT weighting:
    >>> Rate = compute_rate_from_kde(KDE_1d, VT_1d, N=42, vt_weights=False)
    """
    if vt_weights:
        if weights_over_VT is None:
            raise ValueError("weights_over_VT must be provided when vt_weights=True")
        # KDE kernels are weighted by 1/VT
        Rate = weights_over_VT.sum() * KDE
    else:
        if N is None or VT is None:
            raise ValueError("N and VT must both be provided when vt_weights=False")
        Rate = N * KDE / VT

    return Rate

###################################################################
# Get original mean sample points
if opts.samplesx1 and opts.samplesx2 and opts.samplesx3:
    with h5.File(opts.samplesx1, 'r') as f1:
        mean1 = f1['initialdata/original_mean'][...]
    with h5.File(opts.samplesx2, 'r') as f2:
        mean2 = f2['initialdata/original_mean'][...]
    with h5.File(opts.samplesx3, 'r') as f3:
        mean3 = f3['initialdata/original_mean'][...]
    Nev = mean1.size  # Number of detections
else:
    mean1, mean2, mean3 = None, None, None
    Nev = -1  # Sentinel: get nevents from bootstrap

if opts.grid_minima:
    m1grid = np.geomspace(opts.grid_minima[0], opts.grid_maxima[0], num=opts.grid_npoints[0])
    m2grid = np.geomspace(opts.grid_minima[1], opts.grid_maxima[1], num=opts.grid_npoints[1])
    cfgrid = np.linspace(opts.grid_minima[2], opts.grid_maxima[2], num=opts.grid_npoints[2])

if opts.vt_file:
    VTdata = h5.File(opts.vt_file, 'r')
    VT_3d = VTdata['VT'][...] / 1e9  # change units to Gpc^3
    VTdata.close()
    if opts.vt_multiplier:  # Scale up for rough estimates if exact VT not available
        VT_3d *= opts.vt_multiplier

    # Get grid from VT file if not specified on command line
    if not opts.grid_minima:
        m1grid = VTdata['m1vals'][:]
        m2grid = VTdata['m2vals'][:]
        cfgrid = VTdata['xivals'][:]
else:
    VT_3d = None


hdf = h5.File(opts.iterative_result, 'r')


################ popsummary metadata #############################
def parse_event_datasets(hdf_file):
    """
    Scan top-level entries of the iterative-result file, skipping 'iteration_*'
    groups. The remaining entries are per-event sample-ID datasets with names like
      IGWN-GWTC4p1-18965dda8_5-GW231113_200417-combined_PEDataRelease_sampleid
      IGWN-GWTC2p1-v2-GW150914_095045_PEDataRelease_mixed_cosmo_sampleid
      GW190521_posterior_samples_sampleid
    Returns (events, event_waveforms) parsed from the names, e.g.
      ('GW231113_200417', 'combined_PE'), ('GW150914_095045', 'PE_mixed_cosmo'),
      ('GW190521', 'posterior_samples').
    """
    events, event_waveforms = [], []
    for key in hdf_file.keys():
        if key.startswith('iteration'):
            continue
        # Find the GW name (GWyymmdd or GWyymmdd_hhmmss) from the datasets
        # \d{6} = exactly 6 digits (date yymmdd), (?:_\d{6})? = optional _ + 6 more digits (time hhmmss)
        m = re.search(r'(GW\d{6}(?:_\d{6})?)', key)
        if m is None:
            print(f"WARNING: could not find an event name in '{key}', skipping")
            continue
        event = m.group(1)
        # Waveform label: text after the event name, minus 'DataRelease'/'sampleid'
        tail = key[m.end():]
        wf = tail.replace('_sampleid', '').replace('DataRelease', '').strip('-_')
        events.append(event)
        event_waveforms.append(wf)
    return events, event_waveforms

if opts.popsummary:
    events, event_waveforms = parse_event_datasets(hdf)
    print(f'popsummary: found {len(events)} events in {opts.iterative_result}')

    # Hyperparameter names as stored per iteration in the iterative-result file
    # (names only; samples are not stored for now).
    hyperparameters = ['alpha', 'bwx', 'bwy', 'bwz']
    hyperparameter_descriptions = [
        'adaptive KDE sensitivity parameter',
        'KDE bandwidth for m1 dimension',
        'KDE bandwidth for m2 dimension',
        'KDE bandwidth for chi_eff dimension',
    ]
    hyperparameter_units = ['', '', '', '']
    hyperparameter_latex_labels = [r'$\alpha$', r'$bw_{m_1}$', r'$bw_{m_2}$',
                                   r'$bw_{\chi_\mathrm{eff}}$']

    # Event-level parameters
    event_parameters = ['mass_1', 'mass_2', 'chi_eff']
    event_parameter_units = ['Msun', 'Msun', '']

    popsummary_fname = opts.output_tag + '_popsummary.h5'
    if os.path.exists(popsummary_fname):
        os.remove(popsummary_fname)
    popresult = PopulationResult(
        fname=popsummary_fname,
        hyperparameters=hyperparameters,
        hyperparameter_descriptions=hyperparameter_descriptions,
        hyperparameter_units=hyperparameter_units,
        hyperparameter_latex_labels=hyperparameter_latex_labels,
        references=[],          # kept empty for now
        model_names=[],         # kept empty for now
        events=events,
        event_waveforms=event_waveforms,
        event_sample_IDs=[''] * len(events),  # kept empty for now (must match n events)
        event_parameters=event_parameters,
        event_parameter_units=event_parameter_units,
    )
##################################################################

###### KDE eval 3D grid #########################
XX, YY, ZZ = np.meshgrid(m1grid, m2grid, cfgrid, indexing='ij')
eval_samples = np.column_stack([XX.ravel(), YY.ravel(), ZZ.ravel()])

######## For 2D plots #############################
M, CF = np.meshgrid(m1grid, cfgrid, indexing='ij')
M1, M2 = np.meshgrid(m1grid, m2grid, indexing='ij')

############ Saving data in 3 files #############################
hfintegm1m2 = h5.File(opts.output_tag + "_int_dchieff.hdf5", "w")
hfintegm1chieff = h5.File(opts.output_tag + "_int_dm2.hdf5", "w")
hfintegm2chieff = h5.File(opts.output_tag + "_int_dm1.hdf5", "w")
hffracnegchieff = h5.File(opts.output_tag + "_frac_negchieff.hdf5", "w")

hfintegm1m2.create_dataset("M1mesh", data=M1)
hfintegm1m2.create_dataset("M2mesh", data=M2)
hfintegm1chieff.create_dataset("Mmesh", data=M)
hfintegm1chieff.create_dataset("CFmesh", data=CF)
hfintegm2chieff.create_dataset("Mmesh", data=M)
hfintegm2chieff.create_dataset("CFmesh", data=CF)
hffracnegchieff.create_dataset("M1mesh", data=M1)
hffracnegchieff.create_dataset("M2mesh", data=M2)

rate_m1m2 = []
ratem1_arr = []
ratem2_arr = []

KDEM1chieff = []
KDEM2chieff = []
RateM1chieff = []
RateM2chieff = []

frac_chieff_2Dm1m2 = []
frac_chieff_m1 = []
frac_chieff_m2 = []

###############################Iterations and evaluating KDEs/Rate
boots_weighted = False
vt_weights = False  # Flag to control VT weighting

for i in range(opts.end_iter - opts.start_iter):
    it = i + opts.discard + opts.start_iter
    ilabel = i + opts.start_iter
    if it % 25 == 0: print(it)
    iter_name = f'iteration_{it}'
    if iter_name not in hdf:
        print(f"Iteration {it} not found in file.")
        continue

    group = hdf[iter_name]
    if 'bootstrap_weights' in group:
        boots_weighted = True
        weights = group['bootstrap_weights'][:]
        # Allow zero weights as corner case
#        assert min(weights) > 0, "Some bootstrap weights are non-positive!"
        Nboots = weights.sum()  # Number of events in bootstrap

    # Check if VT weighting should be used
    if 'rwvt_vals' in group:
        vt_weights = True
        vt_vals = group['rwvt_vals'][:] / 1e9  # change units to Gpc^3

    samples = group['rwsamples'][:]
    if boots_weighted:
        # Remove samples with zero bootstrap weight as they may have bad behaviour in
        # adaptive KDE (due to extremely small pilot density at the sample location)
        # and have no effect on the KDE, and to reduce compute cost
        samples = samples[weights > 0., :]
        if vt_weights:
            vt_vals = vt_vals[weights > 0.]
        weights = weights[weights > 0.]

    # Determine weights based on vt_weights flag
    if boots_weighted:
        if vt_weights:
            weights = weights / vt_vals
        else:
            pass  # keep weights as they are
    else:
        weights = None

    alpha = group['alpha'][()]
    bwx = group['bwx'][()]
    bwy = group['bwy'][()]
    bwz = group['bwz'][()]
    # Check symmetric dimensions: bwx vs bwy for m1-m2 symmetry
    if not np.isclose(bwx, bwy, rtol=1e-8, atol=0.0):
        print(f"WARNING: bwx != bwy (bwx={bwx}, bwy={bwy}). Setting both to geometric mean.")
        gm = (bwx * bwy) ** 0.5
        bwx = gm; bwy = gm

    m1 = samples[:, 0]
    m2 = samples[:, 1]
    cf = samples[:, 2]


    # ========== MARGINALIZED KDE METHOD ==========
    if opts.integrate_kde == 'marginalized':
        per_point_bandwidth = group['perpoint_bws'][...]

        # Common parameters for all KDE calls
        common_params = {
            'per_point_bw': per_point_bandwidth,
            'input_transf': ('log', 'log', 'none'),
            'rescale_factors': [1/bwx, 1/bwy, 1/bwz],
            'weights': weights,
            'm1grid': m1grid,
            'm2grid': m2grid,
            'cfgrid': cfgrid,
            'alpha': None,
            'dimension_names': ['m1', 'm2', 'chieff']
        }

        # ========== 2D: m1 vs chieff ==========
        kde_result = create_marginalized_kde(
            samples=samples,
            keep_dims=[0, 2],
            **common_params
        )
        kdeM1chieff = kde_result['kde_values']
        rateM1chieff = compute_rate_from_kde(
            kdeM1chieff, VT_3d,
            weights_over_VT=weights if vt_weights else None,
            N=Nev,
            vt_weights=vt_weights
        )

        # ========== 2D: m2 vs chieff ==========
        kde_result = create_marginalized_kde(
            samples=samples,
            keep_dims=[1, 2],
            **common_params
        )
        kdeM2chieff = kde_result['kde_values']
        rateM2chieff = compute_rate_from_kde(
            kdeM2chieff, VT_3d,
            weights_over_VT=weights if vt_weights else None,
            N=Nev,
            vt_weights=vt_weights
        )

        # 2D over m1, m2: marginal KDE + mean chieff + negative-chieff
        # fraction (2D and analytic 1D), all analytic in one call
        kde_with_mean = create_marginalized_kde_with_mean(
            samples=samples,
            keep_dims=[0, 1],
            **common_params
        )
        KDEm1m2 = 2. * kde_with_mean['kde_values']
        ratem1m2 = compute_rate_from_kde(
            KDEm1m2, VT_3d,
            weights_over_VT=weights if vt_weights else None,
            N=Nev,
            vt_weights=vt_weights
        )
        meanchim1m2_analytic = kde_with_mean['mean_marg_value']
        fracneg_m1m2 = kde_with_mean['frac_neg_marg_value']
        stdchim1m2_analytic = kde_with_mean['std_marg_value']
        fracneg_m1, fracneg_m2, _negpieces = oneD_negfrac_from_twoD(
            m1grid, m2grid,
            kde_with_mean['kde_neg_values'],
            kde_with_mean['kde_trunc_values'],
        )
        std_chi_m1, std_chi_m2, mean_chi_m1, mean_chi_m2 = oneD_mean_std_from_twoD(
        m1grid, m2grid,
        kde_with_mean['kde_trunc_values'],   # rho0
        kde_with_mean['moment1_values'],     # rho1
        kde_with_mean['moment2_values'],     # rho2
        )

        # -------- TEST BLOCK: plot + cross-checks for first iteration ------
        if i == 0:
            import matplotlib.pyplot as plt
            kde3d_check = kde.VariableBwKDEPy(
                samples, weights,
                input_transf=('log', 'log', 'none'),
                stdize=True,
                rescale=[1/bwx, 1/bwy, 1/bwz],
                symmetrize_dims=[0, 1],
                bandwidth=per_point_bandwidth
            )

            kde3d_vals = kde3d_check.evaluate_with_transf(eval_samples).reshape(XX.shape)
            neg_mask = cfgrid <= 0.
            num_numeric = simpson(kde3d_vals[:, :, neg_mask], x=cfgrid[neg_mask], axis=2)
            den_numeric = simpson(kde3d_vals, x=cfgrid, axis=2)
            #can use KDEm1m2 in place of den_numeric
            frac_numeric_c = num_numeric / den_numeric
            #numeric std chieff
            I0, I1, I2 = integral_wrt_chieff(CF, cfgrid, kde3d_vals)
            chi_mean = np.where(I0 > 0, I1 / I0, np.nan)
            chi_var  = np.where(I0 > 0, I2 / I0, np.nan) - chi_mean**2
            stdchim1m2_numeric = np.sqrt(np.clip(chi_var, 0.0, None))
            dens = KDEm1m2 > KDEm1m2.max() * 1e-2          # KDEm1m2 already computed above
            wedge = M2 <= M1
            show = dens & wedge
            A = np.where(show, stdchim1m2_analytic, np.nan)
            Nn = np.where(show, stdchim1m2_numeric,  np.nan)
            vmax = np.nanpercentile(Nn, 98)   
            fig, ax = plt.subplots(1, 2, figsize=(11, 4.6), constrained_layout=True)

            for a, d, t in zip(ax, [stdchim1m2_analytic, stdchim1m2_numeric],
                   ['Analytic', 'Numeric']):
                im = a.pcolormesh(m1grid, m2grid, d.T, cmap='viridis', shading='auto', vmin=0.1, vmax=vmax)
                plt.colorbar(im, ax=a, label=r'$\mathrm{Std}(\chi_\mathrm{eff}\mid m_1,m_2)$')
                a.set_title(t)
                a.loglog()
                a.set_xlabel('$m_1$'); a.set_ylabel('$m_2$')
                a.set_aspect('equal')
            # quick numeric check
            d = np.abs(A - Nn)[show]
            print(f"std match: max|Δ|={d.max():.2e}, median|Δ|={np.median(d):.2e}, "
                f"typical={np.nanmedian(Nn):.3f}")
            fig.savefig(opts.pathplot + 'compare_std_chieff.png', dpi=140, bbox_inches='tight')
            plt.close(fig)

            fig, axes = plt.subplots(1,2, figsize=(12, 6))
            im = axes[0].pcolormesh(M1, M2, fracneg_m1m2.T,
                                    cmap='coolwarm_r', vmin=0 , vmax=1, shading='auto')

            cbar = plt.colorbar(im, ax=axes[0])
            cbar.set_label(r'$f(\chi_\mathrm{eff}<0 \mid m_1, m_2)$', fontsize=13)
            axes[0].plot([m1grid[0], m1grid[-1]], [m1grid[0], m1grid[-1]],
                         'k--', lw=0.8)
            axes[0].set_xlabel('$m_1$')
            axes[0].set_ylabel('$m_2$')
            axes[0].set_title('Analytic negative-$\\chi_\\mathrm{eff}$ fraction')
            axes[0].loglog()
            axes[0].set_aspect('equal')

            im = axes[1].pcolormesh(M1, M2,  frac_numeric_c.T,
                                    cmap='coolwarm_r', vmin=0., vmax=1.,
                                    shading='auto')
            cbar = plt.colorbar(im, ax=axes[1])
            cbar.set_label(r'$f(\chi_\mathrm{eff}<0 \mid m_1, m_2)$', fontsize=13)
            axes[1].plot([m1grid[0], m1grid[-1]], [m1grid[0], m1grid[-1]],
                        'k--', lw=0.8)
            axes[1].set_xlabel('$m_1$')
            axes[1].set_ylabel('$m_2$')
            axes[1].set_title('Numeric negative-$\\chi_\\mathrm{eff}$ fraction')
            axes[1].loglog()
            axes[0].set_xlim(xmax=100)
            axes[0].set_ylim(ymax=100)
            axes[1].set_xlim(xmax=100)
            axes[1].set_ylim(ymax=100)
            axes[1].set_aspect('equal')
            plt.tight_layout()
            plt.savefig(opts.pathplot + 'test_comparison_fracneg_chieff.png', dpi=150, bbox_inches='tight')
            plt.close()

            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)

            ax1.plot(m1grid, fracneg_m1, lw=2, color='C0')
            ax1.set_xlabel(r'$m_1\ [M_\odot]$')
            ax1.set_ylabel(r'$P(\chi_\mathrm{eff} < 0)$')
            ax1.set_xscale('log')

            ax2.plot(m2grid, fracneg_m2, lw=2, color='C1')
            ax2.set_xlabel(r'$m_2\ [M_\odot]$')
            ax2.set_xscale('log')

            ax1.set_ylim(0, 1)
            plt.tight_layout()
            plt.savefig(opts.pathplot + 'fracneg_chieff_1d.png', dpi=150, bbox_inches='tight')
            plt.close()
    # ========== FULL 3D KDE METHOD ==========
    else:
        if 'perpoint_bws' in group:
            per_point_bandwidth = group['perpoint_bws'][...]
            train_kde = kde.VariableBwKDEPy(
                samples,
                weights,
                input_transf=('log', 'log', 'none'),
                stdize=True,
                rescale=[1/bwx, 1/bwy, 1/bwz],
                symmetrize_dims=[0,1],
                bandwidth=per_point_bandwidth
            )
        else:
            train_kde = akde.AdaptiveBwKDE(
                symmetric_samples,
                weights,
                input_transf=('log', 'log', 'none'),
                stdize=True,
                rescale=[1/bwx, 1/bwy, 1/bwz],
                symmetrize_dims=[0,1],
                alpha=alpha
            )

        # Evaluate 3D KDE
        eval_kde3d = train_kde.evaluate_with_transf(eval_samples)
        # KDEpy evaluation is always normalized over full symmetric space
        KDE_3d = 2. * eval_kde3d.reshape(XX.shape)

        # Compute 3D rate
        if vt_weights:
            Rate_3d = weights.sum() * KDE_3d
        else:
            N = Nev if Nev > 0 else Nboots
            Rate_3d = N * KDE_3d / VT_3d

        # Calculate marginals by numerical integration
        kdeM1chieff, kdeM2chieff = get_rate_m_chieff2D(m1grid, m2grid, KDE_3d)
        rateM1chieff, rateM2chieff = get_rate_m_chieff2D(m1grid, m2grid, Rate_3d)
        ratem1m2, ratechim1m2, ratechisqm1m2 = integral_wrt_chieff(CF, cfgrid, Rate_3d)

        """
        Comparison plot code for testing, if both numerical and analytic marg are available
        if it == 0:
            comparison_plot = True
        else:
            comparison_plot = False
        if comparison_plot:
            titles = ['Numeric', 'Analytic']
            cmaps  = ['viridis', 'viridis']
            data   = [ratechim1m2, ratechim1m2_analytic]
            fig, axes = plt.subplots(1, 2, figsize=(14, 5))
            for ax, d, t, c in zip(axes, data, titles, cmaps):
                im = ax.pcolormesh(m1grid, m2grid, d.T, cmap=c, shading='auto')
                cbar = plt.colorbar(im, ax=ax)
                cbar.set_label(r'$\langle \chi_\mathrm{eff} \mid m_1, m_2 \rangle$', fontsize=12)
                ax.set_xlabel('$m_1$')
                ax.set_ylabel('$m_2$')
                ax.set_title(t)
                ax.plot([5, 100], [5, 100], 'w--', lw=0.8)
                ax.loglog()

            plt.tight_layout(w_pad=4)
            plt.savefig('compare_analytic_numeric_mean_chieff_m1m2.png', dpi=150, bbox_inches='tight')
            plt.close()
        """

    # Get 1d rates over masses by numerically integrating ratem1m2 over m1>m2
    rateM1, rateM2 = get_rate_m_oneD(m1grid, m2grid, ratem1m2)

    KDEM1chieff.append(kdeM1chieff)
    KDEM2chieff.append(kdeM2chieff)
    RateM1chieff.append(rateM1chieff)
    RateM2chieff.append(rateM2chieff)
    rate_m1m2.append(ratem1m2)
    ratem1_arr.append(rateM1)
    ratem2_arr.append(rateM2)

    frac_chieff_2Dm1m2.append(fracneg_m1m2)
    frac_chieff_m1.append(fracneg_m1)
    frac_chieff_m2.append(fracneg_m2)
    
    hfintegm1m2.create_dataset(f"rate_m1m2_iter{ilabel}", data=ratem1m2)
    hfintegm1chieff.create_dataset(f"rate_m1cf_iter{ilabel}", data=rateM1chieff)
    hfintegm2chieff.create_dataset(f"rate_m2cf_iter{ilabel}", data=rateM2chieff)

    hfintegm1chieff.create_dataset(f"kde_m1cf_iter{ilabel}", data=kdeM1chieff)
    hfintegm2chieff.create_dataset(f"kde_m2cf_iter{ilabel}", data=kdeM2chieff)
    
    hffracnegchieff.create_dataset(f"fracneg_m1m2_iter{ilabel}", data=fracneg_m1m2)
    hffracnegchieff.create_dataset(f"fracneg_m1_iter{ilabel}", data=fracneg_m1)
    hffracnegchieff.create_dataset(f"fracneg_m2_iter{ilabel}", data=fracneg_m2)

    if opts.integrate_kde == 'numeric':
        hfintegm1m2.create_dataset(f"rate_chim1m2_iter{ilabel}", data=ratechim1m2)
        hfintegm1m2.create_dataset(f"rate_chisqm1m2_iter{ilabel}", data=ratechisqm1m2)
    else:
        hfintegm1m2.create_dataset(f"mean_chim1m2_iter{ilabel}", data=meanchim1m2_analytic)
        hfintegm1m2.create_dataset(f"std_chim1m2_iter{ilabel}", data=stdchim1m2_analytic)
        hfintegm1m2.create_dataset(f"oned_std_chim1_iter{ilabel}", data=std_chi_m1)
        hfintegm1m2.create_dataset(f"oned_std_chim2_iter{ilabel}", data=std_chi_m2)
        hfintegm1m2.create_dataset(f"oned_mean_chim1_iter{ilabel}", data=mean_chi_m1)
        hfintegm1m2.create_dataset(f"oned_mean_chim2_iter{ilabel}", data=mean_chi_m2)

    hfintegm1m2.create_dataset(f"rate_m1_iter{ilabel}", data=rateM1)
    hfintegm1m2.create_dataset(f"rate_m2_iter{ilabel}", data=rateM2)

    hfintegm1m2.flush()
    hfintegm1chieff.flush()
    hfintegm2chieff.flush()
    hffracnegchieff.flush()

hfintegm1m2.close()
hffracnegchieff.close()
hfintegm1chieff.close()
hfintegm2chieff.close()

print('Making plots')

rate_m1m2_med = np.percentile(rate_m1m2[:], 50, axis=0)
rate_m1m2_95 = np.percentile(rate_m1m2[:], 95, axis=0)
rate_m1m2_5 = np.percentile(rate_m1m2[:], 5, axis=0)
rate_m1chieff_med = np.percentile(RateM1chieff[:], 50, axis=0)
rate_m2chieff_med = np.percentile(RateM2chieff[:], 50, axis=0)

############### popsummary: rates on grids #######################
# positions: (NumberOfParameters, NumberOfGridPoints); rates: (NumberOfHyperSamples,
# NumberOfGridPoints), so 2D grids are flattened and each KDE iteration is stored
# as one "hyper sample" row. Medians are also stored under separate keys with
# shape (1, NumberOfGridPoints).
if opts.popsummary:
    pos_m1m2 = np.vstack([M1.ravel(), M2.ravel()])
    pos_mcf = np.vstack([M.ravel(), CF.ravel()])
     
    # Full per-iteration rate stacks
    popresult.set_rates_on_grids(
        'mass_1_mass_2',
        grid_params=['mass_1', 'mass_2'],
        positions=pos_m1m2,
        rates=np.array([r.ravel() for r in rate_m1m2]),
        attribute_keys=['normalised', 'description'],
        attributes=[False, 'rate over (m1, m2) per KDE iteration, chi_eff marginalised'])
     
    popresult.set_rates_on_grids(
        'mass_1_effective_inspiral_spin',
        grid_params=['mass_1', 'chi_eff'],
        positions=pos_mcf,
        rates=np.array([r.ravel() for r in RateM1chieff]),
        attribute_keys=['normalised', 'description'],
        attributes=[False, 'rate over (m1, chi_eff) per KDE iteration, m2 marginalised'])
     
    popresult.set_rates_on_grids(
        'mass_2_effective_inspiral_spin',
        grid_params=['mass_2', 'chi_eff'],
        positions=pos_mcf,
        rates=np.array([r.ravel() for r in RateM2chieff]),
        attribute_keys=['normalised', 'description'],
        attributes=[False, 'rate over (m2, chi_eff) per KDE iteration, m1 marginalised'])
     
    # Median rates (over iterations), stored as a single hyper-sample row
    popresult.set_rates_on_grids(
        'mass_1_mass_2_median',
        grid_params=['mass_1', 'mass_2'],
        positions=pos_m1m2,
        rates=rate_m1m2_med.ravel()[np.newaxis, :],
        attribute_keys=['normalised', 'description'],
        attributes=[False, 'median over KDE iterations of rate over (m1, m2)'])
     
    popresult.set_rates_on_grids(
        'mass_1_effective_inspiral_spin_median',
        grid_params=['mass_1', 'chi_eff'],
        positions=pos_mcf,
        rates=rate_m1chieff_med.ravel()[np.newaxis, :],
        attribute_keys=['normalised', 'description'],
        attributes=[False, 'median over KDE iterations of rate over (m1, chi_eff)'])
     
    popresult.set_rates_on_grids(
        'mass_2_effective_inspiral_spin_median',
        grid_params=['mass_2', 'chi_eff'],
        positions=pos_mcf,
        rates=rate_m2chieff_med.ravel()[np.newaxis, :],
        attribute_keys=['normalised', 'description'],
        attributes=[False, 'median over KDE iterations of rate over (m2, chi_eff)'])
     
    print(f'popsummary file written: {popsummary_fname}')
##################################################################

tag = f'{opts.start_iter}'
m_plot.m1m2_2d_pop_w_uncertainty(M1, M2, rate_m1m2_med, rate_m1m2_95, rate_m1m2_5, timesM=True, itertag=tag, pathplot=opts.pathplot, plot_name='Rate_unc')
u_plot.m1m2_contour(mean1, mean2, M1, M2, rate_m1m2_med, timesM=True, itertag=tag, pathplot=opts.pathplot, plot_name='Rate')
u_plot.m_chieff_contour(mean1, mean3, M, CF, rate_m1chieff_med, timesM=True, itertag=tag, pathplot=opts.pathplot, plot_name='Rate', xlabel='m_1')
u_plot.m_chieff_contour(mean2, mean3, M, CF, rate_m2chieff_med, timesM=True, itertag=tag, pathplot=opts.pathplot, plot_name='Rate', xlabel='m_2')
u_plot.oned_rate_mass(m1grid, m2grid, ratem1_arr, ratem2_arr, tag=tag, pathplot=opts.pathplot)

#u_plot.plot_q_slice(rate_m1m2, m1grid, m2grid, m1_slices=[30.], pathplot=opts.pathplot)
#u_plot.plot_m2_slice(rate_m1m2, m1grid, m2grid, m1_slices=[30.], pathplot=opts.pathplot)
