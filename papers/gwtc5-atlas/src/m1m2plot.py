"""
m1m2plot.py -- m1-m2 maps with the median in the lower-right triangle and the
uncertainty in the upper-left triangle, all with the same layout (square panel,
colorbars of matplotlib's default size on both sides).

Functions
---------
Loading / summarising
    load_iterations(fname, prefix, fallback_grid=None) -> M1, M2, samples
    summarize(samples)                                  -> q5, q50, q95

Plots
    m1m2_2d_pop_w_uncertainty(M1, M2, R50, R95, R5, ...)  merger-rate density
    plot_fracneg(M1, M2, q5, q50, q95, outfile, ...)      fraction with chi_eff < 0
    plot_std_chieff(M1, M2, q5, q50, q95, outfile, ...)   std of chi_eff
    plot_median_uncertainty(M1, M2, q5, q50, q95, ...)    shared by plot_fracneg
                                                          and plot_std_chieff

Usage
-----
    import os
    from m1m2plot import (load_iterations, summarize, plot_fracneg,
                          plot_std_chieff, m1m2_2d_pop_w_uncertainty)

    # 1. fraction of BBHs with chi_eff < 0
    M1, M2, s = load_iterations(os.path.join(rundir, 'full_bbh_fix_pe_frac_negchieff.hdf5'),
                                'fracneg_m1m2_iter', fallback_grid=(2., 100., 125))
    q5, q50, q95 = summarize(s)
    plot_fracneg(M1, M2, q5, q50, q95,
                 outfile=os.path.join(rundir, 'm1m2_fracneg_median_unc.png'))

    # 2. standard deviation of chi_eff
    M1, M2, s = load_iterations(os.path.join(rundir, 'full_bbh_fix_pe_int_dchieff.hdf5'),
                                'std_chim1m2_iter', fallback_grid=(2., 100., 125))
    q5, q50, q95 = summarize(s)
    plot_std_chieff(M1, M2, q5, q50, q95,
                    outfile=os.path.join(rundir, 'm1m2_stdchi_median_unc.png'))

    # 3. merger-rate density (R5, R50, R95 already computed on the M1, M2 grid)
    m1m2_2d_pop_w_uncertainty(M1, M2, R50, R95, R5, timesM=True,
                              itertag='o4', pathplot=rundir, plot_name='Rate')

Every plot function takes keyword arguments to override the defaults
(colour ranges, contour levels, labels, ...); see each docstring.
"""
import os
import re
import warnings

import h5py
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import ticker, rcParams
from matplotlib.colors import Normalize, LogNorm
from matplotlib.patches import Polygon

rcParams["text.usetex"] = True
rcParams["font.serif"] = "Computer Modern"
rcParams["font.family"] = "Serif"
rcParams["xtick.labelsize"] = 14
rcParams["ytick.labelsize"] = 14
#rcParams["xtick.direction"] = "out"
#rcParams["ytick.direction"] = "out"
rcParams["legend.fontsize"] = 14
rcParams["axes.labelsize"] = 14
rcParams["axes.grid"] = True
rcParams["grid.color"] = 'grey'
rcParams["grid.linewidth"] = 1.0
#rcParams["grid.linestyle"] = ':'
rcParams["grid.alpha"] = 0.6

MAJORS = (3, 10, 30, 100)       # mass ticks used by all plots
MMIN = 3.                       # lower mass-axis limit used by all plots
MMAX = 100.                     # upper mass-axis limit of the fracneg and std plots

# ==========================================================================
# Loading and summarising
# ==========================================================================
def load_iterations(fname, prefix, fallback_grid=None):
    """Read datasets '<prefix>0', '<prefix>1', ... from an HDF5 file.

    Returns M1, M2 (indexed [i_m1, j_m2]) and the stacked iterations
    with shape (n_iter, n_m1, n_m2). If the file has no M1mesh/M2mesh,
    fallback_grid=(m_min, m_max, n) builds a log-spaced grid instead.
    """
    pat = re.compile(r'(^|/)' + re.escape(prefix) + r'(\d+)$')
    found = {}
    with h5py.File(fname, 'r') as f:
        def visit(name, obj):             # also finds datasets inside groups
            m = pat.search(name)
            if m and isinstance(obj, h5py.Dataset):
                found[int(m.group(2))] = name
        f.visititems(visit)
        if not found:
            raise KeyError(f'no datasets matching "{prefix}<N>" in {fname}. '
                           f'Top-level keys: {list(f.keys())[:20]}')
        if 'M1mesh' in f and 'M2mesh' in f:
            M1 = f['M1mesh'][()]
            M2 = f['M2mesh'][()]
        elif fallback_grid is not None:
            lo, hi, n = fallback_grid
            m = np.geomspace(lo, hi, int(n))
            M1, M2 = np.meshgrid(m, m, indexing='ij')
            print(f'  WARNING: no M1mesh/M2mesh in {os.path.basename(fname)}; '
                  f'ASSUMING log grid {lo:g}-{hi:g} Msun, {int(n)} points')
        else:
            raise KeyError(f'no M1mesh/M2mesh in {fname}')
        idx = sorted(found)
        samples = np.stack([f[found[i]][()] for i in idx]).astype(float)
    print(f'{os.path.basename(fname)}: {len(idx)} iterations '
          f'({prefix}{idx[0]} ... {prefix}{idx[-1]}), grid {samples.shape[1:]}')

    # make sure arrays are indexed [m1, m2] (meshgrid 'ij'); transpose if 'xy'
    if not (np.allclose(M1[0, :], M1[0, 0]) and not np.allclose(M1[:, 0], M1[0, 0])):
        M1, M2 = M1.T, M2.T
        samples = samples.transpose(0, 2, 1)
    return M1, M2, samples


def summarize(samples):
    """5th, 50th and 95th percentiles over iterations (NaNs ignored)."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        q5, q50, q95 = np.nanpercentile(samples, [5, 50, 95], axis=0)
    return q5, q50, q95


# ==========================================================================
# Shared helpers
# ==========================================================================
def _square_layout(cbar_aspect=20):
    """Square main panel with one colorbar on each side, each the full panel
    height and as wide as plt.colorbar's default. Returns fig, ax, cax_left, cax_right."""
    fig = plt.figure(figsize=(8., 6.))
    ax_b, ax_h = 0.12, 0.80                          # bottom, height
    ax_w = ax_h * 6. / 8.                            # keeps panel square
    ax_l = 0.21
    ax = fig.add_axes([ax_l, ax_b, ax_w, ax_h])
    cbar_w = ax_h * 6. / cbar_aspect / 8.            # width as figure-width fraction
    gap = 0.05 * ax_w
    cax_left = fig.add_axes([ax_l - 0.10 - cbar_w, ax_b, cbar_w, ax_h])
    cax_right = fig.add_axes([ax_l + ax_w + gap, ax_b, cbar_w, ax_h])
    return fig, ax, cax_left, cax_right


def _clean_colorbars(*cbars):
    """No grid lines (rcParams axes.grid=True adds them), no minor ticks,
    and no thin seams between colour bands in PDF viewers."""
    for c in cbars:
        c.ax.grid(False)
        c.ax.minorticks_off()
        c.solids.set_edgecolor('face')
        c.solids.set_rasterized(True)


def _mass_axes(ax, mmin, mmax, majors=MAJORS):
    """Log mass axes with fixed major ticks and equal aspect."""
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_locator(ticker.FixedLocator(majors))
        axis.set_major_formatter(ticker.FixedFormatter([f'{m:g}' for m in majors]))
        axis.set_minor_formatter(ticker.NullFormatter())
    ax.set_xlim(mmin, mmax)
    ax.set_ylim(mmin, mmax)
    ax.set_aspect('equal')
    ax.set_xlabel(r'$m_1$ [$M_\odot$]')
    ax.set_ylabel(r'$m_2$ [$M_\odot$]')
    ax.grid(ls=':', alpha=0.5, lw=1, color='k')


# ==========================================================================
# 1. Merger-rate density
# ==========================================================================
def m1m2_2d_pop_w_uncertainty(M1, M2, R50, R95, R5,
                              timesM=False, itertag='', pathplot='./', plot_name='Rate',
                              plot_title=None):
    """Median rate density (lower-right, Purples, log scale, contours) and
    fractional 90% uncertainty (R95-R5)/R50 (upper-left, Reds, log scale).

    timesM=True plots m1*m2*dR/dm1dm2 instead of dR/dm1dm2.
    Saves '{pathplot}m1m2_{plot_name}_{itertag}.png'.
    """
    m1 = np.unique(M1)  # values are automatically sorted by np.unique
    m2 = np.unique(M2)

    # Uncertainty
    deltaR = R95 - R5
    fractional_uncertainty = deltaR / R50

    rate_density = R50 * M1 * M2 if timesM else R50

    prefix = r'm_1 m_2\,' if timesM else ''
    massunits = r'' if timesM else r'M_\odot^{-2}'
    colorbar_label = (r'$' + prefix +
                      r'\frac{\mathrm{d}^2\mathcal{R}}{\mathrm{d}m_1\,\mathrm{d}m_2}'
                      r'\,[\mathrm{Gpc}^{-3}\,\mathrm{yr}^{-1}\,' + massunits + r']$')

    max_density = np.nanmax(rate_density)
    max_exp = np.floor(2. * np.log10(max_density))
    contourlevels = 10 ** (0.5 * (max_exp - np.arange(7))[::-1])
    vmin, vmax = contourlevels[0], max_density

    pos_unc = fractional_uncertainty[fractional_uncertainty > 0]
    uncmin = np.nanmin(pos_unc)   # min of values
    uncmax = 50                   # reasonable fixed ceiling

    majors = [3, 10, 30, 100]
    major_names = ['3', '10', '30', '100']

    # Derive log-space axes directly from m1, m2
    x_log = np.log(m1)
    y_log = np.log(m2)
    log_extent = (x_log[0], x_log[-1], y_log[0], y_log[-1])

    lower_tri = [[x_log[0], y_log[0]], [x_log[-1], y_log[0]], [x_log[-1], y_log[-1]]]
    upper_tri = [[x_log[0], y_log[0]], [x_log[0], y_log[-1]], [x_log[-1], y_log[-1]]]

    fig, ax, cax_unc, cax_rate = _square_layout()

    im_rate_density = ax.imshow(
        rate_density.T, cmap='Purples', norm=LogNorm(vmin=vmin, vmax=vmax),
        origin='lower', extent=log_extent, aspect='auto',
    )
    im_fractional_uncertainty = ax.imshow(
        fractional_uncertainty.T, cmap='Reds', norm=LogNorm(vmin=uncmin, vmax=uncmax),
        origin='lower', extent=log_extent, aspect='auto',
    )
    contour_rate = ax.contour(
        x_log, y_log, rate_density.T, levels=contourlevels,
        colors='black', linewidths=0.7, zorder=10,
    )

    im_rate_density.set_clip_path(Polygon(lower_tri, closed=True, transform=ax.transData))
    im_fractional_uncertainty.set_clip_path(Polygon(upper_tri, closed=True, transform=ax.transData))

    contour_clip_patch = Polygon(lower_tri, closed=True, transform=ax.transData,
                                 facecolor='none', edgecolor='none')
    ax.add_patch(contour_clip_patch)
    contour_rate.set_clip_path(contour_clip_patch)

    # minor ticks at 4-9, 20, 40-90, 200, ... (log10 decades), no labels
    minors = [k * 10**e for e in range(-1, 4) for k in range(1, 10)]
    minors = np.log([v for v in minors
                     if m1[0] <= v <= m1[-1] and v not in majors])

    ax.set_xticks(np.log(np.array(majors)), major_names, minor=False)
    ax.set_yticks(np.log(np.array(majors)), major_names, minor=False)
    ax.set_xticks(minors, minor=True)
    ax.set_yticks(minors, minor=True)
    ax.set_xlabel(r'$m_1$ [$M_\odot$]')
    ax.set_ylabel(r'$m_2$ [$M_\odot$]')
    ax.grid(which='major', ls=':', alpha=0.5, lw=1, color='k')   # grid only at 3, 10, 30, 100
    ax.grid(False, which='minor')                                # no grid at minor ticks
    if plot_title:
        ax.set_title(plot_title)
    ax.set_aspect('equal')

    # Rate colorbar (right, label on the outer edge)
    cbar_rate = fig.colorbar(im_rate_density, cax=cax_rate)
    cbar_rate.ax.yaxis.set_ticks_position('right')
    cbar_rate.ax.yaxis.set_label_position('right')
    cbar_rate.set_label(colorbar_label)
    cbar_rate.ax.yaxis.set_major_locator(ticker.LogLocator(base=10))
    cbar_rate.ax.yaxis.set_major_formatter(ticker.LogFormatterMathtext(base=10))

    # Uncertainty colorbar (left, label on the outer edge)
    cbar_unc = fig.colorbar(im_fractional_uncertainty, cax=cax_unc)
    cbar_unc.ax.yaxis.set_ticks_position('left')
    cbar_unc.ax.yaxis.set_label_position('left')
    cbar_unc.set_label('Fractional uncertainty')
    cbar_unc.ax.yaxis.set_major_locator(ticker.LogLocator(base=10))
    cbar_unc.ax.yaxis.set_major_formatter(ticker.LogFormatterMathtext(base=10))

    _clean_colorbars(cbar_rate, cbar_unc)

    ax.set_xlim(xmin=np.log(MMIN))
    ax.set_ylim(ymin=np.log(MMIN))

    outfile = f'{pathplot}m1m2_{plot_name}_{itertag}.png'
    fig.savefig(outfile, bbox_inches='tight', dpi=200)
    plt.close(fig)
    print(f'  saved {outfile}')


# ==========================================================================
# 2. Fraction of BBHs with chi_eff < 0
#    (same as plot_fracneg_m1m2_median_unc.py)
# ==========================================================================
def plot_fracneg(M1, M2, q5, q50, q95, outfile, **kwargs):
    """Median fraction with chi_eff < 0 (lower-right; blue = 0, yellow = 0.5,
    red = 1, with contours) and 90% uncertainty F95 - F5 (upper-left). Any keyword
    of plot_median_uncertainty overrides the defaults below."""
    opts = dict(
        unc_mode='absolute',                  # F95 - F5
        cmap='RdYlBu_r', vmin=0., vmax=1.,    # yellow sits at 0.5
        levels=[0.25, 0.5],                   # contours
        median_ticks=[0, 0.2, 0.4, 0.6, 0.8, 1],
        uncmin=0., uncmax=0.8,
        median_label=r'Fraction with $\chi_\mathrm{eff}<0$',
        unc_label=r'90\% uncertainty',
    )
    opts.update(kwargs)
    plot_median_uncertainty(M1, M2, q5, q50, q95, outfile=outfile, **opts)


# ==========================================================================
# 3. Standard deviation of chi_eff  (and generic median/uncertainty map)
# ==========================================================================
def plot_std_chieff(M1, M2, q5, q50, q95, outfile, **kwargs):
    """Median sigma_chi_eff (lower-right, Purples, contours) and fractional 90%
    uncertainty (S95 - S5)/S50 (upper-left, Reds). Any keyword of
    plot_median_uncertainty overrides the defaults below."""
    opts = dict(
        unc_mode='fractional',                # (S95 - S5) / S50
        levels=[0.05, 0.1, 0.15, 0.2],        # contours AND colorbar ticks
        vmin=0., vmax=0.25,                   # fixed colour range for the median
        uncmin=0., uncmax=2.5,                # fixed colour range for the uncertainty
        median_label=r'$\sigma_{\chi_\mathrm{eff}}$',
        unc_label=r'90\% fractional uncertainty',
    )
    opts.update(kwargs)
    plot_median_uncertainty(M1, M2, q5, q50, q95, outfile=outfile, **opts)


def plot_median_uncertainty(M1, M2, q5, q50, q95, *, unc_mode='absolute',
                            levels, vmin, vmax, uncmin, uncmax, median_ticks=None,
                            median_label='', unc_label='', title=None,
                            outfile='m1m2.png', mmin=MMIN, majors=MAJORS,
                            cmap='Purples', unc_cmap='Reds', contour_lw=1.2,
                            cbar_aspect=20, shading='auto', dpi=200):
    """Generic m1-m2 map: median (lower-right, with contours) and 90% uncertainty
    (upper-left).

    unc_mode    'absolute' -> q95 - q5, 'fractional' -> (q95 - q5) / q50
    levels      contour levels
    vmin, vmax, uncmin, uncmax   colour limits
    median_ticks   ticks of the median colorbar; None -> same as levels
    """
    m1 = M1[:, 0]
    m2 = M2[0, :]

    with np.errstate(divide='ignore', invalid='ignore'):
        unc = (q95 - q5) / q50 if unc_mode == 'fractional' else (q95 - q5)
    unc = np.where(np.isfinite(unc), unc, np.nan)

     # --- data range against colour range (m1 >= m2, masses actually shown) ---
    vis = (M1 >= mmin) & (M1 <= MMAX) & (M2 >= mmin) & (M1 >= M2)
    print(f'  median data [{np.nanmin(q50[vis]):.4g}, {np.nanmax(q50[vis]):.4g}]  colours [{vmin:g}, {vmax:g}]')
    print(f'  uncertainty data [{np.nanmin(unc[vis]):.4g}, {np.nanmax(unc[vis]):.4g}]  colours [{uncmin:g}, {uncmax:g}]')
    # --- geometry: real mass coordinates on log axes ---
    mlo, mhi = min(m1[0], m2[0]), MMAX
    lower_tri = [[mlo, mlo], [mhi, mlo], [mhi, mhi]]
    upper_tri = [[mlo, mlo], [mlo, mhi], [mhi, mhi]]

    fig, ax, cax_unc, cax_med = _square_layout(cbar_aspect)
    ax.set_xscale('log')
    ax.set_yscale('log')

    # pcolormesh puts every cell at its true (m1, m2): correct for any grid spacing
    im_med = ax.pcolormesh(M1, M2, q50, cmap=cmap, norm=Normalize(vmin, vmax),
                           shading=shading, rasterized=True)
    unc_img = unc.T     # mirror the m1 >= m2 values into the upper triangle
    im_unc = ax.pcolormesh(M1, M2, unc_img, cmap=unc_cmap, norm=Normalize(uncmin, uncmax),
                           shading=shading, rasterized=True)
    im_med.set_clip_path(Polygon(lower_tri, closed=True, transform=ax.transData))
    im_unc.set_clip_path(Polygon(upper_tri, closed=True, transform=ax.transData))

    q50_lower = np.where(M1 >= M2, q50, np.nan)     # contour only m1>=m2 (no leakage from m2>m1)
    cs = ax.contour(M1, M2, q50_lower, levels=levels, colors='k', linewidths=contour_lw, zorder=10)
    clip = Polygon(lower_tri, closed=True, transform=ax.transData, fc='none', ec='none')
    ax.add_patch(clip)
    cs.set_clip_path(clip)

    _mass_axes(ax, mmin, mhi, majors)
    if title:
        ax.set_title(title)

    # median colorbar: right, label on the outer (right) edge
    cb = fig.colorbar(im_med, cax=cax_med)
    cb.set_ticks(levels if median_ticks is None else median_ticks)
    cb.set_ticks(levels)
    cb.ax.yaxis.set_major_formatter(ticker.FormatStrFormatter('%g'))
    cb.ax.yaxis.set_ticks_position('right')
    cb.ax.yaxis.set_label_position('right')
    cb.set_label(median_label)

    # uncertainty colorbar: left, ticks & label on the outer (left) edge
    cbu = fig.colorbar(im_unc, cax=cax_unc)
    cbu.ax.yaxis.set_major_locator(ticker.MaxNLocator(5))
    cbu.ax.yaxis.set_major_formatter(ticker.FormatStrFormatter('%g'))
    cbu.ax.yaxis.set_ticks_position('left')
    cbu.ax.yaxis.set_label_position('left')
    cbu.set_label(unc_label)

    _clean_colorbars(cb, cbu)

    fig.savefig(outfile, bbox_inches='tight', dpi=dpi)
    plt.close(fig)
    print(f'  saved {outfile}')
