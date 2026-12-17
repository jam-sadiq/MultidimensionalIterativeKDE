import numpy as np
import h5py
import argparse
import utils_plot as u_plot
import m1m2plot  as u_m1m2_plot
parser = argparse.ArgumentParser()
parser.add_argument('--rate-m1-chieff-files', nargs='*')
parser.add_argument('--rate-m2-chieff-files', nargs='*')
parser.add_argument('--rate-m1-m2-files', nargs='*')
parser.add_argument('--rate-fracneg-files', nargs='*', default=[],
                    help='files with fracneg_m1m2_iter<N> datasets, e.g. full_bbh_fix_pe_frac_negchieff.hdf5')
parser.add_argument('--tag')
parser.add_argument('--pathplot')
args = parser.parse_args()

tag = args.tag or '' # label for plots

m1arr = None
m1mesh = None
m2arr = None
m2mesh = None
cfarr = None
cfmesh = None

from scipy.integrate import simpson

def get_rate_m_1d(m1_query, m2_query, Rate):
    ratem1 = np.zeros(len(m1_query))
    ratem2 = np.zeros(len(m2_query))
    for xid, m1 in enumerate(m1_query):
        y_valid = m2_query <= m1_query[xid]  # Only accept points with y <= x
        rate_vals = Rate[y_valid, xid]
        ratem1[xid] = simpson(rate_vals, m2_query[y_valid])
    for yid, m2 in enumerate(m2_query):
        x_valid = m1_query >= m2_query[yid]  
        rate_vals = Rate[x_valid, yid]
        ratem2[yid] = simpson(rate_vals, m1_query[x_valid])
    return ratem1, ratem2


def get_rate_chieff_1d(chieff_query, mass_query, Rate):
    ratecf = np.zeros(len(chieff_query))
    for zid, _ in enumerate(chieff_query):
        rate_vals = Rate[:, zid]
        ratecf[zid] = simpson(rate_vals, mass_query[:])
    return ratecf


# m1-m2
m1m2_iters = []
m1m2_meanchi_iters = []
m1m2_stdchi_iters = []
fracneg_iters = []   # fracneg_m1m2_iter<N> datasets (for the new m1m2plot maps)
m1_iters = []
m2_iters = []
for f in args.rate_m1_m2_files:
    with h5py.File(f, 'r') as rate:
        if m1arr is None:  # read in grid values once
            m1mesh = rate['M1mesh'][...]
            m2mesh = rate['M2mesh'][...]
            m1arr = m1mesh[:, 0]
            m2arr = m2mesh[0, :]
        for k in rate.keys():
            if ('rate_m1m2' in k and 'iter' in k):
                r = rate[k][...]
                m1m2_iters.append(r)
                try:
                    # get mean rate-weighted chieff at m1m2 points from first moment
                    mchi = rate[k.replace('rate_m1m2', 'rate_chim1m2')][...] / r
                    m1m2_meanchi_iters.append(mchi)
                except KeyError:
                    # mean was already calculated directly
                    mchi = rate[k.replace('rate_m1m2', 'mean_chim1m2')][...]
                    m1m2_meanchi_iters.append(mchi)
                # std of chieff at m1m2 points
                kchisq = k.replace('m1m2', 'chisqm1m2')           # rate_chisqm1m2_iterN
                kstd = k.replace('rate_m1m2', 'std_chim1m2')      # std_chim1m2_iterN
                if kchisq in rate:
                    # from the second moment
                    varchi = (rate[kchisq][...] / r) - mchi ** 2
                    m1m2_stdchi_iters.append(varchi ** 0.5)
                elif kstd in rate:
                    # std was already calculated directly
                    m1m2_stdchi_iters.append(rate[kstd][...])
                rate1, rate2 = get_rate_m_1d(m1arr, m2arr, rate[k][...])
                m1_iters.append(rate1)
                m2_iters.append(rate2)
            else:
                continue

# fraction with chi_eff < 0 (separate file, same m1-m2 grid)
for f in args.rate_fracneg_files:
    with h5py.File(f, 'r') as frac:
        for k in frac.keys():
            if 'fracneg_m1m2_iter' in k:
                fracneg_iters.append(frac[k][...])

m1m2_iters = np.array(m1m2_iters)
m1m2_rate_med = np.percentile(m1m2_iters, 50, axis=0)
m1m2_rate_5 = np.percentile(m1m2_iters, 5, axis=0)
m1m2_rate_95 = np.percentile(m1m2_iters, 95, axis=0)
m1m2_mean_med = np.percentile(m1m2_meanchi_iters, 50, axis=0)
if m1m2_stdchi_iters:
    m1m2_std_med = np.nanpercentile(m1m2_stdchi_iters, 50, axis=0)
else:
    m1m2_std_med = None
    print('No std_chim1m2 or chisqm1m2 datasets found: skipping the std chi_eff plots')
u_plot.plot_q_slice(m1m2_iters, m1arr, m2arr, m1_slices=[9.3, 13, 20], pathplot=args.pathplot, output_prefix='low_m1slices_pq')
u_plot.plot_m2_slice(m1m2_iters, m1arr, m2arr, m1_slices=[9.3, 13, 20], pathplot=args.pathplot, output_prefix='lowm1slices_pm2')
u_plot.plot_q_slice(m1m2_iters, m1arr, m2arr, m1_slices=[32, 50, 70], pathplot=args.pathplot, output_prefix='high_m1slices_pq')
u_plot.plot_m2_slice(m1m2_iters, m1arr, m2arr, m1_slices=[32, 50, 70], pathplot=args.pathplot, output_prefix='high_m1slices_pm2')


u_plot.color_m1m2_plot(np.array([]), np.array([]), m1mesh, m2mesh, m1m2_mean_med, m1m2_rate_med, timesM=True, itertag=args.tag, pathplot=args.pathplot, plot_name='meanchi')
if m1m2_std_med is not None:
    u_plot.color_m1m2_plot(np.array([]), np.array([]), m1mesh, m2mesh, m1m2_std_med, m1m2_rate_med, timesM=True, itertag=args.tag, pathplot=args.pathplot, plot_name='stdchi')
u_plot.m1m2_contour(np.array([]), np.array([]), m1mesh, m2mesh, m1m2_rate_med, timesM=True, itertag=args.tag, pathplot=args.pathplot, plot_name='Rate')
# ---------------------------------------------------------------------------
# m1-m2 maps from m1m2plot.py: median (lower-right) / 90% uncertainty (upper-left)
# ---------------------------------------------------------------------------
pathplot = args.pathplot or './'
if not pathplot.endswith('/'):
    pathplot += '/'

# 1. merger-rate density
u_m1m2_plot.m1m2_2d_pop_w_uncertainty(m1mesh, m2mesh, m1m2_rate_med, m1m2_rate_95, m1m2_rate_5,
                                      timesM=True, itertag=tag, pathplot=pathplot, plot_name='Rate_unc')

# 2. standard deviation of chi_eff
if m1m2_stdchi_iters:
    std5, std50, std95 = np.nanpercentile(m1m2_stdchi_iters, [5, 50, 95], axis=0)
    u_m1m2_plot.plot_std_chieff(m1mesh, m2mesh, std5, std50, std95,
                                outfile=f'{pathplot}m1m2_stdchi_median_unc_{tag}.png')

# 3. fraction of BBHs with chi_eff < 0
if fracneg_iters:
    frac5, frac50, frac95 = np.nanpercentile(fracneg_iters, [5, 50, 95], axis=0)
    u_m1m2_plot.plot_fracneg(m1mesh, m2mesh, frac5, frac50, frac95,
                             outfile=f'{pathplot}m1m2_fracneg_median_unc_{tag}.png')

u_plot.oned_rate_mass(m1arr, m2arr, m1_iters, m2_iters, log=False, tag=tag, pathplot=args.pathplot)
u_plot.oned_rate_mass(m1arr, m2arr, m1_iters, m2_iters, log=True, tag=tag, pathplot=args.pathplot)


# m1-chieff
m1cf_iters = []
cf_iters = []
have_mesh = False
for f in args.rate_m1_chieff_files:
    with h5py.File(f, 'r') as rate:
        if not have_mesh:  # read in grid values once
            m1mesh = rate['Mmesh'][...]
            cfmesh = rate['CFmesh'][...]
            m1arr = m1mesh[:, 0]
            cfarr = cfmesh[0, :]
            have_mesh = True
        for k in rate.keys():
            if ('rate_m1cf' in k and 'iter' in k):
                m1cf_iters.append(rate[k][...])
                cf_iters.append(get_rate_chieff_1d(cfarr, m1arr, rate[k][...]))
            else:
                continue

m1cf_iters = np.array(m1cf_iters)
m1cf_median = np.percentile(m1cf_iters, 50, axis=0)
u_plot.m_chieff_contour(np.array([]), np.array([]), m1mesh, cfmesh, m1cf_median, timesM=True, itertag=tag, pathplot=args.pathplot, plot_name='Rate', xlabel=r'm_1')
u_plot.oned_rate_chieff(cfarr, np.array(cf_iters), tag=tag, pathplot=args.pathplot)

#np.savetxt('chieff_boots.txt', cf_iters)  # Bootstraps for Juan

#m1_slices = np.array([8, 14, 20, 25, 35, 45, 55, 65])
m1_slices = np.array([9, 15, 23, 32, 45, 60, 75])
u_plot.chieff_offset_plot(m1arr, cfarr, m1_slices, m1cf_iters, offset_increment=6, m_label='m_1', tag=tag, pathplot=args.pathplot)

# m2-chieff
m2cf_iters = []
have_mesh = False
for f in args.rate_m2_chieff_files:
    with h5py.File(f, 'r') as rate:
        if not have_mesh:  # read in grid values once
            m2mesh = rate['Mmesh'][...]
            cfmesh = rate['CFmesh'][...]
            m2arr = m2mesh[:, 0]
            cfarr = cfmesh[0, :]
            have_mesh = True
        for k in rate.keys():
            if ('rate_m2cf' in k and 'iter' in k):
                m2cf_iters.append(rate[k][...])
            else:
                continue

m2cf_iters = np.array(m2cf_iters)
m2cf_median = np.percentile(m2cf_iters, 50, axis=0)

u_plot.m_chieff_contour(np.array([]), np.array([]), m2mesh, cfmesh, m2cf_median, timesM=True, itertag=tag, pathplot=args.pathplot, plot_name='Rate', xlabel=r'm_2')
u_plot.chieff_offset_plot(m2arr, cfarr, m1_slices, m2cf_iters, offset_increment=6, m_label='m_2', tag=tag, pathplot=args.pathplot)
