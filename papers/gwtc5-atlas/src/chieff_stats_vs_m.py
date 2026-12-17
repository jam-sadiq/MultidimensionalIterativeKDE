from matplotlib import use
use('agg')
from matplotlib import rcParams, pyplot as plt
import numpy as np
from scipy.integrate import simpson
import h5py
import argparse


rcParams.update({
    "text.usetex": True,
    "font.serif": "Computer Modern",
    "font.family": "Serif",
    "xtick.direction": "in",
    "ytick.direction": "in",
    "legend.fontsize": 18,
    "xtick.labelsize": 22,   # was 18
    "ytick.labelsize": 22,   # was 18
    "axes.labelsize": 24,    # was 18
    "axes.grid": True,
    "grid.color": 'grey',
    "grid.linewidth": 1.0,
    "grid.alpha": 0.6
})

parser = argparse.ArgumentParser()
parser.add_argument('--rate-mass-chieff-files', nargs='+')
parser.add_argument('--mass-label')
parser.add_argument('--pathplot')
args = parser.parse_args()

marr = None
mmesh = None
cfarr = None
cfmesh = None

def extract_mean_variance(twodrate, cfarr):
    # int R(m, chieff) d chieff
    int0 = simpson(twodrate, cfarr, axis=1)  # norm
    pdf = (twodrate.T / int0).T

    mean = simpson(pdf * cfmesh, cfarr, axis=1)

    int2 = simpson(pdf * cfmesh * cfmesh, cfarr, axis=1)
    var = int2 - mean * mean

    return pdf, mean, var

meanchi_it = []
varchi_it = []
dchidm_it = []
fraclt0_it = []

for f in args.rate_mass_chieff_files:
    with h5py.File(f, 'r') as rate:
        if marr is None:  # read in grid values once
            mmesh = rate['Mmesh'][...]
            cfmesh = rate['CFmesh'][...]
            marr = mmesh[:, 0]
            cfarr = cfmesh[0, :]
            cfstep = cfarr[1] - cfarr[0]  # integration step
        iters = [k for k in rate.keys() if ('rate' in k and 'cf_iter' in k)]
        for i in iters:
            pdf, meanchi, varchi = extract_mean_variance(rate[i][...], cfarr)
            dmeanchi = meanchi[1:] - meanchi[:-1]
            dm = marr[1:] - marr[:-1]
            chideriv = dmeanchi / dm

            # pdf shape is marr, cfarr
            frac_gt0 = pdf[:, cfarr > 0].sum(axis=1) * cfstep
            frac_lt0 = pdf[:, cfarr < 0].sum(axis=1) * cfstep
            frac_at_0 = pdf[:, cfarr == 0] * cfstep  # one point may be chieff=0
            frac_lt0 += 0.5 * frac_at_0[:, 0]  # distribute it equally to + and -

            meanchi_it.append(meanchi)
            varchi_it.append(varchi)
            dchidm_it.append(chideriv)
            fraclt0_it.append(frac_lt0)

meanchi = np.array(meanchi_it)
print(meanchi.shape)

meanchi_med = np.percentile(meanchi, 50, axis=0)
meanchi_5 = np.percentile(meanchi, 5, axis=0)
meanchi_95 = np.percentile(meanchi, 95, axis=0)

# Plotting
mlabel = args.mass_label
plt.figure(figsize=(7, 4.5))
plt.plot(marr, meanchi_med, '-', linewidth=2)
plt.fill_between(marr, meanchi_5, meanchi_95, alpha=0.3)
plt.grid(True)
plt.semilogx()
plt.xlim(5., 110.)

plt.xlabel(r'$'+mlabel+r'\,[M_\odot]$')
plt.ylabel(r'$\langle \chi_\mathrm{eff} \rangle$')

plt.tight_layout()
plt.savefig(args.pathplot + f'mean_chieff_v_{mlabel}.png')
plt.close()

"""
dchidm = np.array(dchidm_it)
print(dchidm.shape)

meandchi_med = np.percentile(dchidm, 50, axis=0)
meandchi_5 = np.percentile(dchidm, 5, axis=0)
meandchi_95 = np.percentile(dchidm, 95, axis=0)

#print(np.nanmin(meandchi_5), np.nanmax(meandchi_5), np.nanmin(meandchi_95), np.nanmax(meandchi_95))

plt.figure(figsize=(7, 4))
plt.plot((marr[1:] + marr[:-1])/2, meandchi_med, '-', linewidth=2)
plt.fill_between((marr[1:] + marr[:-1])/2, meandchi_5, meandchi_95, alpha=0.3)
plt.grid(True)
plt.semilogx()
plt.xlim(5., 110.)
plt.ylim(-0.06, 0.06)

plt.xlabel(r'$'+mlabel+r'$')
plt.ylabel(r'$d\langle \chi_\mathrm{eff} \rangle/d'+mlabel+r'$ [$M_\odot^{-1}$]')

plt.tight_layout()
plt.savefig(args.pathplot + f'mean_dchieff_v_{mlabel}.png')
plt.close()
"""

vchi = np.array(varchi_it)
print(vchi.shape)

vchi_med = np.percentile(vchi, 50, axis=0)
vchi_5 = np.percentile(vchi, 5, axis=0)
vchi_95 = np.percentile(vchi, 95, axis=0)

plt.figure(figsize=(7, 4.5))
plt.plot(marr, vchi_med ** 0.5, '-', linewidth=2)
plt.fill_between(marr, vchi_5 ** 0.5, vchi_95 ** 0.5, alpha=0.3)
plt.grid(True)
plt.semilogx()
plt.xlim(5., 110.)
plt.ylim(0., 0.4)

plt.xlabel(r'$'+mlabel+r'\,[M_\odot]$')
plt.ylabel(r'$\sigma(\chi_\mathrm{eff})$')

plt.tight_layout()
plt.savefig(args.pathplot + f'std_chieff_v_{mlabel}.png')
plt.close()


fraclt0 = np.array(fraclt0_it)
print(fraclt0.shape)

fraclt0_med = np.percentile(fraclt0, 50, axis=0)
fraclt0_5 = np.percentile(fraclt0, 5, axis=0)
fraclt0_95 = np.percentile(fraclt0, 95, axis=0)

plt.figure(figsize=(7, 4.5))
plt.plot(marr, fraclt0_med, '-', linewidth=2)
plt.fill_between(marr, fraclt0_5, fraclt0_95, alpha=0.3)
plt.grid(True)
plt.semilogx()
plt.xlim(5., 110.)
plt.ylim(0., 1.)

plt.xlabel(r'$'+mlabel+r'\,[M_\odot]$')
plt.ylabel(r'$P(\chi_\mathrm{eff} < 0)$')

plt.tight_layout()
plt.savefig(args.pathplot + f'frac_chiefflt0_v_{mlabel}.png')
plt.close()

