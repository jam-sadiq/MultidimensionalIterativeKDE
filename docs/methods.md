# Methods

The method is described in the papers listed in the [README](../README.md). This page
says which script does what.

## Workflow

| Step | Script |
| --- | --- |
| Select PE samples for each event | `src/data_scripts/get_random_PE_nocosmo.py` |
| Compute VT on a grid | `src/selection_effects/compute_vt_multi.py`, then `csv_to_hdf.py` |
| Run the iterative KDE | one of the scripts below |
| Evaluate KDEs and rates on a grid | `src/kde_analysis/eval_m1m2chieff_poiss_weights.py` |

## Iterative KDE scripts

All are in `src/kde_analysis/`.

| Script | Dimensions | Event bootstrap | Selection effects |
| --- | --- | --- | --- |
| `m1_dL_twoditerativekde.py` | m1, dL | Poisson (optional) | detection probability |
| `three_dim_kde.py` | m1, m2, dL | Poisson (optional) | detection probability |
| `spin_m1m2case.py` | m1, m2, chi_eff | Poisson (optional) | VT |
| `iterative_kde_m1m2chieff.py` | m1, m2, chi_eff | Poisson | KDE divided by VT |
| `iterative_kde_m1m2chieff_mod.py` | m1, m2, chi_eff | Poisson, after the buffer is filled | KDE divided by VT |
| `iterative_kde_m1m2chieff_expb.py` | m1, m2, chi_eff | exponential | KDE divided by VT |
| `iterative_kde_m1m2chieff_invt.py` | m1, m2, chi_eff | exponential | 1/VT kernel weights |

## Output

The `iterative_kde_m1m2chieff*` scripts write one HDF5 file with a group `iteration_N` for
each iteration. It holds the reweighted samples (`rwsamples`), the bandwidths (`bwx`, `bwy`,
`bwz`) and the adaptive parameter (`alpha`), along with per-point quantities such as the
bandwidths, VT values and bootstrap weights where the script records them.

Cosmology: flat LCDM with H0 = 67.9 km/s/Mpc and Omega_m = 0.3065.
