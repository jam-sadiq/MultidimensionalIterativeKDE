# A three-dimensional atlas of the BBH population after GWTC-5

Analysis code for [arXiv:2612.27030](https://arxiv.org/abs/2612.27030).
The data products are on [Zenodo](https://zenodo.org/records/25249490).

## Contents

```
src/           Python code
run_scripts/   shell scripts with the settings used in the paper
data/          input files to download (not stored here)
```

## How to run

Install the requirements as described in [docs/setup.md](../../docs/setup.md).
The run scripts are called from inside `src/`:

```bash
cd papers/gwtc5-atlas/src
```

| Step | Run script | Python code |
| --- | --- | --- |
| 1. Select PE samples for each event | `select_samples_gwtc2p1_gwtc3_gwtc4p1_gwtc5stable8.sh` | `get_random_PE.py` |
| 2. Iterative KDE, bandwidth 0.15 | `iter_kde_m1m2chieff_o4b_bw0p15.sh` | `iterative_kde_m1m2chieff_fixbw.py` |
| 2. Iterative KDE, bandwidth 0.2 | `iter_kde_m1m2chieff_o4b_bw0p2.sh` | `iterative_kde_m1m2chieff_fixbw.py` |
| 3. Evaluate KDEs and rates | `eval_m1m2chieff_o4b.sh` | `eval_m1m2chieff_marginalize.py` |
| 4. Plots | | `plot_iters.py`, `m1m2plot.py`, `chieff_stats_vs_m.py` |

For example, `bash ../run_scripts/iter_kde_m1m2chieff_o4b_bw0p15.sh`.

`utils_plot.py` (plotting functions) and `priors_vectorize.py` (effective spin priors) are
imported by the other scripts. The copies here are the versions used for the paper.

## Input data

- PE samples: the public GWTC-2.1, GWTC-3, GWTC-4.1 and GWTC-5 releases.
- GW190521: download `GW190521_posterior_samples.h5` from
  [LIGO-P2000158](https://dcc.ligo.org/LIGO-P2000158/public) and place it in `data/`.
