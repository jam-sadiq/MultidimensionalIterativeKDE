# Data

All files here are from the GWTC-3 analyses, with 69 BBH events. Data products for the GWTC-5
paper are on [Zenodo](https://zenodo.org/records/25249490).

## `processed/`

PE samples drawn from the public non-cosmological releases with
`src/data_scripts/get_random_PE_nocosmo.py`. There is one file per parameter: `m1src`, `m2src`,
`dl`, `redshift`, `chieff`. Each holds the samples under `randdata/<event>`, and the event
averages under `initialdata/original_mean`.

| Files | Samples per event |
| --- | --- |
| `Final_noncosmo_GWTC3_*` | 100 |
| `GWTC3_NOCOSMO_12345_CFPRIOR_NOREP_*`, `GWTC3_NOCOSMO_314_CHIEFF_PRIOR_*`, `GWTC3_NOCOSMO_42_*` | 100 |
| `314_PEPRIOR_NOREP_*` | 100 |
| `314_PEPRIOR_NOREP_250_*` | 250 |
| `VT_*`, `GWTC3_VT_datafile_with_events_as_key.h5` | VT at each sample |

The number in a name (42, 314, 12345) is the random seed. The `.txt` files list the effective
number of samples for each event.

Samples removed in preprocessing because they lie beyond the reach of the injections:

| Event | Samples removed |
| --- | --- |
| GW190719_215514 | 3 |
| GW190805_211137 | 5 |

## `public/`

- `filtered_bbhevents.json`: catalog values for the selected events. These medians come from
  cosmologically reweighted samples, so they differ slightly from the medians used in our analysis.
- `m1m2xieff_files/VT_grid*`, `VT_on_eval_grid.h5`, `KDEgrid_based_finer_VT_data.h5`: VT on grids of
  m1, m2 and chi_eff. The scripts divide by 1e9 to convert to Gpc^3.
- `m1m2xieff_files/*.hdf5`: KDE parameters and reweighted samples for each of 1100 iterations.
