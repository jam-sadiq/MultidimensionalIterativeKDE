# MultidimensionalIterativeKDE

Non-parametric reconstruction of the binary black hole (BBH) population from
gravitational-wave catalogs, using an adaptive kernel density estimate (KDE) with
iterative reweighting of parameter estimation (PE) samples. The KDE has a separate
bandwidth for each dimension, so masses, effective spin and distance can be analysed
together.

## Code for our paper

> **A three-dimensional atlas of the binary black hole population after GWTC-5**
> T. Dent, J. Sadiq, A. Lorenzo-Medina, J. Calderón Bustillo, A. Lundgren,
> [arXiv:2612.27030](https://arxiv.org/abs/2612.27030)

| Looking for | Go to |
| --- | --- |
| Analysis and figure scripts for the paper | [`papers/gwtc5-atlas/`](papers/gwtc5-atlas/) |
| Data products (KDE hyperparameters, 2D rate densities, reweighted samples) | [Zenodo 25249490](https://zenodo.org/records/25249490) |
| Adaptive KDE library (`popde`) | [tdent/pop-de](https://github.com/tdent/pop-de) |

The rest of this repository holds the general iterative KDE code and the GWTC-3 data
and results from our earlier work.

## Method in brief

1. Draw one PE sample per event and build an adaptive KDE from the draws.
2. Estimate the astrophysical rate by correcting the KDE for the sensitive volume-time (VT).
3. Reweight every event's PE samples by the rate estimate, averaged over a buffer of
   previous iterations, divided by the PE prior.
4. Draw again, with bootstrap weights on the events, and repeat. The spread over
   iterations gives the uncertainty.

More detail is in [docs/methods.md](docs/methods.md).

## Installation

```bash
git clone https://github.com/jam-sadiq/MultidimensionalIterativeKDE.git
cd MultidimensionalIterativeKDE
pip install -r requirements.txt
```

Two more packages are needed to run the analysis: `popde` (adaptive KDE) and
`cbc_pdet` (detection probability). See [docs/setup.md](docs/setup.md).

## Repository layout

| Path | Contents |
| --- | --- |
| `papers/` | Scripts for specific publications |
| `src/kde_analysis/` | Iterative KDE analyses, post-processing and plotting functions |
| `src/selection_effects/` | Detection probability and VT calculations |
| `src/data_scripts/` | Selection of PE samples from the public catalogs |
| `scripts/` | Plotting scripts for the GWTC-3 analyses |
| `data/` | Processed GWTC-3 samples and VT grids ([description](data/README.md)) |
| `results/plots/` | Diagnostic and result plots from the GWTC-3 analyses |
| `notebooks/` | Introduction to the KDE classes |
| `docs/` | Setup and method notes |
| `legacy/` | Superseded scripts, kept for reference |

## Example: masses and effective spin with GWTC-3

```bash
cd src/kde_analysis
mkdir -p m1m2chieff_250430
bash runscript_3Dm1m2Xieffcase.sh
```

This runs `spin_m1m2case.py` in the background on the samples in `data/processed/`. The 3D
fit is repeated at every iteration, so expect a long run.

## Citation

If you use this code, please cite the paper above and the method papers:

- J. Sadiq, T. Dent, D. Wysocki, Phys. Rev. D 105, 123014 (2022), [arXiv:2112.12659](https://arxiv.org/abs/2112.12659)
- J. Sadiq, T. Dent, M. Gieles, Astrophys. J. 960, 65 (2024), [arXiv:2307.12092](https://arxiv.org/abs/2307.12092)
- J. Sadiq, T. Dent, A. Lorenzo-Medina, Phys. Rev. D 112, 123054 (2025), [arXiv:2506.02250](https://arxiv.org/abs/2506.02250)

```bibtex
@article{Dent:2026atlas,
  author        = {Dent, Thomas and Sadiq, Jam and Lorenzo-Medina, Ana and
                   Calder{\'o}n Bustillo, Juan and Lundgren, Andrew},
  title         = {A three-dimensional atlas of the binary black hole population after {GWTC-5}},
  eprint        = {2612.27030},
  archivePrefix = {arXiv},
  year          = {2026}
}
```

## License

GPL-3.0, see [LICENSE](LICENSE). Questions are welcome in the
[issue tracker](https://github.com/jam-sadiq/MultidimensionalIterativeKDE/issues).
