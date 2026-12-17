# Setup

Python 3.10 or later is recommended.

```bash
pip install -r requirements.txt
```

## Packages installed from source

**popde**, the adaptive KDE library:

```bash
git clone https://github.com/tdent/pop-de.git
export PYTHONPATH="$PWD/pop-de:$PYTHONPATH"
```

Some older scripts import the modules directly and expect the clone at `pop-de/` in the
directory you run from.

**cbc_pdet**, the detection probability fits
([arXiv:2408.13383](https://arxiv.org/abs/2408.13383)):

```bash
git clone https://github.com/AnaLorenzoMedina/cbc_pdet.git
pip install ./cbc_pdet
```

## Other requirements

- The plotting code uses LaTeX text rendering, so a working LaTeX installation is needed.
- The injection file `endo3_bbhpop-LIGO-T2100113-v12.hdf5` is needed where a script takes
  `--injectionfile`. It is available from [Zenodo 7890437](https://zenodo.org/records/7890437).

## Tests

```bash
pip install pytest
pytest
```

The tests cover the spin priors and the data files. They do not need `popde` or `cbc_pdet`.
