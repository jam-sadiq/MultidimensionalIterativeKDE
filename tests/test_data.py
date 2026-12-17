"""Consistency checks of the GWTC-3 sample files in data/processed."""
from pathlib import Path

import h5py
import numpy as np
import pytest

DATA = Path(__file__).resolve().parents[1] / "data" / "processed"
TAGS = {
    "314_PEPRIOR_NOREP": 100,
    "314_PEPRIOR_NOREP_250": 250,
    "GWTC3_NOCOSMO_12345_CFPRIOR_NOREP": 100,
    "GWTC3_NOCOSMO_314_CHIEFF_PRIOR": 100,
    "GWTC3_NOCOSMO_42": 100,
}


@pytest.mark.parametrize("tag, nsamples", TAGS.items())
def test_samples(tag, nsamples):
    samples = {}
    for par in ["m1src", "m2src", "dl", "redshift", "chieff"]:
        with h5py.File(DATA / f"{tag}_{par}.h5") as f:
            samples[par] = {k: v[:] for k, v in f["randdata"].items()}
    events = set(samples["m1src"])
    assert len(events) == 69
    assert all(set(s) == events for s in samples.values())
    for ev in events:
        assert all(len(s[ev]) == nsamples for s in samples.values())
        assert np.all(samples["m1src"][ev] >= samples["m2src"][ev])
        assert np.all(samples["redshift"][ev] > 0)
        assert np.all(np.abs(samples["chieff"][ev]) <= 1)
