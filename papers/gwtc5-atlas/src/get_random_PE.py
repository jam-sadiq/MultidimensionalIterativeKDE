import argparse
import os
import numpy as np
import h5py
from utils_plot import Neff


def path_leaf(path):
    """
    From a given long path extract the filename
    """
    head, tail = os.path.split(path)
    return tail or os.path.basename(head)


def gw_name_from_pe(pekey):
    """
    Eg IGWN-GWTC2p1-v2-GW150914_095045_PEDataRelease_mixed_cosmo for O3
    Or IGWN-GWTC4-4c4fd2cef_717-GW231123_135430-combined_PEDataRelease for O4 (:^/)
    """
    second_bit = pekey.split('-')[3]  # GW150914_095045_PEDataRelease_mixed_cosmo or GW231123_135430-combined_PEDataRelease
    # First split on '-' then on '_'
    gw_bit = '_'.join(second_bit.split('-')[0].split('_')[0:2])  # GW150914_095045 or GW231123_135430
    return gw_bit


def far_from_gwosc(gwname, gwosc_array):
    """ """
    idx = gwosc_array['commonName'] == gwname
    if idx.sum() == 0:  # no events match long gw name, try short one
        gw_for_short = gwname.split('_')[0]
        idx = gwosc_array['commonName'] == gw_for_short
        if idx.sum() == 0:
            print(f'Neither {gwname} nor {gw_for_short} are in the catalog file!')
            return -1.
    if idx.sum() > 1:
        raise ValueError(f'Got more than one event matching {gwname}!')
    return gwosc_array['far'][idx]


def compute_statistics(data):
    return {
        "median": np.percentile(data, 50),
        "mean": np.mean(data),
        "std": np.std(data)
    }


def sample_random_indices(data_length, num_samples, seed, weights=None):
    """Get random sample indices with a consistent seed."""
    rng = np.random.default_rng(seed)

    if weights is None:  # Don't allow repeated samples
        return rng.choice(np.arange(data_length), num_samples, replace=False)

    # Use weights : normalize for safety
    sample_p = weights / np.sum(weights, dtype=float)
    return rng.choice(np.arange(data_length), num_samples, p=sample_p, replace=False)


def extract_samples(opts, dat, eventnamef):
    """
    dat : PE samples structured array
    eventnamef : name of PE group or dataset
    """
    m1vals, m2vals = dat['mass_1_source'][:], dat['mass_2_source'][:]

    m1med, m2med = np.percentile(m1vals, 50), np.percentile(m2vals, 50)
    if not(m1med >= opts.min_median_mass and m2med >= opts.min_median_mass):
        print(f"Removing event {eventnamef} with m1, m2 = {m1med:.3f}, {m2med:.3f}")
        return None, None  # don't process the file
    else:  # Else is not strictly necessary after return
        print(f"Saving {eventnamef} with m1, m2 = {m1med:.2f}, {m2med:.2f}")

    # Generate random indices once for all parameters
    if opts.inverse_chieff_prior_weight:
        chivals = dat['chi_eff'][:]
        weights = 1./chieff_prior_iso_vec(m2vals/m1vals, opts.max_a, chivals)
        print(f'chi_eff inverse prior min {weights.min():.2f} max {weights.max():.1f}, '
              f'Neff {Neff(weights):.1f}')
    else:
        weights = None
    random_idx = sample_random_indices(len(m1vals), opts.rsample, opts.seed, weights)
    assert np.unique(random_idx).size == random_idx.size  # IDs must be unique

    # Process each parameter
    stat_by_param = {}
    samp_by_param = {}
    for p in opts.parameters:
        k = par_names[p]
        data = dat[p].astype(float)

        # stat_by_param : dict of summary statistics for raw samples
        # samp_by_param : dict of down-/re-sampled PE samples
        stat_by_param[k] = compute_statistics(data)
        samp_by_param[k] = data[random_idx]

        # Check for uniqueness
        if p == 'chi_eff':
            # NB, np.unique sorts the chieff values !
            uniq, uniqid, counts = np.unique(samp_by_param[k], return_index=True, return_counts=True)
            print(f'{p} samples for {eventnamef}: {uniq.size} unique, max count {max(counts)}')
    for p in opts.parameters:  # Reduce samples to unique values
        k = par_names[p]
        samp_by_param[k] = samp_by_param[k][uniqid]

    return stat_by_param, samp_by_param


def gwdata_save(datfile, data_dict, parname):
    """
    Save a .h5 file with a dataset of samples of the given parameter per GW event
    Also save the means / medians of the original full samples set
    """
    # Extract relevant info from the dictionary
    event_names = data_dict['names']
    event_samples = data_dict[parname]['samples']
    event_means = data_dict[parname]['mean']
    event_medians = data_dict[parname]['median']

    # Save
    dataf = h5py.File(datfile, 'w')
    grp_data = dataf.create_group('randdata')  # Reduced sample sets will go here
    for gw, samples in zip(event_names, event_samples):
        grp_data.create_dataset(gw, data=samples)
    grp_initial = dataf.create_group('initialdata')  # Stats for original sample set
    grp_initial.create_dataset('original_mean', data=np.array(event_means))
    grp_initial.create_dataset('original_median', data=np.array(event_medians))

    dataf.close()
    return event_names


################################# MAIN #########

# Naming of parts
par_names = {
             'mass_1_source': 'm1src',
             'mass_2_source': 'm2src',
             'mass_ratio': 'q',
             'luminosity_distance': 'dl',
             'redshift': 'redshift',
             'chi_eff': 'chieff',
             'spin_1x': 'spin_1x',
             'spin_1y': 'spin_1y',
             'spin_1z': 'spin_1z',
             'spin_2x': 'spin_2x',
             'spin_2y': 'spin_2y',
             'spin_2z': 'spin_2z',
             'final_mass_source': 'final_msrc',
             'final_spin': 'final_spin',
}

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--parameters", nargs='+', default=list(par_names.keys()), help="names of params to retrieve")
parser.add_argument("--rsample", default=100, type=int, help="number of random samples")
parser.add_argument("--seed", default=12345, type=int, help="Random seed")
parser.add_argument("--o2filesname", nargs='*', default=[], help="List of paths to O1 and O2 PE eventname.h5 files")
parser.add_argument("--o3afilesname", nargs='*', default=[], help="List of paths to O3a or GWTC-2/2.1 PE eventname.h5 files")
parser.add_argument("--o3asamples", default="Mixed", help="Default samples name for GWTC-2/2.1 release")
parser.add_argument("--o3bfilesname", nargs='*', default=[], help="List of paths to O3b or GWTC-3 PE eventname.h5 files")
parser.add_argument("--o3bsamples", default="Mixed", help="Default samples name for GWTC-3 release")
parser.add_argument("--o4afilesname", nargs='*', default=[], help="List of paths to O4a PE eventname.h5 files")
parser.add_argument("--o4bfilesname", nargs='*', default=[], help="List of paths to O4b PE eventname.h5 files")
parser.add_argument("--gw190521-nrsur-file", help="Replacement file to override standard GWTC samples")
parser.add_argument("--catalog-file", help="Ascii file with GWOSC catalog data to enable FAR cuts")
parser.add_argument("--min-far", type=float, help="Cut on FAR (e.g. 1/yr)")
parser.add_argument("--tag", default="GWTC3", required=True, help="String to label output file")
parser.add_argument("--inverse-chieff-prior-weight", action='store_true', help="If given, weight samples by the inverse of the PE prior over chi_eff")
parser.add_argument("--max-a", type=float, default=0.999, help="Max spin magnitude for chieff prior calculation. Default 0.999")
parser.add_argument("--min-median-mass", default=3.0, type=float, help="Remove events with one or both component median masses below given value")
parser.add_argument('--pathdata', default='./', help='Directory to save data files')
opts = parser.parse_args()

# Chieff prior function
if opts.inverse_chieff_prior_weight:
    from priors_vectorize import chi_effective_prior_from_isotropic_spins as chieff_prior_iso_vec

event_data = {"names": [],}

pnames = []
for p in opts.parameters:
    pnames.append(par_names[p])  # list of parameter names we are using
    # nested dicts
    event_data[par_names[p]] = {"median": [], "mean": [], "samples": []}

# Read in catalog data
gwosc = np.genfromtxt(opts.catalog_file, dtype=None, names=True)

############################ GWTC-1 events : Generally prefer GWTC2.1 reanalyses
for f in opts.o2filesname:
    eventnamef = os.path.splitext(path_leaf(f))[0]

    # FAR cut
    gwname = gw_name_from_pe(eventnamef)
    far = far_from_gwosc(gwname, gwosc)
    if far == -1. or far > opts.min_far:  # -1 is sentinel value for events not in file
        if far > opts.min_far: print(f"FAR for {gwname} is {far} : too high!")
        continue

    try:
        dat = h5py.File(f, 'r')['Overall_posterior']
    except KeyError:
        print(f"Can't find dataset 'Overall_posterior' in {f}, skipping")
        continue

    stat_dict, sample_dict = extract_samples(opts, dat, eventnamef)
    if not stat_dict:  # event fails the mass cut, None returned
        continue

    for k in event_data:  # cycle over param names
        if k == "names": continue
        event_data[k]["median"].append(stat_dict[k]["median"])
        event_data[k]["mean"].append(stat_dict[k]["mean"])
        event_data[k]["samples"].append(sample_dict[k])

    event_data["names"].append(eventnamef)

########################## GWTC-2.1 release
samp = opts.o3asamples
for f in opts.o3afilesname:
    eventnamef = os.path.splitext(path_leaf(f))[0]

    # Allow for alternative discovery PE file for NRSur use
    if (eventnamef == 'GW190521_mixed-nocosmo' or 'GW190521_030229' in eventnamef) \
            and opts.gw190521_nrsur_file:
        f_alt = opts.gw190521_nrsur_file
        eventnamef = os.path.splitext(path_leaf(f_alt))[0]
        print('Replacing', f, 'by', f_alt, 'NRSur!')
        dat = h5py.File(f_alt, 'r')['NRSur7dq4/posterior_samples']
    else:
        # FAR cut
        gwname = gw_name_from_pe(eventnamef)
        far = far_from_gwosc(gwname, gwosc)
        if far == -1. or far > opts.min_far:  # -1 is sentinel value for events not in file
            if far > opts.min_far: print(f"FAR for {gwname} is {far} : too high!")
            continue

        try:
            dat = h5py.File(f, 'r')[f'C01:{samp}/posterior_samples']
        except KeyError:
            print(f"Can't find dataset 'C01:{samp}/posterior_samples' in {f}, skipping")
            continue

    stat_dict, sample_dict = extract_samples(opts, dat, eventnamef)
    if not stat_dict:  # event fails the mass cut, None returned
        continue

    for k in event_data:  # cycle over param name
        if k == "names": continue
        event_data[k]["median"].append(stat_dict[k]["median"])
        event_data[k]["mean"].append(stat_dict[k]["mean"])
        event_data[k]["samples"].append(sample_dict[k])

    event_data["names"].append(eventnamef)

############################ GWTC-3 release
samp = opts.o3bsamples
for f in opts.o3bfilesname:
    eventnamef = os.path.splitext(path_leaf(f))[0]

    # FAR cut
    gwname = gw_name_from_pe(eventnamef)
    far = far_from_gwosc(gwname, gwosc)
    if far == -1. or far > opts.min_far:  # -1 is sentinel value for events not in file
        if far > opts.min_far: print(f"FAR for {gwname} is {far} : too high!")
        continue

    try:
        dat = h5py.File(f, 'r')[f'C01:{samp}/posterior_samples']
    except KeyError:
        print(f"Can't find dataset 'C01:{samp}/posterior_samples' in {f}, skipping")
        continue

    stat_dict, sample_dict = extract_samples(opts, dat, eventnamef)
    if not stat_dict:  # event fails the mass cut, None returned
        continue

    for k in event_data:  # cycle over param names
        if k == "names": continue
        event_data[k]["median"].append(stat_dict[k]["median"])
        event_data[k]["mean"].append(stat_dict[k]["mean"])
        event_data[k]["samples"].append(sample_dict[k])

    event_data["names"].append(eventnamef)

############################ GWTC-4 release
for f in opts.o4afilesname:
    eventnamef = os.path.splitext(path_leaf(f))[0]

    # FAR cut : Bypass, rely on RPO4 downselection
    #gwname = gw_name_from_pe(eventnamef)
    #far = far_from_gwosc(gwname, gwosc)
    #if far == -1. or far > opts.min_far:  # -1 is sentinel value for events not in file
    #    if far > opts.min_far: print(f"FAR for {gwname} is {far} : too high!")
    #    continue

    # Prefer NRSur, fall back to Mixed
    try:
        dat = h5py.File(f, 'r')['C00:NRSur7dq4/posterior_samples']
    except KeyError:
        try:
            dat = h5py.File(f, 'r')['C00:Mixed/posterior_samples']
        except KeyError:
            # Two new '4.1' events only have standard O4b PE
            try:
                dat = h5py.File(f, 'r')['C00:IMRPhenomXPHM-SpinTaylor/posterior_samples']
            except KeyError:
                print(f"Can't find 'C00:{NRSur7dq4,Mixed,XPHMSpinTaylor}/posterior_samples'"
                       "in {f}, skipping")
                continue

    stat_dict, sample_dict = extract_samples(opts, dat, eventnamef)
    if not stat_dict:  # event fails the mass cut, None returned
        continue

    for k in event_data:  # cycle over param names
        if k == "names": continue
        event_data[k]["median"].append(stat_dict[k]["median"])
        event_data[k]["mean"].append(stat_dict[k]["mean"])
        event_data[k]["samples"].append(sample_dict[k])

    event_data["names"].append(eventnamef)

############################ GWTC-5 release
for f in opts.o4bfilesname:
    eventnamef = os.path.splitext(path_leaf(f))[0]

    # FAR cut : Bypass for now
    #gwname = gw_name_from_pe(eventnamef)
    #far = far_from_gwosc(gwname, gwosc)
    #if far == -1. or far > opts.min_far:  # -1 is sentinel value for events not in file
    #    if far > opts.min_far: print(f"FAR for {gwname} is {far} : too high!")
    #    continue

    # Prefer NRSur, fall back to PhenomXPHM_SpinTaylor
    try:
        dat = h5py.File(f, 'r')['C00:NRSur7dq4/posterior_samples']
    except KeyError:
        try:
            dat = h5py.File(f, 'r')['C00:IMRPhenomXPHM-SpinTaylor/posterior_samples']
        except KeyError:
            try:  # One event ...
                dat = h5py.File(f, 'r')['C01:IMRPhenomXPHM-SpinTaylor/posterior_samples']
                print(f"That darn H1 calibration!  Using C01, exceptionally")
            except KeyError:
                print(f"Can't find 'C00:{{NRSur7dq4,IMRPhenomXPHM-SpinTaylor}}/posterior_samples' in {f}, skipping")
                continue

    stat_dict, sample_dict = extract_samples(opts, dat, eventnamef)
    if not stat_dict:  # event fails the mass cut, None returned
        continue

    for k in event_data:  # cycle over param names
        if k == "names": continue
        event_data[k]["median"].append(stat_dict[k]["median"])
        event_data[k]["mean"].append(stat_dict[k]["mean"])
        event_data[k]["samples"].append(sample_dict[k])

    event_data["names"].append(eventnamef)

# Save everything in separate files
for pn in pnames:
    gwdata_save(opts.tag+'_'+pn+'.h5', event_data, pn)

print('Done!')

