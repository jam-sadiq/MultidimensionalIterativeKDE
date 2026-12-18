# To be run in the ../src/ directory
# The file GW190521_posterior_samples.h5 can be obtained from https://dcc.ligo.org/LIGO-P2000158/public
# Other IGWN-GWTC hdf5 sample files correspond to public releases for BBH events with FAR < 1/yr.

python get_random_PE.py \
 --rsample 1000 \
 --o3afilesname /home/rp.o4/catalogs/GWTC-2.1/data-release/IGWN-GWTC2p1-v2-GW*_PEDataRelease_mixed_cosmo.h5 \
 --o3asamples IMRPhenomXPHM \
 --gw190521-nrsur-file /home/thomas.dent/git/MultidimensionalIterativeKDE/data/GW190521_posterior_samples.h5 \
 --o3bfilesname /home/rp.o4/catalogs/GWTC-3/data-release/IGWN-GWTC3p0-v1-GW*_PEDataRelease_mixed_cosmo.h5 \
 --o4afilesname /home/rp.o4/catalogs/GWTC-4p1/GWTC4p1-Stable_Release-3/18965dda8_5/bbh_only/IGWN-GWTC4p1-18965dda8_5-GW*.hdf5 \
 --o4bfilesname /home/rp.o4/catalogs/GWTC-5/GWTC5-Stable_Release-8/4c51f4201_25/bbh_only/IGWN-GWTC5p0-4c51f4201_25-GW*.hdf5 \
 --catalog-file ../run_scripts/gwosc_o123_bbh_events_FARlt1.txt \
 --min-far 1. \
 --tag GWTC2p1PHEN_GWTC3_GWTC4p1_GWTC5R8_SEED12 \
 --seed 12 \
 --min-median-mass 3.
