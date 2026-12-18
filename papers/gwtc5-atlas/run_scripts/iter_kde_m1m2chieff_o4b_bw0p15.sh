# To be run from ../src/ directory
# The --injectionfile argument is used for filtering PE samples from a small number of low-SNR events
# The file can be obtained from https://zenodo.org/records/7890437

TODAY=261208_bw0p15_0p2_maxbuf10
SAMPLES=GWTC2p1PHEN_GWTC3_GWTC4p1_GWTC5R8_SEED12

nohup python iterative_kde_m1m2chieff_fixbw.py \
 --samples-dim1 ../pe_samples/${SAMPLES}_m1src.h5 \
 --samples-dim2 ../pe_samples/${SAMPLES}_m2src.h5 \
 --samples-dim3 ../pe_samples/${SAMPLES}_chieff.h5 \
 --pe-chieff-prior \
 --pdet-runs o3 o4a1 o4b \
 --pathplot ${TODAY}/ \
 --output-filename ${TODAY}/seed12 \
 --bw-dim1dim2 0.15 \
 --bw-dim3 0.2 \
 --n-iterations 7000 \
 --buffer-start 0 \
 --buffer-interval 1000 \
 --buffer-average median \
 --samples-redshift ../pe_samples/${SAMPLES}_redshift.h5 \
 --samples-dl ../pe_samples/${SAMPLES}_dl.h5 \
 --samples-vt ../sensitivity/VT_O4B_UPDATED_SEED12.hdf5 \
 --injectionfile /home/thomas.dent/virtualenvs/env_p310/lib/python3.10/site-packages/cbc_pdet/endo3_bbhpop-LIGO-T2100113-v12.hdf5 &
