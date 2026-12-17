#!/bin/bash

#--discard  5500\
nohup python eval_m1m2chieff_marginalize.py \
    --iterative-result  /home/thomas.dent/gitligo/iter-kde/bin/261208_bw0p15_0p2_maxbuf10/seed12_kde_iteration.hdf5\
    --grid-minima  3 3 -1\
    --grid-maxima  150 150 1\
    --grid-npoints 125 125  81\
    --discard  6000\
    --start-iter  0\
    --end-iter  1000\
    --integrate-kde marginalized\
    --output-tag  /home/jam.sadiq/public_html/pop-bbh/o4_paper/261208_bw0p15_0p2_maxbuf10/update_PR_full_bbh_fix_pe \
    --pathplot /home/jam.sadiq/public_html/pop-bbh/o4_paper/261208_bw0p15_0p2_maxbuf10/    &

nohup python eval_m1m2chieff_marginalize.py \
    --iterative-result  /home/thomas.dent/gitligo/iter-kde/bin/261210_bw0p2_0p2_maxbuf10/seed12_kde_iteration.hdf5\
    --grid-minima  3 3 -1\
    --grid-maxima  150 150 1\
    --grid-npoints 125 125  81\
    --discard  6000\
    --start-iter  0\
    --end-iter  1000\
    --integrate-kde marginalized\
    --output-tag  /home/jam.sadiq/public_html/pop-bbh/o4_paper/261210_bw0p2_0p2_maxbuf10/update_PR_full_bbh_fix_pe \
    --pathplot /home/jam.sadiq/public_html/pop-bbh/o4_paper/261210_bw0p2_0p2_maxbuf10/    &

