#!/bin/bash
set -e

mkdir -p results_test

# Παράμετροι που επιλέχθηκαν από το validation set
BEST_C=50
BEST_RHO=0.8
BEST_TAU=3
BEST_T=2000
VER_ARGS="-C $BEST_C -rho $BEST_RHO -tau $BEST_TAU -T $BEST_T -p 0.99 -adaptive 1 -seed 1"

for D in 1000 5000 10000 25000; do
    case $D in
        1000)  KCLUST=34 ;;
        5000)  KCLUST=72 ;;
        10000) KCLUST=101 ;;
        25000) KCLUST=159 ;;
    esac

    BASE="-hp hpatches -mir mirflickr -split split.txt -vocab 256 -S 500 -D $D -set test"

    echo "================ TEST SET | D = $D ================"
    ./verify $BASE -exact $VER_ARGS -o results_test/test_exact_D${D}.txt
    ./verify $BASE -lsh -k 4 -L 5 -w 0.05 $VER_ARGS -o results_test/test_lsh_D${D}.txt
    ./verify $BASE -hypercube -kproj 10 -w 0.05 -M 500 -probes 10 $VER_ARGS -o results_test/test_hypercube_D${D}.txt
    ./verify $BASE -ivfflat -kclusters $KCLUST -nprobe 5 $VER_ARGS -o results_test/test_ivfflat_D${D}.txt
    ./verify $BASE -ivfpq -kclusters $KCLUST -nprobe 5 -M 16 -nbits 8 $VER_ARGS -o results_test/test_ivfpq_D${D}.txt
done

echo "ΟΛΟΚΛΗΡΩΘΗΚΑΝ ΟΛΑ ΤΑ TEST ΠΕΙΡΑΜΑΤΑ!"