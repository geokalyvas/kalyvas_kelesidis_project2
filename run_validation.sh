#!/bin/bash
set -e

mkdir -p results_val
BASE="-hp hpatches -mir mirflickr -split split.txt -vocab 256 -S 500 -D 5000 -set validation -ivfflat -kclusters 72 -nprobe 5 -p 0.99 -seed 1"

echo "=== [1/10] Baseline: C=50, rho=0.8, tau=3, T=2000, adaptive=1 ==="
./verify $BASE -C 50 -rho 0.8 -tau 3 -T 2000 -adaptive 1 -o results_val/val_base_C50_rho0.8_tau3_T2000_ad1.txt

echo "=== [2/10] Sweep C=20 ==="
./verify $BASE -C 20 -rho 0.8 -tau 3 -T 2000 -adaptive 1 -o results_val/val_C20.txt

echo "=== [3/10] Sweep C=100 ==="
./verify $BASE -C 100 -rho 0.8 -tau 3 -T 2000 -adaptive 1 -o results_val/val_C100.txt

echo "=== [4/10] Sweep rho=0.7 ==="
./verify $BASE -C 50 -rho 0.7 -tau 3 -T 2000 -adaptive 1 -o results_val/val_rho0.7.txt

echo "=== [5/10] Sweep rho=0.9 ==="
./verify $BASE -C 50 -rho 0.9 -tau 3 -T 2000 -adaptive 1 -o results_val/val_rho0.9.txt

echo "=== [6/10] Sweep tau=2 ==="
./verify $BASE -C 50 -rho 0.8 -tau 2 -T 2000 -adaptive 1 -o results_val/val_tau2.txt

echo "=== [7/10] Sweep tau=5 ==="
./verify $BASE -C 50 -rho 0.8 -tau 5 -T 2000 -adaptive 1 -o results_val/val_tau5.txt

echo "=== [8/10] Sweep T=500 ==="
./verify $BASE -C 50 -rho 0.8 -tau 3 -T 500 -adaptive 1 -o results_val/val_T500.txt

echo "=== [9/10] Sweep T=1000 ==="
./verify $BASE -C 50 -rho 0.8 -tau 3 -T 1000 -adaptive 1 -o results_val/val_T1000.txt

echo "=== [10/10] Adaptive=0 (σταθερές T=2000 δοκιμές) ==="
./verify $BASE -C 50 -rho 0.8 -tau 3 -T 2000 -adaptive 0 -o results_val/val_adaptive0.txt

echo "ΟΛΟΚΛΗΡΩΘΗΚΑΝ ΟΛΑ ΤΑ VALIDATION ΠΕΙΡΑΜΑΤΑ!"