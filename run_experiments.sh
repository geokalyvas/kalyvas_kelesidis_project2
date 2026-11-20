#!/bin/bash

echo "==================================================================="
echo " ΕΝΑΡΞΗ ΠΕΙΡΑΜΑΤΩΝ"
echo " Σύνολο: Test Set | Distractors: 1K, 5K, 10K, 25K"
echo "==================================================================="

DISTRACTORS=(1000 5000 10000 25000)

for D in "${DISTRACTORS[@]}"; do
    echo -e "\n\n*****************************************************"
    echo " ΤΡΕΧΟΥΝ ΤΑ ΠΕΙΡΑΜΑΤΑ ΜΕ D = $D "
    echo "*****************************************************"

    # Κοινές παράμετροι 
    BASE_ARGS="-split split.txt -hp hpatches -mir mirflickr -vocab 256 -S 500 -D $D -set test -seed 1"

    # Καθορισμός βέλτιστων παραμέτρων ανάλογα με το μέγεθος των distractors (D)
    if [ "$D" -eq 1000 ]; then
        LSH_ARGS="-k 4 -L 10 -w 0.1"
        HYP_ARGS="-kproj 10 -w 0.05 -M 500 -probes 10"
        IVFF_ARGS="-kclusters 5 -nprobe 3"
        IVFPQ_ARGS="-kclusters 5 -nprobe 3 -M 16 -nbits 8"
    elif [ "$D" -eq 5000 ]; then
        LSH_ARGS="-k 4 -L 10 -w 0.1"
        HYP_ARGS="-kproj 10 -w 0.05 -M 1000 -probes 20"
        IVFF_ARGS="-kclusters 10 -nprobe 5"
        IVFPQ_ARGS="-kclusters 5 -nprobe 5 -M 16 -nbits 8"
    elif [ "$D" -eq 10000 ]; then
        LSH_ARGS="-k 4 -L 7 -w 0.1"
        HYP_ARGS="-kproj 10 -w 0.05 -M 1000 -probes 15"
        IVFF_ARGS="-kclusters 10 -nprobe 5"
        IVFPQ_ARGS="-kclusters 5 -nprobe 3 -M 16 -nbits 8"
    elif [ "$D" -eq 25000 ]; then
        LSH_ARGS="-k 4 -L 10 -w 0.1"
        HYP_ARGS="-kproj 10 -w 0.05 -M 500 -probes 10"
        IVFF_ARGS="-kclusters 10 -nprobe 5"
        IVFPQ_ARGS="-kclusters 5 -nprobe 5 -M 16 -nbits 8"
    fi

    # 1. Exact Search
    echo -e "\n---> [1/5] Εκτέλεση Exact Search (D=$D)..."
    ./search $BASE_ARGS -exact -o results_exact_D${D}.txt

    # 2. LSH
    echo -e "\n---> [2/5] Εκτέλεση LSH (D=$D)..."
    ./search $BASE_ARGS -lsh $LSH_ARGS -o results_lsh_D${D}.txt

    # 3. Hypercube 
    echo -e "\n---> [3/5] Εκτέλεση Hypercube (D=$D)..."
    ./search $BASE_ARGS -hypercube $HYP_ARGS -o results_hypercube_D${D}.txt

    # 4. IVFFlat 
    echo -e "\n---> [4/5] Εκτέλεση IVFFlat (D=$D)..."
    ./search $BASE_ARGS -ivfflat $IVFF_ARGS -o results_ivfflat_D${D}.txt

    # 5. IVFPQ 
    echo -e "\n---> [5/5] Εκτέλεση IVFPQ (D=$D)..."
    ./search $BASE_ARGS -ivfpq $IVFPQ_ARGS -o results_ivfpq_D${D}.txt

done

echo -e "\n==================================================================="
echo " ΟΛΑ ΤΑ ΠΕΙΡΑΜΑΤΑ ΟΛΟΚΛΗΡΩΘΗΚΑΝ ΕΠΙΤΥΧΩΣ!"
echo "==================================================================="