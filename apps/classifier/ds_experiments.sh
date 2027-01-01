#!/bin/sh
# Use the fixed Architecture 002 pool, teacher scores, and Compact reference.
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python ds_cnn.py prepare
for width in 64 112; do
    for action in train qat evaluate verify; do
        python ds_cnn.py "$action" --width "$width"
    done
    python mcu/check_arm.py "runs/dscnn/ds${width}_qat_c"
done
for bands in 32 64; do
    net="ds$bands"
    front="$bands"
    if [ "$bands" = 32 ]; then front=base; fi
    python edge_train.py "$net" --mode both --dscnn --front "$front" --epochs 20 --count 240 --lr .005
    python edge_quant.py "$net"
    python edge_eval.py "$net" --test
    build="runs/edge/${net}_qat_c"
    python edge_verify.py "$net" qat --build-dir "$build"
    python mcu/check_arm.py "$build"
done
python ds_report.py
