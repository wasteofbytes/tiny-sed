#!/bin/sh
# Reproduce the study from the Architecture 001 pool and checkpoints.
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir -p runs/edge
python edge_train.py labels
python edge_teacher.py
python edge_features.py base 24 40 64 win short 8k
python edge_background.py
python edge_eval.py baseline

pilot() {
    python edge_train.py "$@" --epochs 8 --count 140
}
pilot p_log
pilot p_pcen --mode pcen
pilot p_both --mode both
for front in 24 40 64 win short 8k; do
    pilot "p_$front" --front "$front"
done
pilot p_none --weight 0
pilot p_no_time --temporal 0
pilot p_dense --dense
for weight in 0.25 0.5 0.75; do
    for temp in 1 2; do
        if [ "$weight" = 0.5 ] && [ "$temp" = 1 ]; then continue; fi
        pilot "kd_${weight}_$temp" --weight "$weight" --temp "$temp"
    done
done
pilot lr15 --lr .0015
pilot lr30 --lr .003
for net in compact slim; do
    pilot "${net}_lr15" --"$net" --front 64 --mode both --lr .0015
    pilot "${net}_lr30" --"$net" --front 64 --mode both --lr .003
    pilot "${net}_lr50" --"$net" --front 64 --mode both --lr .005
done

python edge_train.py tiny --mode both --epochs 26
python edge_train.py small --mode both --width 2 --epochs 26
python edge_train.py hybrid --mode both --hybrid --epochs 26 --lr .003
for seed in 42 43 44; do
    suffix="_$seed"
    if [ "$seed" = 42 ]; then suffix=""; fi
    python edge_train.py "compact$suffix" --mode both --front 64 --compact --lr .005 --epochs 26 --seed "$seed"
    python edge_train.py "slim$suffix" --mode both --front 64 --slim --lr .0015 --epochs 15 --count 220 --seed "$seed"
done
for k in 8 10; do
    python edge_train.py "slim$k" --mode both --front 64 --slim --channels "$k" --lr .0015 --epochs 15 --count 220
done
python edge_eval.py survey
for net in tiny small hybrid slim8 slim10 slim compact; do
    python edge_quant.py "$net"
    python edge_eval.py "$net" --test
done
for net in slim compact; do
    python edge_verify.py "$net" qat
    cp runs/edge/model.h runs/edge/model.json "runs/edge/${net}_qat_c/"
    if command -v zig >/dev/null 2>&1; then
        python mcu/check_arm.py
        cp runs/edge/cortex-m4f.json "runs/edge/${net}_qat_c/"
    fi
done
python edge_eval.py compare
