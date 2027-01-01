#!/bin/sh
# Run from apps/classifier for the checked-in model or a generated model.
set -eu
out=${1:-runs/edge}
mkdir -p "$out"
tables=mcu/compact
if [ -f "$out/model.h" ]; then tables=$out; fi
flags="-std=c11 -Wall -Werror -ffp-contract=off"
${CC:-cc} -O3 $flags -I"$tables" -fPIC -shared -DAUDIO_TEST mcu/audio.c -o "$out/audio.so"
if command -v zig >/dev/null 2>&1; then
    zig cc $flags -I"$tables" -target thumb-freestanding-eabihf -mcpu=cortex_m4+vfp4d16sp \
        -mfloat-abi=hard -Oz -g -ffreestanding -fno-unwind-tables -fstack-size-section \
        -nostdlib -Wl,--entry=audio_push -Wl,--no-gc-sections mcu/audio.c -o "$out/audio.elf"
fi
