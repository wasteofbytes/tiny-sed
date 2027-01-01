# Compact INT8 audio classifier

The shipped model accepts continuous mono 16 kHz signed PCM16. It returns ten scores and two bit masks every 320 ms. The C inference code has one static stream and no heap, filesystem, math library or ML runtime dependency. It uses floating-point arithmetic for part of the frontend. The measured target was a Cortex-M4F build under emulation.

## Try it on a little-endian host

Run these commands **from the directory containing this file**. Only the demo uses standard I/O. It ignores a partial frame at EOF.

```sh
cc -std=c11 -O3 -ffp-contract=off -Icompact audio.c demo.c -o audio-demo
./audio-demo < audio-16k-mono.s16le > detections.csv
```

For WAV input, a converter such as FFmpeg can supply the raw samples.

```sh
ffmpeg -v error -i recording.wav -ar 16000 -ac 1 -f s16le - | ./audio-demo > detections.csv
```

The first line of results has time 0.32 s. The last ten columns contain **current** scores. `rising_mask` identifies newly active classes. `live_mask` stays high while the class stays active. `clip_mask` summarizes up to 9.92 seconds and can stay high long after a sound ends.

## Integrate on a board

Compile `audio.c` with `compact/` on the include path. Keep `compact/model.h` in flash. Link the application against `audio.h`. The TFLite file is a separate implementation of the CNN and can stay off the board for this path.

```c
#include "audio.h"

static uint16_t previous;

void start_listening(void) {
    audio_reset();
    previous = 0;
}

uint16_t process_frame(const int16_t samples[320]) {
    AudioResult result;
    if (!audio_push(samples, &result)) return 0;
    uint16_t rising = result.live_tags & ~previous;
    previous = result.live_tags;
    return rising;
}
```

Call `start_listening` once, then call `process_frame` in order every 20 ms. Reset after a discontinuity. The function is single-stream and non-reentrant. Use a queue between capture and inference. Every sixteenth push runs the CNN, so measure backlog on the intended hardware before choosing queue depth.

Bits 0–9 represent Alarm, Bark, Cough, Explosion, Gunshot, Laughter, Screaming, Vehicle horn, Whispering and Whistling. More than one bit can be set. A zero mask is valid. For fewer alerts, build a mask from `result.current[i] >= 0.80f` in the application before finding rising edges. In continuous replay this reduced event recall from 36.59% to 22.69%. The model misses many events and household noises can trigger it.

## TFLite interface

`compact/compact_qat.tflite` contains the integer CNN. The application supplies the causal frontend, CNN state, sigmoid and tag logic. `compact/model.json` contains training means, standard deviations, cutoffs and class order. The `front` array gives sample rate, FFT length, window length and mel count. The hop is 320 samples.

1. Initialize each history input to its quantized zero point. For Compact the four history shapes in NHWC order are `[1,3,64,2]`, `[1,2,16,12]`, `[1,2,8,24]` and `[1,2,4,48]`. Their zero points are 0, −128, −128 and −128.
2. Fill the first input `[1,16,64,2]` with interleaved standardized log-mel and PCEN values. Round to signed int8 with scale 5/127 and clamp to ±127. Invoke once per 320 ms.
3. Output zero is ten signed logits. Multiply by its tensor scale and apply sigmoid. For each of outputs 1–4, copy the last rows along time into the corresponding history input, taking exactly the input's time dimension. Keep this state until reset.
4. The graph requires concatenation, pad, convolution and max pooling. Host LiteRT was tested. Measure the arena and verify kernel support with the chosen embedded runtime.

## Recheck the build

From the parent classifier directory, use Python 3.11 and a C compiler. Installing `mcu/requirements.txt` adds the optional cross-compiler and emulator. The commands below put the Zig executable on the search path.

```sh
python -m pip install -r mcu/requirements.txt
export PATH="$(python -c 'import pathlib,ziglang; print(pathlib.Path(ziglang.__file__).parent)'):$PATH"
sh mcu/build.sh
python mcu/check_arm.py
```

Set `CC="zig cc"` if the host lacks `cc`. The build uses a generated `runs/edge/model.h` when present and otherwise uses the supplied Compact tables. The ELF is a freestanding test image without board startup, drivers or an interrupt vector. The emulator checks 64 synthetic frames against native C. The flash and RAM totals exclude the rest of the firmware.
