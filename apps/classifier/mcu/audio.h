#ifndef AUDIO_H
#define AUDIO_H
#include <stdint.h>
/* One mono 16 kHz stream. Class order follows the exported metadata. */
typedef struct {
    uint16_t live_tags, clip_tags;
    float current[10], pooled[10];
} AudioResult;

void audio_reset(void);
/* Feed exactly 320 PCM16 samples. Returns 1 with results every 16 calls. */
int audio_push(const int16_t pcm[320], AudioResult *result);
#endif
