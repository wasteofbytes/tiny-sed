/* Stream little-endian mono PCM16 at 16 kHz from stdin on a little-endian host. */
#include "audio.h"
#include <stdio.h>

int main(void) {
    AudioResult result;
    int16_t pcm[320];
    unsigned tick = 0;
    uint16_t active = 0;
    audio_reset();
    puts("seconds,rising_mask,live_mask,clip_mask,Alarm,Bark,Cough,Explosion,Gunshot,Laughter,"
         "Screaming,Vehicle horn,Whispering,Whistling");
    while (fread(pcm, sizeof(pcm), 1, stdin) == 1) {
        if (!audio_push(pcm, &result))
            continue;
        unsigned rising = result.live_tags & ~active;
        active = result.live_tags;
        printf("%.2f,%u,%u,%u", ++tick * .32, rising, (unsigned)active, (unsigned)result.clip_tags);
        for (int i = 0; i < 10; ++i)
            printf(",%.6f", result.current[i]);
        putchar('\n');
    }
    return ferror(stdin) || ferror(stdout);
}
