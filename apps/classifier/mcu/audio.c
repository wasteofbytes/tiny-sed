/* Allocation-free reference inference. The generated tables stay in flash. */
#include "audio.h"
#include <stddef.h>
/* All copies are disjoint or move a sliding window toward a lower address. */
static void copy_forward(void *dst, const void *src, size_t bytes) {
    unsigned char *d = dst;
    const unsigned char *s = src;
    while (bytes--)
        *d++ = *s++;
}
static void fill(void *dst, int v, size_t bytes) {
    unsigned char *d = dst;
    while (bytes--)
        *d++ = (unsigned char)v;
}

typedef struct {
    int t, w, in, out, kt, kf, st, sf, left, ot, ow, depth, pool, off;
    const int8_t *weight;
    const int32_t *bias, *mul;
    const int8_t *shift;
} Layer;
#include "model.h"

#ifdef MFCC
#define FFT 1024
#define WIN 640
#define INPUT_BYTES (49 * MFCC)
#else
#define FFT 512
#define WIN 400
#define INPUT_BYTES (16 * BANDS * CHANNELS)
#endif

static struct {
    int16_t pcm[WIN];
    int32_t re[FFT], im[FFT];
    float mag[FFT / 2 + 1];
#ifdef MFCC
    int8_t window[INPUT_BYTES];
#else
    float smooth[BANDS];
    int8_t history[STATE];
#endif
    int8_t work[2][PREFIX + WORK];
    float recent[31][10];
    unsigned frame, pos, initialized;
} state;

static float interp(const float *tab, float f) {
    float x = f * 128.0f;
    int i = (int)x;
    if (i >= 128)
        return tab[128];
    return tab[i] + (x - i) * (tab[i + 1] - tab[i]);
}

static float ln_pos(float x) {
    union {
        float f;
        uint32_t u;
    } a = {.f = x};
    int exp = (int)(a.u >> 23) - 127;
    a.u = (a.u & 0x7fffffu) | 0x3f800000u;
    return exp * 0.69314718056f + interp(ln_table, a.f - 1.0f);
}

static float exponential(float x) {
    float z = x * 1.44269504089f;
    int e = (int)z;
    if (e > z)
        --e;
    union {
        float f;
        uint32_t u;
    } a = {.u = (uint32_t)(e + 127) << 23};
    return a.f * interp(exp_table, z - e);
}

static float root(float x) { return x > 0.0f ? exponential(0.5f * ln_pos(x)) : 0.0f; }

static int8_t feature(float x, int ch) {
    float y = (x - feature_mean[ch]) * feature_scale[ch];
    if (y > 127)
        return 127;
    if (y < -127)
        return -127;
    return (int8_t)(y + (y < 0 ? -0.5f : 0.5f));
}

/* Q15 samples and coefficients. Keep seven extra fractional bits through the FFT. */
static void frontend(const int16_t *pcm, int8_t *dest) {
    copy_forward(state.pcm, state.pcm + 320, (WIN - 320) * sizeof(int16_t));
    copy_forward(state.pcm + WIN - 320, pcm, 320 * sizeof(int16_t));
    for (unsigned i = 0, j = 0; i < FFT; i++) {
        state.re[j] = i < WIN ? ((int32_t)state.pcm[i] * hann[i] + 128) >> 8 : 0;
        state.im[j] = 0;
        unsigned bit = FFT / 2;
        while (bit && (j & bit)) {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
    }
    for (int half = 1; half < FFT; half *= 2) {
        for (int k = 0; k < half; k++) {
            int idx = k * (FFT / 2 / half);
            int32_t wr = sine[idx + FFT / 4], wi = -sine[idx];
            for (int i = k; i < FFT; i += 2 * half) {
                int j = i + half;
                int32_t r = state.re[j], v = state.im[j];
                int32_t tr = (int32_t)(((int64_t)wr * r - (int64_t)wi * v + 16384) >> 15);
                int32_t ti = (int32_t)(((int64_t)wi * r + (int64_t)wr * v + 16384) >> 15);
                state.re[j] = state.re[i] - tr;
                state.im[j] = state.im[i] - ti;
                state.re[i] += tr;
                state.im[i] += ti;
            }
        }
    }
    for (int i = 0; i <= FFT / 2; i++) {
        float a = state.re[i] / 4194304.0f, b = state.im[i] / 4194304.0f;
        state.mag[i] = root(a * a + b * b);
    }
#ifdef MFCC
    float logmel[BANDS];
#endif
    for (int ch = 0; ch < BANDS; ch++) {
        float m = 0;
        int k = mel_start[ch];
        for (int j = mel_offsets[ch]; j < mel_offsets[ch + 1]; j++)
            m += state.mag[k++] * mel_weights[j];
        m /= 32767.0f;
#ifdef MFCC
        logmel[ch] = ln_pos(m > 1e-5f ? m : 1e-5f);
#elif USE_LOG
        *dest++ = feature(ln_pos(m > 1e-5f ? m : 1e-5f), 0);
#endif
#if USE_PCEN
        float s = state.initialized ? .95f * state.smooth[ch] + .05f * m : m;
        state.smooth[ch] = s;
        float gain = exponential(-.98f * ln_pos(s > 1e-5f ? s : 1e-5f));
        *dest++ = feature(root(m * gain + 2.0f) - 1.41421356f, 1);
#endif
    }
#ifdef MFCC
    for (int i = 0; i < MFCC; i++) {
        float c = 0;
        for (int j = 0; j < BANDS; j++)
            c += dct[i * BANDS + j] * logmel[j];
        *dest++ = feature(c, i);
    }
#else
    state.initialized = 1;
#endif
}

static int8_t requant(int32_t acc, int32_t multiplier, int shift, int zero) {
    /* Match LiteRT's two-stage rounding, including negative ties. */
    int right = shift < 0 ? -shift : 0;
    int64_t product = (int64_t)acc * multiplier;
    if (shift > 0)
        product *= 1LL << shift;
    int32_t v = (int32_t)((product + (1LL << 30)) >> 31);
    if (right)
        v = (v + (1 << (right - 1)) - (v < 0)) >> right;
    v += zero;
    return v < -128 ? -128 : (v > 127 ? 127 : (int8_t)v);
}

static int8_t *network(void) {
    int8_t *x = state.work[0] + PREFIX;
    for (int n = 0; n < LAYERS; n++) {
        const Layer *l = layers + n;
        int8_t *y = state.work[(n + 1) & 1] + PREFIX;
#ifdef MFCC
        const int8_t *src = x;
        int top = ((l->ot - 1) * l->st + l->kt - l->t) / 2;
        if (n == LAYERS - 1) {
            for (int i = 0; i < l->in; i++) {
                int sum = 0;
                for (int j = 0; j < GAP_SIZE; j++)
                    sum += x[j * l->in + i];
                x[i] = (sum + (sum >= 0 ? GAP_SIZE / 2 : -GAP_SIZE / 2)) / GAP_SIZE;
            }
        }
#else
        int hist = (l->kt - l->st) * l->w * l->in;
        const int8_t *src = x - hist;
        copy_forward(x - hist, state.history + l->off, hist);
        copy_forward(state.history + l->off, x + l->t * l->w * l->in - hist, hist);
#endif
        for (int t = 0; t < l->ot; t++)
            for (int f = 0; f < l->ow; f++)
                for (int o = 0; o < l->out; o++) {
                    int32_t acc = l->bias[o];
                    for (int a = 0; a < l->kt; a++)
                        for (int b = 0; b < l->kf; b++) {
                            int k = f * l->sf + b - l->left;
                            if (k < 0 || k >= l->w)
                                continue;
                            int row = t * l->st + a;
#ifdef MFCC
                            row -= top;
                            if (row < 0 || row >= l->t)
                                continue;
#endif
                            const int8_t *v = src + (row * l->w + k) * l->in;
                            if (l->depth) {
                                acc += (v[o] + 128) * l->weight[(a * l->kf + b) * l->out + o];
                            } else {
                                const int8_t *w = l->weight + ((o * l->kt + a) * l->kf + b) * l->in;
                                for (int i = 0; i < l->in; i++)
                                    acc += (v[i] + (n ? 128 : 0)) * w[i];
                            }
                        }
                    y[(t * l->ow + f) * l->out + o] =
                        requant(acc, l->mul[o], l->shift[o], n == LAYERS - 1 ? 0 : -128);
                }
        if (l->pool) {
            for (int t = 0; t < l->ot / 2; t++)
                for (int f = 0; f < l->ow / 2; f++)
                    for (int o = 0; o < l->out; o++) {
                        int8_t *v = y + (2 * t * l->ow + 2 * f) * l->out + o;
                        int8_t best = v[0];
                        for (int j = 1; j < 4; j++) {
                            int8_t u = v[((j >> 1) * l->ow + (j & 1)) * l->out];
                            if (u > best)
                                best = u;
                        }
                        y[(t * (l->ow / 2) + f) * l->out + o] = best;
                    }
        }
        x = y;
    }
    return x;
}

void audio_reset(void) {
    fill(&state, 0, sizeof(state));
#ifndef MFCC
    fill(state.history + layers[1].off, -128, STATE - layers[1].off);
#endif
}

int audio_push(const int16_t pcm[320], AudioResult *result) {
#ifdef MFCC
    copy_forward(state.window, state.window + MFCC, INPUT_BYTES - MFCC);
    frontend(pcm, state.window + INPUT_BYTES - MFCC);
#else
    frontend(pcm, state.work[0] + PREFIX + state.frame * BANDS * CHANNELS);
#endif
    if (++state.frame != 16)
        return 0;
    state.frame = 0;
#ifdef MFCC
    copy_forward(state.work[0], state.window, INPUT_BYTES);
#endif
    int8_t *q = network();
    float peak = 0;
    result->clip_tags = result->live_tags = 0;
    for (int i = 0; i < 10; i++) {
        float p = prob[q[i] + 128];
        state.recent[state.pos][i] = result->current[i] = p;
        if (p >= LIVE_SCORE)
            result->live_tags |= 1u << i;
        float sum = 0, square = 0;
        for (int t = 0; t < 31; t++) {
            float v = state.recent[t][i];
            sum += v;
            square += v * v;
        }
        float score = square / (sum > 1e-8f ? sum : 1e-8f);
        result->pooled[i] = score;
        if (score > peak)
            peak = score;
    }
    for (int i = 0; i < 10; i++)
        if (result->pooled[i] >= MIN_SCORE && result->pooled[i] >= RELATIVE * peak)
            result->clip_tags |= 1u << i;
    state.pos = (state.pos + 1) % 31;
    return 1;
}

#ifdef AUDIO_TEST
unsigned audio_ram(void) { return sizeof(state); }
void audio_quantize(const int16_t *frame, int8_t *output) { frontend(frame, output); }
void audio_invoke(const int8_t *features, int8_t *output) {
    copy_forward(state.work[0] + PREFIX, features, INPUT_BYTES);
    copy_forward(output, network(), 10);
}
#endif
