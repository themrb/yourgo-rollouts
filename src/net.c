/* gnubg's neural nets, run over batches of positions.
 *
 * YG_EXACT does, for each position, the same float operations in the same order as the reference gnubg
 * build's EvaluateAVX() (lib/neuralnetsse.c: AVX, no fused multiply-add, true division): hidden sums start
 * from the thresholds and take the inputs that are not zero in input order; the hidden sigmoid is the
 * table one, eight nodes at a time; each output is eight running sums folded as gnubg folds them, then
 * the scalar table sigmoid. So its outputs are gnubg's bit for bit.
 * YG_FMA is the same with fused multiply-add. yg_net_dense is the plain dense product a GPU would do.
 * Compile with -ffp-contract=off so the compiler fuses nothing on its own.
 * Derived from GNU Backgammon, GPL v3 or later. */
#include <immintrin.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "yg.h"
#include "core.h"

#define likely(x) __builtin_expect(!!(x), 1)
#define unlikely(x) __builtin_expect(!!(x), 0)
#include "gnubg/sigmoid.inc"

typedef struct {
    unsigned int cInput, cHidden, cOutput;
    float rBetaHidden, rBetaOutput;
    float *hw, *ow, *ht, *ot;   /* hidden weights [input][hidden], output weights [output][hidden], thresholds */
} net;
static net nets[6];
static void init_bit_places(void);
extern void yg_gs_two_sided(const char *path);

static float *
amalloc(size_t n)
{
    void *p = NULL;

    if (posix_memalign(&p, 64, (n * sizeof(float) + 63) / 64 * 64))
        abort();
    return p;
}

static int
load_net(net * nn, FILE * f)
{
    int dummy;

    if (fread(&nn->cInput, 4, 1, f) < 1 || fread(&nn->cHidden, 4, 1, f) < 1 || fread(&nn->cOutput, 4, 1, f) < 1 ||
        fread(&dummy, 4, 1, f) < 1 || fread(&nn->rBetaHidden, 4, 1, f) < 1 || fread(&nn->rBetaOutput, 4, 1, f) < 1)
        return -1;
    if (nn->cHidden % 8 || nn->cOutput != 5 || nn->cInput > 256)
        return -1;
    nn->hw = amalloc(nn->cInput * nn->cHidden);
    nn->ow = amalloc(nn->cHidden * nn->cOutput);
    nn->ht = amalloc(nn->cHidden);
    nn->ot = amalloc(nn->cOutput);
    if (fread(nn->hw, 4, nn->cInput * nn->cHidden, f) < nn->cInput * nn->cHidden ||
        fread(nn->ow, 4, nn->cHidden * nn->cOutput, f) < nn->cHidden * nn->cOutput ||
        fread(nn->ht, 4, nn->cHidden, f) < nn->cHidden || fread(nn->ot, 4, nn->cOutput, f) < nn->cOutput)
        return -1;
    return 0;
}

int
yg_init(const char *weights_wd, const char *bearoff_os, const char *bearoff_ts)
{
    /* the order of gnubg.wd: contact, race, crashed, then the pruning nets contact, crashed, race */
    static const int order[6] = { YG_NET_CONTACT, YG_NET_RACE, YG_NET_CRASHED, YG_NETP_CONTACT, YG_NETP_CRASHED, YG_NETP_RACE };
    FILE *f = fopen(weights_wd, "rb");
    float r[2];
    int i;

    if (!f || fread(r, 4, 2, f) < 2 || r[0] != 472.3782f || r[1] != 1.01f)
        return -1;
    for (i = 0; i < 6; i++)
        if (load_net(&nets[order[i]], f))
            return -2;
    fclose(f);
    init_bit_places();
    yg_gs_two_sided(strdup(bearoff_ts));
    if (yg_core_init(bearoff_os, bearoff_ts))
        return -3;
    return 0;
}

int
yg_net_shape(int n, int *cin, int *chid)
{
    *cin = (int) nets[n].cInput;
    *chid = (int) nets[n].cHidden;
    return 0;
}

const float *
yg_net_weights(int n, const float **hw, const float **ow, const float **ht, const float **ot, float *bh, float *bo)
{
    *hw = nets[n].hw; *ow = nets[n].ow; *ht = nets[n].ht; *ot = nets[n].ot;
    *bh = nets[n].rBetaHidden; *bo = nets[n].rBetaOutput;
    return nets[n].hw;
}

/* gnubg's vector table sigmoid, 1 / (1 + e^x) */
static inline __m256
sigmoid_ps(__m256 xin)
{
    const __m256 ones = _mm256_set1_ps(1.0f), tens = _mm256_set1_ps(10.0f);
    const __m256 mask = _mm256_cmp_ps(xin, _mm256_setzero_ps(), _CMP_LT_OS);
    __m256 x1, ex, c;
    __m256i i;

    xin = _mm256_and_ps(xin, _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF)));
    x1 = _mm256_min_ps(xin, tens);
    x1 = _mm256_mul_ps(x1, tens);
    i = _mm256_cvttps_epi32(x1);
    ex = _mm256_i32gather_ps(e, i, 4);
    x1 = _mm256_sub_ps(x1, _mm256_cvtepi32_ps(i));
    x1 = _mm256_add_ps(x1, tens);
    x1 = _mm256_mul_ps(x1, ex);
    x1 = _mm256_add_ps(x1, ones);
    c = _mm256_div_ps(ones, x1);
    return _mm256_blendv_ps(c, _mm256_sub_ps(ones, c), mask);
}

#define MAXH 256

/* for a byte m: the places of its set bits, lowest first, one per byte */
static uint64_t bit_places[256];

static void
init_bit_places(void)
{
    int m, k, n;

    for (m = 0; m < 256; m++) {
        uint64_t x = 0;

        for (k = 0, n = 0; k < 8; k++)
            if (m & (1 << k))
                x |= (uint64_t) k << (8 * n++);
        bit_places[m] = x;
    }
}

static inline __attribute__((always_inline)) void
hidden_block(const net * nn, const unsigned char *act, const float *scale, unsigned int cActive, unsigned int h,
             const int nv, float *ar, const int fma)
{
    const unsigned int cHidden = nn->cHidden;
    __m256 acc[8];
    unsigned int i;
    int k;

    for (k = 0; k < nv; k++)
        acc[k] = _mm256_load_ps(nn->ht + h + k * 8);
    for (i = 0; i < cActive; i++) {
        const float *pw = nn->hw + (size_t) act[i] * cHidden + h;
        const __m256 s = _mm256_broadcast_ss(scale + act[i]);

        for (k = 0; k < nv; k++)
            acc[k] = fma ? _mm256_fmadd_ps(_mm256_load_ps(pw + k * 8), s, acc[k])
                : _mm256_add_ps(acc[k], _mm256_mul_ps(_mm256_load_ps(pw + k * 8), s));
    }
    for (k = 0; k < nv; k++)
        _mm256_store_ps(ar + h + k * 8, acc[k]);
}

static inline __attribute__((always_inline)) void
net_one(const net * nn, const float *in, float *out, const int fma)
{
    const unsigned int cHidden = nn->cHidden, cInput = nn->cInput;
    const unsigned int cBase = (cInput != 214) ? 200 : 0;
    unsigned char act[256 + 16];
    float scale[256 + 8] __attribute__((aligned(32)));
    float ar[MAXH] __attribute__((aligned(32)));
    unsigned int cActive = 0, i, j, h, k;

    /* the inputs that are not zero, lowest first, eight at a time; the first three inputs of a point count
     * as 1, and the fourth is passed over when the third is zero (as gnubg's net does) */
    for (i = 0; i < cInput; i += 8) {
        __m256 v;
        unsigned int m;
        uint64_t places;

        if (likely(i + 8 <= cInput))
            v = _mm256_loadu_ps(in + i);
        else {
            float last[8] __attribute__((aligned(32))) = { 0.0f };

            for (j = 0; i + j < cInput; j++)
                last[j] = in[i + j];
            v = _mm256_load_ps(last);
        }
        m = ~(unsigned int) _mm256_movemask_ps(_mm256_cmp_ps(v, _mm256_setzero_ps(), _CMP_EQ_OQ)) & 0xff;
        if (i < cBase) {
            m &= ~((~m & 0x44) << 1);
            v = _mm256_blendv_ps(v, _mm256_set1_ps(1.0f), _mm256_castsi256_ps(_mm256_setr_epi32(-1, -1, -1, 0, -1, -1, -1, 0)));
        }
        _mm256_store_ps(scale + i, v);
        places = bit_places[m] + i * 0x0101010101010101ULL;
        memcpy(act + cActive, &places, sizeof(places));
        cActive += (unsigned int) __builtin_popcount(m);
    }
    h = 0;
    while (cHidden - h >= 64) {
        hidden_block(nn, act, scale, cActive, h, 8, ar, fma);
        h += 64;
    }
    if (cHidden - h >= 32) {
        hidden_block(nn, act, scale, cActive, h, 4, ar, fma);
        h += 32;
    }
    if (cHidden - h >= 16) {
        hidden_block(nn, act, scale, cActive, h, 2, ar, fma);
        h += 16;
    }
    if (cHidden - h >= 8) {
        hidden_block(nn, act, scale, cActive, h, 1, ar, fma);
        h += 8;
    }
    {
        const __m256 s = _mm256_set1_ps(-nn->rBetaHidden);

        for (j = 0; j < cHidden; j += 8)
            _mm256_store_ps(ar + j, sigmoid_ps(_mm256_mul_ps(_mm256_load_ps(ar + j), s)));
    }
    {
        __m256 sum[5];

        for (k = 0; k < 5; k++)
            sum[k] = _mm256_setzero_ps();
        for (j = 0; j < cHidden; j += 8) {
            const __m256 v = _mm256_load_ps(ar + j);

            for (k = 0; k < 5; k++)
                sum[k] = fma ? _mm256_fmadd_ps(v, _mm256_load_ps(nn->ow + k * cHidden + j), sum[k])
                    : _mm256_add_ps(sum[k], _mm256_mul_ps(v, _mm256_load_ps(nn->ow + k * cHidden + j)));
        }
        for (k = 0; k < 5; k++) {
            float r[8] __attribute__((aligned(32)));
            __m256 t = _mm256_hadd_ps(sum[k], sum[k]);

            t = _mm256_hadd_ps(t, t);
            _mm256_store_ps(r, t);
            out[k] = sigmoid(-nn->rBetaOutput * (r[0] + r[4] + nn->ot[k]));
        }
    }
}

void
yg_net_batch(int n, const float *in, int count, float (*out)[5], int mode)
{
    const net *nn = &nets[n];
    int p;

    if (mode == YG_FMA)
        for (p = 0; p < count; p++)
            net_one(nn, in + (size_t) p * nn->cInput, out[p], 1);
    else
        for (p = 0; p < count; p++)
            net_one(nn, in + (size_t) p * nn->cInput, out[p], 0);
}

/* The dense product: every input times every weight, no skipping of zeros, fused multiply-add. What a
 * GPU's matrix multiply computes; here to time it on the CPU. Answers differ from gnubg's in the last bits. */
void
yg_net_dense(int n, const float *in, int count, float (*out)[5])
{
    const net *nn = &nets[n];
    const unsigned int cHidden = nn->cHidden, cInput = nn->cInput;
    int p;

    for (p = 0; p < count; p++) {
        const float *x = in + (size_t) p * cInput;
        float ar[MAXH] __attribute__((aligned(32)));
        unsigned int i, j, k;

        memcpy(ar, nn->ht, cHidden * sizeof(float));
        for (i = 0; i < cInput; i++) {
            const __m256 s = _mm256_broadcast_ss(x + i);
            const float *pw = nn->hw + (size_t) i * cHidden;

            for (j = 0; j < cHidden; j += 8)
                _mm256_store_ps(ar + j, _mm256_fmadd_ps(_mm256_load_ps(pw + j), s, _mm256_load_ps(ar + j)));
        }
        {
            const __m256 s = _mm256_set1_ps(-nn->rBetaHidden);

            for (j = 0; j < cHidden; j += 8)
                _mm256_store_ps(ar + j, sigmoid_ps(_mm256_mul_ps(_mm256_load_ps(ar + j), s)));
        }
        for (k = 0; k < 5; k++) {
            float r = nn->ot[k];

            for (j = 0; j < cHidden; j++)
                r += ar[j] * nn->ow[k * cHidden + j];
            out[p][k] = sigmoid(-nn->rBetaOutput * r);
        }
    }
}
