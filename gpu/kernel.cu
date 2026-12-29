/* gnubg's 0-ply evaluation of race, crashed and contact positions on the GPU: the hand-built inputs and the net, with
 * gnubg's additions in gnubg's order (compile with -fmad=false), so the answers are the reference build's bit for bit.
 * gpu/build_kernel.py puts gnubg's own CalculateHalfInputs() (src/gnubg/halfinputs.inc) in at the marked line.
 * Two kernels, run one after the other:
 *   encode: one GPU thread a position: classify, make the inputs; writes the list of inputs that are not zero;
 *   net:    32 GPU threads (one "warp") a position, four middle nodes each, so a row of weights is one read.
 * Derived from GNU Backgammon, GPL v3 or later. */
typedef unsigned char u8;
typedef unsigned short u16;
typedef unsigned int u32;

enum { C_OVER = 0, C_BEAROFF2 = 4, C_BEAROFF1 = 6, C_RACE = 8, C_CRASHED = 9, C_CONTACT = 10 };
#define MAXACT 42
struct rec {                    /* 256 bytes of it used for contact, aligned for whole-word copies */
    u8 cls, nact, off0, off1;   /* off0, off1: that side has borne a chequer off */
    u16 act[MAXACT];            /* input number in the low byte, twice its value in the high byte (255: see h[]) */
    float h[50];                /* contact, crashed: inputs 200..249; race: the two crossover inputs */
};

#define LIKELY(x) (x)
#define g_assert(x)
/*@HALFINPUTS@*/

__device__ __forceinline__ int
add_points(const u8 *b, int npoints, int base, u16 *act, int n)
{
    for (int i = 0; i < npoints; i++) {
        const int nc = b[i];

        if (!nc)
            continue;
        act[n++] = (u16) ((base + 4 * i + (nc < 3 ? nc - 1 : 2)) | (2 << 8));
        if (nc > 3)
            act[n++] = (u16) ((base + 4 * i + 3) | ((nc - 3) << 8));
    }
    return n;
}

__device__ __forceinline__ int
add_bar(int nc, int base, u16 *act, int n)
{
    for (int k = 0; k < 3 && k < nc; k++)
        act[n++] = (u16) ((base + k) | (2 << 8));
    if (nc > 3)
        act[n++] = (u16) ((base + 3) | ((nc - 3) << 8));
    return n;
}

__device__ __forceinline__ void
men_off_crashed(int menOff, float *f)
{
    f[0] = menOff <= 5 ? (float) menOff OVER(5.0f) : 1.0f;
    f[1] = menOff <= 5 ? 0.0f : menOff <= 10 ? (float) (menOff - 5) OVER(5.0f) : 1.0f;
    f[2] = menOff <= 10 ? 0.0f : ((float) menOff - 10) OVER(5.0f);
}

__device__ __forceinline__ void
men_off_contact(int menOff, float *f)
{
    f[0] = menOff <= 2 ? (float) menOff OVER(3.0f) : 1.0f;
    f[1] = menOff <= 2 ? 0.0f : menOff <= 5 ? (float) (menOff - 3) OVER(3.0f) : 1.0f;
    f[2] = menOff <= 5 ? 0.0f : (float) (menOff - 6) OVER(3.0f);
}

__device__ __forceinline__ bool
crashed(const u8 *b, int tot)
{
    const int N = 6;

    if (tot <= N)
        return true;
    if (b[0] > 1)
        return tot <= N + b[0] || (1 + tot - (b[0] + b[1]) <= N && b[1] > 1);
    /* gnubg's own arithmetic here is unsigned: N + (b[1] - 1) */
    return (u32) tot <= (u32) N + ((u32) b[1] - 1u);
}

extern "C" __global__ void
encode(const u32 *keys, rec *out, int n)
{
    const int p = blockIdx.x * blockDim.x + threadIdx.x;

    if (p >= n)
        return;
    u8 b[2][25];
    u32 any[2] = { 0, 0 };
    int tot[2] = { 0, 0 };

    for (int w = 0; w < 3; w++) {
        u32 x1 = keys[7 * p + w], x0 = keys[7 * p + 3 + w];

        for (int s = 0; s < 8; s++, x1 >>= 4, x0 >>= 4) {
            const int i = 8 * w + s, c1 = x1 & 15, c0 = x0 & 15;

            b[1][i] = (u8) c1;
            b[0][i] = (u8) c0;
            any[1] |= (u32) (c1 != 0) << i;
            any[0] |= (u32) (c0 != 0) << i;
            tot[1] += c1;
            tot[0] += c0;
        }
    }
    {
        const u32 x = keys[7 * p + 6];

        b[0][24] = (u8) (x & 15);
        b[1][24] = (u8) ((x >> 4) & 15);
        for (int j = 0; j < 2; j++) {
            any[j] |= (u32) (b[j][24] != 0) << 24;
            tot[j] += b[j][24];
        }
    }
    rec *r = out + p;
    int cls;

    if (!any[0] || !any[1])
        cls = C_OVER;
    else {
        const int b0 = 31 - __clz(any[0]), b1 = 31 - __clz(any[1]);

        if (b0 + b1 > 22)
            cls = crashed(b[0], tot[0]) || crashed(b[1], tot[1]) ? C_CRASHED : C_CONTACT;
        else if (b0 < 6 && b1 < 6)
            cls = tot[0] <= 6 && tot[1] <= 6 ? C_BEAROFF2 : C_BEAROFF1;
        else
            cls = C_RACE;
    }
    r->cls = (u8) cls;
    r->off0 = tot[0] < 15;
    r->off1 = tot[1] < 15;
    r->nact = 0;
    if (cls < C_RACE)
        return;
    int na = 0;

    if (cls == C_RACE) {
        for (int j = 0; j < 2; j++) {
            const int base = 107 * j, menOff = 15 - tot[j];
            int cross = 0;

            na = add_points(b[j], 23, base, r->act, na);
            if (menOff > 0)
                r->act[na++] = (u16) ((base + 92 + menOff - 1) | (2 << 8));
            for (int k = 1; k < 4; k++)
                for (int i = 6 * k; i < 6 * k + 6; i++)
                    cross += b[j][i] * k;
            r->h[j] = (float) cross OVER(10.0f);
            if (cross)
                r->act[na++] = (u16) ((base + 106) | (255 << 8));
        }
    } else {
        for (int j = 0; j < 2; j++) {
            na = add_points(b[j], 24, 100 * j, r->act, na);
            na = add_bar(b[j][24], 100 * j + 96, r->act, na);
        }
        for (int j = 0; j < 2; j++) {
            float f[25];

            if (cls == C_CONTACT)
                men_off_contact(15 - tot[j], f);        /* gnubg's contact net has the sides the other way round here */
            else
                men_off_crashed(15 - tot[1 - j], f);
            CalculateHalfInputs(b[1 - j], b[j], f);
            for (int k = 0; k < 25; k++)
                r->h[25 * j + k] = f[k];
        }
    }
    r->nact = (u8) na;
}

#define WARPS 8                 /* positions a block */
extern "C" { __constant__ float c_beta[3][2]; }        /* by net (race, crashed, contact): middle, output */

__device__ __forceinline__ float
node_sigmoid(float x, const float *e)
{
#ifdef PLAIN_SIGMOID
    return 1.0f / (1.0f + expf(x));
#else
    float x1 = fminf(fabsf(x), 10.0f) * 10.0f;
    const int i = (int) x1;
    float c;

    x1 = x1 - (float) i;
    x1 = x1 + 10.0f;
    x1 = x1 * e[i];
    x1 = x1 + 1.0f;
    c = 1.0f / x1;
    return x < 0.0f ? 1.0f - c : c;
#endif
}

__device__ __forceinline__ float
out_sigmoid(float xin, const float *e)
{
#ifdef PLAIN_SIGMOID
    return 1.0f / (1.0f + expf(xin));
#else
    if (xin >= 0.0f) {
        if (xin < 10.0f) {
            const float x1 = 10.0f * xin;
            const int i = (int) x1;

            return 1.0f / (1.0f + e[i] * ((float) (10 - i) + x1));
        }
        return 1.0f / 19931.370438230298f;
    }
    if (xin > -10.0f) {
        const float x1 = -10.0f * xin;
        const int i = (int) x1;

        return 1.0f - 1.0f / (1 + e[i] * ((float) (10 - i) + x1));
    }
    return 19930.370438230298f / 19931.370438230298f;
#endif
}

/* hw: middle weights [net][250][128]; ow: output weights [net][5][128]; th: thresholds [net][128 middle, 8 output] */
extern "C" __global__ void
net(const rec *recs, const float4 *hw, const float *ow, const float *th, const float *etab, float *out, u8 *ocls, int n)
{
    __shared__ float sh[WARPS][128];
    __shared__ float e[104];
    const int lane = threadIdx.x & 31, wp = threadIdx.x >> 5;
    const int p = blockIdx.x * WARPS + wp;

    if (threadIdx.x < 101)
        e[threadIdx.x] = etab[threadIdx.x];
    __syncthreads();
    if (p >= n)
        return;
    const rec *r = recs + p;
    const int cls = r->cls;

    if (lane == 0)
        ocls[p] = (u8) cls;
    if (cls < C_RACE)
        return;
    const int nn = cls - C_RACE;
    const float4 *w = hw + nn * 250 * 32 + lane;
    float4 a = ((const float4 *) (th + nn * 136))[lane];
    const int na = r->nact;

    for (int i = 0; i < na; i++) {
        const u32 c = r->act[i], idx = c & 255, v = c >> 8;
        const float4 q = w[idx * 32];

        if (v == 2) {
            a.x += q.x; a.y += q.y; a.z += q.z; a.w += q.w;
        } else {
            const float s = v == 255 ? r->h[idx > 107] : 0.5f * (float) v;

            a.x += q.x * s; a.y += q.y * s; a.z += q.z * s; a.w += q.w * s;
        }
    }
    if (nn)
        for (int i = 0; i < 50; i++) {
            const float s = r->h[i];

            if (s != 0.0f) {
                const float4 q = w[(200 + i) * 32];

                a.x += q.x * s; a.y += q.y * s; a.z += q.z * s; a.w += q.w * s;
            }
        }
    {
        const float s = -c_beta[nn][0];
        float *h = sh[wp] + 4 * lane;

        h[0] = node_sigmoid(a.x * s, e);
        h[1] = node_sigmoid(a.y * s, e);
        h[2] = node_sigmoid(a.z * s, e);
        h[3] = node_sigmoid(a.w * s, e);
    }
    __syncwarp();
    {
        /* each output is eight running sums (nodes r, r + 8, r + 16 ...), as gnubg's AVX code keeps them */
        const float *o = ow + nn * 5 * 128;
        const int rr = lane & 7, k = lane >> 3;
        float s1 = 0.0f, s2 = 0.0f;

        for (int j = 0; j < 128; j += 8) {
            const float x = sh[wp][rr + j];

            s1 += x * o[k * 128 + rr + j];
            if (k == 0)
                s2 += x * o[4 * 128 + rr + j];
        }
        __syncwarp();
        sh[wp][lane] = s1;
        if (k == 0)
            sh[wp][32 + lane] = s2;
        __syncwarp();
        if (lane < 5) {
            const float *q = sh[wp] + 8 * lane;
            const float t = ((q[0] + q[1]) + (q[2] + q[3])) + ((q[4] + q[5]) + (q[6] + q[7])) + th[nn * 136 + 128 + lane];
            const float v = out_sigmoid(-c_beta[nn][1] * t, e);

            sh[wp][64 + lane] = v;
        }
        __syncwarp();
    }
    if (lane == 0) {
        float v[5];

        for (int k = 0; k < 5; k++)
            v[k] = sh[wp][64 + k];
        if (nn) {
            /* gnubg's SanityCheck() where there is contact; a race's corrections are left to the CPU */
            float lose;

            if (r->off0)
                v[1] = v[2] = 0.0f;
            if (r->off1)
                v[3] = v[4] = 0.0f;
            if (v[1] > v[0])
                v[1] = v[0];
            lose = 1.0f - v[0];
            if (v[3] > lose)
                v[3] = lose;
            if (v[2] > v[1])
                v[2] = v[1];
            if (v[4] > v[3])
                v[4] = v[3];
            for (int k = 1; k < 5; k++)
                if (v[k] < 1 / 10000.0f)
                    v[k] = 0.0f;
        }
        for (int k = 0; k < 5; k++)
            out[5 * p + k] = v[k];
    }
}
