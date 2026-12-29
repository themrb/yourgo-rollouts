/* The GPU evaluator's CPU side: hands position keys to the two kernels of gpu/kernel.cu and takes the answers back.
 * Talks to the driver library (libcuda) directly; no CUDA toolkit is needed to build or run it.
 * A "slot" is one stream of work with its own buffers: a thread submits a batch to a slot and waits for it.
 * Derived from GNU Backgammon, GPL v3 or later. */
#include <dlfcn.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "yg.h"
#include "core.h"
#define likely(x) (x)
#include "gnubg/sigmoid.inc"

typedef unsigned long long dptr;
static int (*p_init)(unsigned), (*p_devget)(int *, int), (*p_retain)(void **, int), (*p_setcur)(void *), (*p_setflags)(int, unsigned);
static int (*p_modload)(void **, const void *), (*p_getfn)(void **, void *, const char *), (*p_getglob)(dptr *, size_t *, void *, const char *);
static int (*p_alloc)(dptr *, size_t), (*p_hostalloc)(void **, size_t, unsigned), (*p_h2d)(dptr, const void *, size_t);
static int (*p_h2da)(dptr, const void *, size_t, void *), (*p_d2ha)(void *, dptr, size_t, void *), (*p_d2h)(void *, dptr, size_t);
static int (*p_stream)(void **, unsigned), (*p_sync)(void *);
static int (*p_launch)(void *, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, void *, void **, void **);

#define CHUNK 65536             /* positions a launch: keeps each launch well under a millisecond or two */
#define RECSIZE 288
#define MAXSLOTS 16
typedef struct { void *st; dptr keys, rec, out, cls; uint32_t *hkeys; float (*hout)[5]; unsigned char *hcls; int cap, rcap; } slot;
static slot slots[MAXSLOTS];
static int nslots, dev;
static void *ctx, *f_encode, *f_net, *module;
static dptr d_hw, d_ow, d_th, d_e;
static const char *err = "";

const char *yg_gpu_error(void) { return err; }
#define DO(x) do { int r_ = (x); if (r_) { static char m_[160]; snprintf(m_, sizeof m_, "%s: CUDA error %d", #x, r_); err = m_; return -1; } } while (0)

extern void yg_tables(const int **esc, const int **esc1, const int **enter);

int
yg_gpu_init(const char *cubin, int want_slots, int cap)
{
    void *h = dlopen("libcuda.so.1", RTLD_NOW), *mod;
    static char img[1 << 22];
    FILE *f = fopen(cubin, "rb");
    const int *t0, *t1, *t2;
    size_t n;
    dptr g;
    int i, k;
    float beta[3][2];
    static float hw[3][250][128], ow[3][5][128], th[3][136];

    if (!h || !f) { err = h ? "no kernel file" : "no libcuda"; return -1; }
    n = fread(img, 1, sizeof img, f);
    fclose(f);
    if (!n || n == sizeof img) { err = "kernel file size"; return -1; }
#define SYM(p, s) do { *(void **) &p = dlsym(h, s); if (!p) { err = s; return -1; } } while (0)
    SYM(p_init, "cuInit"); SYM(p_devget, "cuDeviceGet"); SYM(p_retain, "cuDevicePrimaryCtxRetain"); SYM(p_setcur, "cuCtxSetCurrent");
    SYM(p_setflags, "cuDevicePrimaryCtxSetFlags_v2");
    SYM(p_modload, "cuModuleLoadData"); SYM(p_getfn, "cuModuleGetFunction"); SYM(p_getglob, "cuModuleGetGlobal_v2");
    SYM(p_alloc, "cuMemAlloc_v2"); SYM(p_hostalloc, "cuMemHostAlloc"); SYM(p_h2d, "cuMemcpyHtoD_v2"); SYM(p_d2h, "cuMemcpyDtoH_v2");
    SYM(p_h2da, "cuMemcpyHtoDAsync_v2"); SYM(p_d2ha, "cuMemcpyDtoHAsync_v2"); SYM(p_stream, "cuStreamCreate"); SYM(p_sync, "cuStreamSynchronize");
    SYM(p_launch, "cuLaunchKernel");
    DO(p_init(0));
    DO(p_devget(&dev, 0));
    if (getenv("YG_GPU_BLOCK"))
        DO(p_setflags(dev, 4)); /* a waiting thread sleeps instead of spinning */
    DO(p_retain(&ctx, dev));
    DO(p_setcur(ctx));
    DO(p_modload(&mod, img));
    module = mod;
    DO(p_getfn(&f_encode, mod, "encode"));
    DO(p_getfn(&f_net, mod, "net"));
    for (i = 0; i < 3; i++) {
        const float *w, *o, *a, *b;
        int cin, chid;

        yg_net_shape(i, &cin, &chid);
        if (chid != 128 || cin > 250) { err = "net shape"; return -1; }
        yg_net_weights(i, &w, &o, &a, &b, &beta[i][0], &beta[i][1]);
        memcpy(hw[i], w, (size_t) cin * 128 * 4);
        memcpy(ow[i], o, sizeof ow[i]);
        memcpy(th[i], a, 128 * 4);
        for (k = 0; k < 5; k++)
            th[i][128 + k] = b[k];
    }
    DO(p_alloc(&d_hw, sizeof hw)); DO(p_h2d(d_hw, hw, sizeof hw));
    DO(p_alloc(&d_ow, sizeof ow)); DO(p_h2d(d_ow, ow, sizeof ow));
    DO(p_alloc(&d_th, sizeof th)); DO(p_h2d(d_th, th, sizeof th));
    DO(p_alloc(&d_e, sizeof e)); DO(p_h2d(d_e, e, sizeof e));
    DO(p_getglob(&g, &n, mod, "c_beta")); DO(p_h2d(g, beta, sizeof beta));
    yg_tables(&t0, &t1, &t2);
    DO(p_getglob(&g, &n, mod, "anEscapes")); DO(p_h2d(g, t0, n));
    DO(p_getglob(&g, &n, mod, "anEscapes1")); DO(p_h2d(g, t1, n));
    DO(p_getglob(&g, &n, mod, "aanEnterLoss")); DO(p_h2d(g, t2, n));
    for (i = 0; i < want_slots && i < MAXSLOTS; i++) {
        slot *s = &slots[i];

        s->cap = cap;
        s->rcap = cap < CHUNK ? cap : CHUNK;
        DO(p_stream(&s->st, 0));
        DO(p_alloc(&s->keys, (size_t) cap * 28)); DO(p_alloc(&s->out, (size_t) cap * 20)); DO(p_alloc(&s->cls, (size_t) cap));
        DO(p_alloc(&s->rec, (size_t) s->rcap * RECSIZE));
        DO(p_hostalloc((void **) &s->hkeys, (size_t) cap * 28, 0)); DO(p_hostalloc((void **) &s->hout, (size_t) cap * 20, 0));
        DO(p_hostalloc((void **) &s->hcls, (size_t) cap, 0));
    }
    nslots = i;
    return 0;
}

uint32_t *yg_gpu_keys(int s) { return slots[s].hkeys; }
float *yg_gpu_out(int s) { return &slots[s].hout[0][0]; }
unsigned char *yg_gpu_cls(int s) { return slots[s].hcls; }

int
yg_gpu_run(int si, int n)       /* the kernels alone, on keys already on the card */
{
    slot *s = &slots[si];
    int o;

    for (o = 0; o < n; o += s->rcap) {
        int m = n - o < s->rcap ? n - o : s->rcap;
        dptr k = s->keys + (dptr) o * 28, r = s->rec, out = s->out + (dptr) o * 20, c = s->cls + (dptr) o;
        void *a1[] = { &k, &r, &m };
        void *a2[] = { &r, &d_hw, &d_ow, &d_th, &d_e, &out, &c, &m };

        DO(p_launch(f_encode, (unsigned) (m + 127) / 128, 1, 1, 128, 1, 1, 0, s->st, a1, NULL));
        DO(p_launch(f_net, (unsigned) (m + 7) / 8, 1, 1, 256, 1, 1, 0, s->st, a2, NULL));
    }
    return 0;
}

int
yg_gpu_attach(void)             /* each thread that calls the functions below, once */
{
    DO(p_setcur(ctx));
    return 0;
}

int
yg_gpu_submit(int si, int n)    /* keys already in yg_gpu_keys(si) */
{
    slot *s = &slots[si];

    DO(p_h2da(s->keys, s->hkeys, (size_t) n * 28, s->st));
    if (yg_gpu_run(si, n))
        return -1;
    DO(p_d2ha(s->hout, s->out, (size_t) n * 20, s->st));
    DO(p_d2ha(s->hcls, s->cls, (size_t) n, s->st));
    return 0;
}

int
yg_gpu_wait(int si)
{
    DO(p_sync(slots[si].st));
    return 0;
}

int
yg_gpu_records(int si, int n, void *dst)        /* for the proof: what encode wrote (n at most one launch) */
{
    DO(p_d2h(dst, slots[si].rec, (size_t) n * RECSIZE));
    return 0;
}

void
yg_pack(const yg_board * b, int n, uint32_t * key)
{
    int c, i, j;

    for (c = 0; c < n; c++, key += 7) {
        for (i = 0, j = 0; i < 3; i++, j += 8) {
            const unsigned int *p = b[c][1] + j, *q = b[c][0] + j;

            key[i] = p[0] | p[1] << 4 | p[2] << 8 | p[3] << 12 | p[4] << 16 | p[5] << 20 | p[6] << 24 | p[7] << 28;
            key[i + 3] = q[0] | q[1] << 4 | q[2] << 8 | q[3] << 12 | q[4] << 16 | q[5] << 20 | q[6] << 24 | q[7] << 28;
        }
        key[6] = b[c][0][24] | b[c][1][24] << 4;
    }
}

/* the part of an evaluation that stays on the CPU: the bearoff databases and finished games, a race's corrections */
void
yg_gpu_finish(const yg_board * b, int n, const unsigned char *cls, float (*out)[5])
{
    int i;

    for (i = 0; i < n; i++)
        if (cls[i] < YG_RACE)
            yg_eval_db(b[i], cls[i], out[i]);
        else if (cls[i] == YG_RACE)
            yg_post(b[i], YG_RACE, out[i]);
}

/* one thread's whole evaluation through its own slot */
int
yg_gpu_eval(int si, const yg_board * b, int n, float (*out)[5])
{
    slot *s = &slots[si];
    int o;

    for (o = 0; o < n; o += s->cap) {
        int m = n - o < s->cap ? n - o : s->cap;

        yg_pack(b + o, m, s->hkeys);
        if (yg_gpu_submit(si, m) || yg_gpu_wait(si))
            return -1;
        memcpy(out + o, s->hout, (size_t) m * 20);
        yg_gpu_finish(b + o, m, s->hcls, out + o);
    }
    return 0;
}

/* YG_GPU as an evaluation mode: each calling thread takes the next slot for itself */
void
yg_gpu_eval_auto(const yg_board * b, int n, float (*out)[5])
{
    static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
    static int taken[MAXSLOTS];
    int i = -1;

    pthread_mutex_lock(&mu);
    for (i = 0; i < nslots && taken[i]; i++);
    if (i < nslots)
        taken[i] = 1;
    pthread_mutex_unlock(&mu);
    if (i >= nslots || yg_gpu_attach() || yg_gpu_eval(i, b, n, out)) {
        fprintf(stderr, "GPU evaluation failed: %s\n", i >= nslots ? "more threads than slots" : err);
        abort();                /* never fall back to the CPU in silence */
    }
    pthread_mutex_lock(&mu);
    taken[i] = 0;
    pthread_mutex_unlock(&mu);
}

#include "gpu_search.inc"
#include "gpu_roll.inc"
