/* The batch evaluator: a list of positions is classified, the positions of each net class are encoded
 * into one block of inputs and run through that class's net as one batch, the database classes are
 * looked up, and gnubg's corrections (race backgammons, sanity check) are applied.
 * Derived from GNU Backgammon, GPL v3 or later. */
#include <pthread.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "yg.h"
#include "core.h"

#define CHUNK 512

static double
now(void)
{
    struct timespec ts;

    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

static void
eval_chunk(const yg_board * b, int n, float (*out)[5], int mode, yg_times * t)
{
    static __thread float *in[3];
    int idx[3][CHUNK], cnt[3] = { 0, 0, 0 };
    float res[CHUNK][5];
    int i, c;
    double t0 = t ? now() : 0, t1, t2;

    if (!in[0])
        for (c = 0; c < 3; c++)
            if (posix_memalign((void **) &in[c], 64, CHUNK * 256 * sizeof(float)))
                abort();
    for (i = 0; i < n; i++) {
        int pc = yg_classify(b[i]);

        if (pc >= YG_RACE) {
            c = pc - YG_RACE;
            yg_inputs_class(b[i], pc, in[c] + (size_t) cnt[c] * (c ? 250 : 214));
            idx[c][cnt[c]++] = i;
        } else {
            yg_eval_db(b[i], pc, out[i]);
            if (t)
                t->n_db++;
        }
    }
    t1 = t ? now() : 0;
    for (c = 0; c < 3; c++)
        if (cnt[c]) {
            yg_net_batch(c, in[c], cnt[c], res, mode);
            for (i = 0; i < cnt[c]; i++)
                memcpy(out[idx[c][i]], res[i], sizeof res[i]);
        }
    t2 = t ? now() : 0;
    for (c = 0; c < 3; c++)
        for (i = 0; i < cnt[c]; i++)
            yg_post(b[idx[c][i]], YG_RACE + c, out[idx[c][i]]);
    if (t) {
        t->encode += t1 - t0;
        t->net += t2 - t1;
        t->post += now() - t2;
        t->n_net += cnt[0] + cnt[1] + cnt[2];
    }
}

void
yg_eval_timed(const yg_board * b, int n, float (*out)[5], int mode, yg_times * t)
{
    int i;

    for (i = 0; i < n; i += CHUNK)
        eval_chunk(b + i, n - i < CHUNK ? n - i : CHUNK, out + i, mode, t);
}

void
yg_eval(const yg_board * b, int n, float (*out)[5], int mode)
{
    if (mode == YG_GPU)
        yg_gpu_eval_auto(b, n, out);
    else
        yg_eval_timed(b, n, out, mode, NULL);
}

void
yg_encode_only(const yg_board * b, int n, float *in, int *cls)
{
    int i;

    for (i = 0; i < n; i++) {
        cls[i] = yg_classify(b[i]);
        if (cls[i] >= YG_RACE)
            yg_inputs_class(b[i], cls[i], in + (size_t) i * 250);
    }
}

typedef struct { const yg_board *b; int n; float (*out)[5]; int mode; } job;

static void *
worker(void *p)
{
    job *j = p;

    yg_eval(j->b, j->n, j->out, j->mode);
    return NULL;
}

void
yg_eval_mt(const yg_board * b, int n, float (*out)[5], int mode, int threads)
{
    pthread_t th[64];
    job jobs[64];
    int i, per;

    if (threads > 64)
        threads = 64;
    if (threads < 1)
        threads = 1;
    per = (n + threads - 1) / threads;
    for (i = 0; i < threads; i++) {
        int lo = i * per, hi = lo + per > n ? n : lo + per;

        jobs[i] = (job) { b + lo, hi > lo ? hi - lo : 0, out + lo, mode };
        pthread_create(&th[i], NULL, worker, &jobs[i]);
    }
    for (i = 0; i < threads; i++)
        pthread_join(th[i], NULL);
}
