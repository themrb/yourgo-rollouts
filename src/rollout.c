/* A cubeless 0-ply rollout that advances many trials in lock-step: each step generates the plays of every
 * active trial (of all 21 rolls when variance reduction is on), evaluates all the resulting positions as
 * one batch, then picks each trial's play and moves it on. Each thread owns a share of the trials and
 * batches within it, so threads never wait for one another.
 *
 * The estimator is gnubg's (rollout.c, BasicCubefulRollout, cubeless case): the play with the best 0-ply
 * cubeless equity; truncation after n plays with the 0-ply evaluation; truncation at the bearoff
 * databases; variance reduction by adding, each play, the mean over the 21 rolls of the evaluation after
 * the roll's best play minus the evaluation after the roll that came; the first rolls drawn from shuffled
 * lists so that they are spread evenly over the trials (gnubg's "quasi-random dice"; same scheme, our own
 * shuffles and generator, so trial by trial the dice are not gnubg's).
 * Derived from GNU Backgammon, GPL v3 or later. */
#include <math.h>
#include <pthread.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "yg.h"
#include "core.h"

#define QRLEN 128      /* as gnubg: the plays whose rolls come from the shuffled lists */
#define MAXMOVES 4096

typedef struct {
    yg_board b;                 /* side on roll in b[1] */
    float last[6];              /* 0-ply evaluation of b for the side on roll; [5] the cubeless equity */
    float vr[6];
    uint64_t s[2];
    int turn, done, game;
} trial;

typedef struct {
    const yg_board *root;
    const yg_rollout_opts *o;
    const unsigned char (*perm)[QRLEN][36];
    int lo, hi;
    double sum[6], sum2[6];
    long evals, fresh, moves, plays, finished;
} tjob;

static inline uint64_t
splitmix(uint64_t * x)
{
    uint64_t z = (*x += 0x9e3779b97f4a7c15ULL);

    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static inline uint64_t
xoro(uint64_t s[2])
{
    uint64_t s0 = s[0], s1 = s[1], r = s0 + s1;

    s1 ^= s0;
    s[0] = ((s0 << 55) | (s0 >> 9)) ^ s1 ^ (s1 << 14);
    s[1] = (s1 << 36) | (s1 >> 28);
    return r;
}

static inline float
equity(const float a[5])
{
    /* gnubg's UtilityME() for money play, in its order */
    return a[0] * 2.0f - 1.0f + (a[1] - a[3]) + (a[2] - a[4]);
}

static inline void
invert(float a[6])
{
    float r;

    a[0] = 1.0f - a[0];
    r = a[1]; a[1] = a[3]; a[3] = r;
    r = a[2]; a[2] = a[4]; a[4] = r;
    a[5] = -a[5];
}

static inline void
swapped(yg_board dst, const yg_board src)
{
    memcpy(dst[0], src[1], sizeof(dst[0]));
    memcpy(dst[1], src[0], sizeof(dst[1]));
}

/* A thread's table of positions it has evaluated: the first two plays of a rollout reach the same
 * positions in many trials (every trial starts from one position, and the first rolls are dealt from a list
 * of 36), so their candidates need evaluating once. Exact: an entry answers only for its own position. */
#define CACHE_BITS 15
typedef struct { uint32_t key[7]; uint32_t used; float out[5]; } centry;   /* used 2: asked for in this step, out[0] holds where */

static inline void
board_key(const yg_board b, uint32_t key[7])
{
    int i, j;

    for (i = 0, j = 0; i < 3; i++, j += 8) {
        key[i] = b[1][j] + (b[1][j + 1] << 4) + (b[1][j + 2] << 8) + (b[1][j + 3] << 12)
            + (b[1][j + 4] << 16) + (b[1][j + 5] << 20) + (b[1][j + 6] << 24) + (b[1][j + 7] << 28);
        key[i + 3] = b[0][j] + (b[0][j + 1] << 4) + (b[0][j + 2] << 8) + (b[0][j + 3] << 12)
            + (b[0][j + 4] << 16) + (b[0][j + 5] << 20) + (b[0][j + 6] << 24) + (b[0][j + 7] << 28);
    }
    key[6] = b[0][24] + (b[1][24] << 4);
}

static inline uint32_t
key_hash(const uint32_t key[7])
{
    uint64_t h = 0x9e3779b97f4a7c15ULL;
    int i;

    for (i = 0; i < 7; i++) {
        h ^= key[i];
        h *= 0xff51afd7ed558ccdULL;
        h ^= h >> 29;
    }
    return (uint32_t) (h >> 20) & ((1u << CACHE_BITS) - 1);
}

static void
finish(tjob * j, trial * t, const float val_root[6])
{
    int k;

    for (k = 0; k < 6; k++) {
        double v = (double) (val_root[k] + t->vr[k]);

        j->sum[k] += v;
        j->sum2[k] += v * v;
    }
    t->done = 1;
    j->finished += 1;
}

static void *
run(void *p)
{
    tjob *j = p;
    const yg_rollout_opts *o = j->o;
    const int nb = o->batch > 0 ? o->batch : 16, vr = o->varredn;
    const int nrolls = vr ? 21 : 1;
    trial *tr = calloc((size_t) nb, sizeof(trial));
    size_t cap = (size_t) nb * nrolls * 64 + MAXMOVES, nc;
    yg_board *cand = malloc(cap * sizeof(yg_board));
    float (*ev)[5] = malloc(cap * sizeof(*ev));
    int (*first)[22] = malloc((size_t) nb * sizeof(*first));    /* candidates of roll r: first[r] .. first[r+1] */
    int (*dice) = malloc((size_t) nb * sizeof(int));
    yg_board *mv = malloc(MAXMOVES * sizeof(yg_board));
    centry *cache = o->nocache ? NULL : calloc((size_t) 1 << CACHE_BITS, sizeof(centry));
    yg_board *miss = malloc(cap * sizeof(yg_board));
    float (*mev)[5] = malloc(cap * sizeof(*mev));
    int *midx = malloc(cap * sizeof(int));
    uint32_t *mslot = malloc(cap * sizeof(uint32_t));
    int *aidx = malloc(cap * sizeof(int)), *asrc = malloc(cap * sizeof(int));
    int next = j->lo, active = 0, i, k;
    float rootev[1][5];

    yg_eval(j->root, 1, rootev, o->mode);
    for (;;) {
        /* fill the empty places with new trials */
        for (i = 0; i < nb; i++)
            if ((tr[i].done || !tr[i].game) && next < j->hi) {
                uint64_t x = o->seed * 0x9e3779b97f4a7c15ULL + (uint64_t) next;

                memset(&tr[i], 0, sizeof(trial));
                memcpy(tr[i].b, *j->root, sizeof(yg_board));
                memcpy(tr[i].last, rootev[0], sizeof(rootev[0]));
                tr[i].last[5] = equity(rootev[0]);
                tr[i].s[0] = splitmix(&x);
                tr[i].s[1] = splitmix(&x);
                tr[i].game = ++next;        /* 1-based, so 0 means "never used" */
            }
        /* stop the trials that end before a roll; generate the plays of the rest */
        nc = 0;
        active = 0;
        for (i = 0; i < nb; i++) {
            trial *t = &tr[i];
            int pc, r, d0, d1;

            if (t->done || !t->game)
                continue;
            pc = yg_classify(t->b);
            if ((o->bearoff_trunc && pc <= 7) || (o->truncate && t->turn >= o->truncate)) {
                float v[6];

                memcpy(v, t->last, sizeof v);
                if (t->turn & 1)
                    invert(v);
                finish(j, t, v);
                continue;
            }
            active++;
            /* the roll: from the shuffled lists for the first plays, then the generator */
            if (t->turn < QRLEN) {
                unsigned int jj = 0, kk = 1, g = (unsigned int) (t->game - 1);
                int ii;

                for (ii = 0; ii < 6 && ii <= t->turn; ii++, kk *= 36)
                    jj = j->perm[ii][t->turn][(g / kk + jj) % 36];
                d0 = (int) (jj / 6) + 1;
                d1 = (int) (jj % 6) + 1;
            } else {
                uint64_t x;

                do
                    x = xoro(t->s) >> 32;
                while (x >= 4294967268u);       /* 36 * 119304647, so that x % 36 is even */
                d0 = (int) (x % 36) / 6 + 1;
                d1 = (int) (x % 36) % 6 + 1;
            }
            if (d0 < d1) {
                int s = d0;

                d0 = d1;
                d1 = s;
            }
            dice[i] = d0 * (d0 - 1) / 2 + d1 - 1;       /* 0..20: 11, 21, 22, 31, ... 66 */
            for (r = 0; r < nrolls; r++) {
                int a, bb, n, m;

                if (vr) {
                    for (a = 1; a * (a + 1) / 2 <= r; a++);
                    bb = r - a * (a - 1) / 2 + 1;
                } else {
                    a = d0;
                    bb = d1;
                }
                if (nc + MAXMOVES > cap) {
                    cap *= 2;
                    cand = realloc(cand, cap * sizeof(yg_board));
                    ev = realloc(ev, cap * sizeof(*ev));
                    miss = realloc(miss, cap * sizeof(yg_board));
                    mev = realloc(mev, cap * sizeof(*mev));
                    midx = realloc(midx, cap * sizeof(int));
                    mslot = realloc(mslot, cap * sizeof(uint32_t));
                    aidx = realloc(aidx, cap * sizeof(int));
                    asrc = realloc(asrc, cap * sizeof(int));
                }
                first[i][r] = (int) nc;
                n = yg_moves(t->b, a, bb, mv, MAXMOVES);
                j->moves += n;
                if (n == 0)
                    swapped(cand[nc++], t->b);
                for (m = 0; m < n; m++)
                    swapped(cand[nc++], mv[m]);
            }
            first[i][nrolls] = (int) nc;
        }
        if (!active) {
            if (next >= j->hi)
                break;
            continue;
        }
        /* one batch for every candidate of every active trial that this thread has not evaluated lately */
        j->evals += (long) nc;
        if (!cache) {
            yg_eval(cand, (int) nc, ev, o->mode);
            j->fresh += (long) nc;
        } else {
            size_t c, nm = 0, na = 0;

            for (c = 0; c < nc; c++) {
                uint32_t key[7], h;
                centry *e;

                board_key((const unsigned int (*)[25]) cand[c], key);
                h = key_hash(key);
                e = &cache[h];
                if (e->used == 1 && !memcmp(e->key, key, sizeof key))
                    memcpy(ev[c], e->out, sizeof(e->out));
                else if (e->used == 2 && !memcmp(e->key, key, sizeof key)) {
                    /* the same position earlier in this batch: take its answer when it comes */
                    aidx[na] = (int) c;
                    memcpy(&asrc[na++], e->out, sizeof(int));
                } else {
                    int at = (int) nm;

                    memcpy(miss[nm], cand[c], sizeof(yg_board));
                    midx[nm] = (int) c;
                    mslot[nm++] = h;
                    memcpy(e->key, key, sizeof key);
                    e->used = 2;
                    memcpy(e->out, &at, sizeof(int));
                }
            }
            yg_eval(miss, (int) nm, mev, o->mode);
            j->fresh += (long) nm;
            for (c = 0; c < nm; c++) {
                centry *e = &cache[mslot[c]];

                memcpy(ev[midx[c]], mev[c], sizeof(mev[c]));
                /* the entry may have gone to another position meanwhile: write this one's own key again */
                board_key((const unsigned int (*)[25]) miss[c], e->key);
                memcpy(e->out, mev[c], sizeof(mev[c]));
                e->used = 1;
            }
            for (c = 0; c < na; c++)
                memcpy(ev[aidx[c]], mev[asrc[c]], sizeof(mev[0]));
        }
        for (i = 0; i < nb; i++) {
            trial *t = &tr[i];
            float mean[6] = { 0, 0, 0, 0, 0, 0 }, got[6] = { 0, 0, 0, 0, 0, 0 };
            int r, c, best = -1, rolled = vr ? dice[i] : 0;

            if (t->done || !t->game)
                continue;
            for (r = 0; r < nrolls; r++) {
                float bs = -99999.9f, v[6];
                int bi = first[i][r];

                for (c = first[i][r]; c < first[i][r + 1]; c++) {
                    /* the mover's equity is minus the other side's */
                    float s = -equity(ev[c]);

                    if (s > bs) {
                        bs = s;
                        bi = c;
                    }
                }
                memcpy(v, ev[bi], sizeof(ev[bi]));
                v[5] = equity(ev[bi]);
                if (r == rolled) {
                    best = bi;
                    memcpy(t->last, v, sizeof v);
                }
                if (!(t->turn & 1))
                    invert(v);          /* now for the side that was on roll at the start */
                if (r == rolled)
                    memcpy(got, v, sizeof v);
                if (vr) {
                    int a;

                    for (a = 1; a * (a + 1) / 2 <= r; a++);
                    if (r - a * (a - 1) / 2 + 1 == a)
                        for (k = 0; k < 6; k++)
                            mean[k] += v[k];
                    else
                        for (k = 0; k < 6; k++)
                            mean[k] += v[k] * 2.0f;
                }
            }
            if (vr)
                for (k = 0; k < 6; k++)
                    t->vr[k] += mean[k] / 36.0f - got[k];
            memcpy(t->b, cand[best], sizeof(yg_board));
            j->plays++;
            if (yg_classify(t->b) == YG_OVER)
                finish(j, t, got);
            t->turn++;
        }
    }
    free(tr); free(cand); free(ev); free(first); free(dice); free(mv); free(cache); free(miss); free(mev); free(midx); free(mslot); free(aidx); free(asrc);
    return NULL;
}

void
yg_rollout(const yg_board b, const yg_rollout_opts * o, yg_rollout_result * res)
{
    pthread_t th[64];
    tjob jobs[64];
    unsigned char (*perm)[QRLEN][36] = malloc(6 * sizeof(*perm));
    int threads = o->threads < 1 ? 1 : o->threads > 64 ? 64 : o->threads;
    int i, jj, k, per;
    uint64_t x = o->seed ^ 0x5851f42d4c957f2dULL;
    struct timespec t0, t1;

    clock_gettime(CLOCK_MONOTONIC, &t0);
    for (i = 0; i < 6; i++)
        for (jj = 0; jj < QRLEN; jj++) {
            for (k = 0; k < 36; k++)
                perm[i][jj][k] = (unsigned char) k;
            for (k = 0; k < 35; k++) {
                int r = (int) (splitmix(&x) % (uint64_t) (36 - k));
                unsigned char t = perm[i][jj][k + r];

                perm[i][jj][k + r] = perm[i][jj][k];
                perm[i][jj][k] = t;
            }
        }
    per = (o->trials + threads - 1) / threads;
    for (i = 0; i < threads; i++) {
        int lo = i * per, hi = lo + per > o->trials ? o->trials : lo + per;

        memset(&jobs[i], 0, sizeof jobs[i]);
        jobs[i].root = (const yg_board *) b;
        jobs[i].o = o;
        jobs[i].perm = (const unsigned char (*)[QRLEN][36]) perm;
        jobs[i].lo = lo;
        jobs[i].hi = hi > lo ? hi : lo;
        pthread_create(&th[i], NULL, run, &jobs[i]);
    }
    memset(res, 0, sizeof *res);
    {
        double sum[6] = { 0 }, sum2[6] = { 0 };
        const double n = o->trials;

        for (i = 0; i < threads; i++) {
            pthread_join(th[i], NULL);
            for (k = 0; k < 6; k++) {
                sum[k] += jobs[i].sum[k];
                sum2[k] += jobs[i].sum2[k];
            }
            res->evals += jobs[i].evals;
            res->fresh_evals += jobs[i].fresh;
            res->moves_generated += jobs[i].moves;
            res->plays += jobs[i].plays;
            res->games_finished += jobs[i].finished;
        }
        for (k = 0; k < 6; k++) {
            double m = sum[k] / n, var = n > 1 ? (sum2[k] - n * m * m) / (n - 1) : 0;

            res->mean[k] = m;
            res->se[k] = var > 0 ? sqrt(var / n) : 0;
        }
    }
    free(perm);
    clock_gettime(CLOCK_MONOTONIC, &t1);
    res->seconds = (t1.tv_sec - t0.tv_sec) + (t1.tv_nsec - t0.tv_nsec) * 1e-9;
}
