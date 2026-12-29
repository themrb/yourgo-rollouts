/* gnubg's cubeless n-ply evaluation and the choice of play inside it (eval.c: FindBestMoveInEval(), ScoreMovesPruned(),
 * EvaluatePositionFull()) on the CPU, one position at a time and with no cache: the reference the GPU's is compared with.
 * Money play, no Jacoby rule, gnubg's pruning on. Keys are gnubg's position keys; a play's key has the other side on roll.
 * The float sums follow the reference build's compiled code (UtilityME() disassembled; the rest found by test).
 * Derived from GNU Backgammon, GPL v3 or later. */
#include <pthread.h>
#include <string.h>
#include "search.h"
#include "core.h"

void
yg_unpack(const uint32_t * k, yg_board b)
{
    int i;

    for (i = 0; i < 24; i++) {
        b[1][i] = (k[i >> 3] >> (4 * (i & 7))) & 15;
        b[0][i] = (k[3 + (i >> 3)] >> (4 * (i & 7))) & 15;
    }
    b[0][24] = k[6] & 15;
    b[1][24] = (k[6] >> 4) & 15;
}

extern void yg_pack(const yg_board * b, int n, uint32_t * key);

float
yg_utility(const float *v)
{
    return ((v[0] + v[0]) - v[3] - v[4]) + ((v[1] + v[2]) - 1.0f);
}

static void
swap_board(yg_board b)
{
    unsigned int t[25];

    memcpy(t, b[0], sizeof t);
    memcpy(b[0], b[1], sizeof t);
    memcpy(b[1], t, sizeof t);
}

void
yg_choose(const uint32_t * key, int d0, int d1, yg_chosen * res, yg_choice_detail * d)
{
    static __thread yg_board mv[4096];
    static __thread float ev[4096][5], sc[4096];
    int kept[4096], cls[4096];
    yg_board b;
    int n, i, m, k, best = 0, pruned = 0, prune_moves = 5;
    float bs = -99999.9f;

    yg_unpack(key, b);
    n = yg_moves(b, d0, d1, mv, 4096);
    if (d)
        d->n = n;
    if (!n) {
        memcpy(mv[0], b, sizeof b);
        n = 1;
    }
    for (i = 0; i < n; i++) {
        swap_board(mv[i]);
        kept[i] = i;
    }
    for (i = n; i > 1; i >>= 1)
        prune_moves++;
    m = n;
    if (n > 1 && n > prune_moves) {
        for (i = 0; i < n; i++)
            cls[i] = yg_classify(mv[i]);
        for (i = 1, pruned = cls[0] >= YG_RACE; i < n; i++)
            pruned &= cls[i] == cls[0];
    }
    if (pruned) {
        for (i = 0; i < n; i++) {
            float in[256];

            yg_base_inputs(mv[i], in);
            yg_net_batch(YG_NETP_RACE + cls[0] - YG_RACE, in, 1, &ev[i], YG_EXACT);
            yg_post(mv[i], cls[0], ev[i]);
            sc[i] = yg_utility(ev[i]);
            if (i < prune_moves) {
                kept[i] = i;
                if (sc[i] > sc[kept[0]]) {
                    kept[i] = kept[0];
                    kept[0] = i;
                }
            } else if (sc[i] < sc[kept[0]]) {
                int mm = 0;

                kept[0] = i;
                for (k = 1; k < prune_moves; k++)
                    if (sc[kept[k]] > sc[kept[mm]])
                        mm = k;
                kept[0] = kept[mm];
                kept[mm] = i;
            }
        }
        m = prune_moves;
    }
    for (i = 0; i < m; i++) {
        float s;

        yg_eval(&mv[kept[i]], 1, &ev[kept[i]], YG_EXACT);
        s = -yg_utility(ev[kept[i]]);
        if (s > bs) {
            bs = s;
            best = kept[i];
        }
    }
    yg_pack(&mv[best], 1, res->key);
    memcpy(res->v, ev[best], sizeof res->v);
    res->cls = (uint32_t) yg_classify(mv[best]);
    res->which = (uint32_t) best;
    if (d) {
        d->pruned = pruned;
        d->m = m;
        yg_pack(mv, n, &d->key[0][0]);
        memcpy(d->kept, kept, sizeof(int) * (size_t) m);
        memcpy(d->score, sc, sizeof(float) * (size_t) n);
    }
}

/* the 21 rolls' answers (for the side that rolls next) added up into the position's own, for the side on roll */
void
yg_reduce(const float (*v)[5], int stride, float *out)
{
    float s[5] = { 0, 0, 0, 0, 0 };
    int a, b, k, r = 0;

    for (a = 1; a <= 6; a++)
        for (b = 1; b <= a; b++, r++)
            for (k = 0; k < 5; k++)
                s[k] += (a == b ? 1.0f : 2.0f) * v[(long) r * stride][k];
    for (k = 0; k < 5; k++)
        s[k] *= 1.0f / 36.0f;
    out[0] = 1.0f - s[0];
    out[1] = s[3];
    out[2] = s[4];
    out[3] = s[1];
    out[4] = s[2];
}

void
yg_eval_ply(const uint32_t * key, int plies, float *out)
{
    yg_board b;
    float v[21][5];
    int a, c, r = 0, pc;

    yg_unpack(key, b);
    pc = yg_classify(b);
    if (!plies || pc <= 5) {
        yg_eval(&b, 1, (float (*)[5]) out, YG_EXACT);
        return;
    }
    for (a = 1; a <= 6; a++)
        for (c = 1; c <= a; c++, r++) {
            yg_chosen ch;

            yg_choose(key, a, c, &ch, NULL);
            if (plies == 1)
                memcpy(v[r], ch.v, sizeof ch.v);
            else
                yg_eval_ply(ch.key, plies - 1, v[r]);
        }
    yg_reduce((const float (*)[5]) v, 1, out);
}

typedef struct { const uint32_t *k; int n, plies; float (*out)[5]; } ejob;
static void *
work(void *p)
{
    ejob *j = p;
    int i;

    for (i = 0; i < j->n; i++)
        yg_eval_ply(j->k + 7 * i, j->plies, j->out[i]);
    return NULL;
}

void
yg_eval_ply_mt(const uint32_t * keys, int n, int plies, float (*out)[5], int threads)
{
    pthread_t th[64];
    ejob j[64];
    int i;

    for (i = 0; i < threads; i++) {
        int lo = (int) ((long) n * i / threads), hi = (int) ((long) n * (i + 1) / threads);

        j[i] = (ejob) { keys + 7 * (long) lo, hi - lo, plies, out + lo };
        pthread_create(&th[i], NULL, work, &j[i]);
    }
    for (i = 0; i < threads; i++)
        pthread_join(th[i], NULL);
}
