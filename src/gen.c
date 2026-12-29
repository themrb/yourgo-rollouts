/* Part of yourgo-rollouts, derived from GNU Backgammon, GPL v3 or later: see LICENSE. */
/* Generated positions for tests and benchmarks (no game data of anyone's). */
#include <stdlib.h>
#include <string.h>
#include "yg.h"

static inline uint64_t
sm(uint64_t * x)
{
    uint64_t z = (*x += 0x9e3779b97f4a7c15ULL);

    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

int
yg_gen_positions(uint64_t seed, int n, yg_board * out, int random_pct, int calibrate)
{
    static const unsigned int start[25] = { 0, 0, 0, 0, 0, 5, 0, 3, 0, 0, 0, 0, 5, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 0 };
    yg_board *mv = malloc(4096 * sizeof(yg_board));
    float (*ev)[5] = malloc(4096 * sizeof(*ev));
    uint64_t x = seed;
    int got = 0;

    if (calibrate) {
        for (; got < n; got++) {
            int j, k;

            memset(out[got], 0, sizeof(yg_board));
            for (j = 0; j < 15; j++) {
                do
                    k = (int) (sm(&x) % 24);
                while (out[got][1][23 - k]);
                out[got][0][k]++;
                do
                    k = (int) (sm(&x) % 24);
                while (out[got][0][23 - k]);
                out[got][1][k]++;
            }
        }
        free(mv); free(ev);
        return got;
    }
    while (got < n) {
        yg_board b;
        int turn;

        memcpy(b[0], start, sizeof start);
        memcpy(b[1], start, sizeof start);
        for (turn = 0; turn < 400 && got < n; turn++) {
            int d0 = (int) (sm(&x) % 6) + 1, d1 = (int) (sm(&x) % 6) + 1;
            int m = yg_moves(b, d0, d1, mv, 4096), i, best = 0;
            float bs = 1e9f;

            if (m == 0) {
                yg_board t;

                memcpy(t[0], b[1], sizeof t[0]);
                memcpy(t[1], b[0], sizeof t[1]);
                memcpy(b, t, sizeof t);
                continue;
            }
            for (i = 0; i < m; i++) {
                unsigned int t[25];

                memcpy(t, mv[i][0], sizeof t);
                memcpy(mv[i][0], mv[i][1], sizeof t);
                memcpy(mv[i][1], t, sizeof t);
            }
            yg_eval(mv, m, ev, YG_EXACT);
            for (i = 0; i < m; i++) {
                float e = ev[i][0] * 2.0f - 1.0f + (ev[i][1] - ev[i][3]) + (ev[i][2] - ev[i][4]);

                if (e < bs) {
                    bs = e;
                    best = i;
                }
                if (got < n)
                    memcpy(out[got++], mv[i], sizeof(yg_board));
            }
            if ((int) (sm(&x) % 100) < random_pct)
                best = (int) (sm(&x) % (uint64_t) m);
            memcpy(b, mv[best], sizeof b);
            if (yg_classify(b) == YG_OVER)
                break;
        }
    }
    free(mv); free(ev);
    return got;
}
