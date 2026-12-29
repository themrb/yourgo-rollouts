/* A rollout's dice as gnubg deals them (rollout.c: QuasiRandomSeed(), RolloutDice()): the first 128 turns from lists shuffled by ISAAC from the seed, so that
 * the rolls are spread evenly over the games; then the Mersenne Twister, seeded for each game. Derived from GNU Backgammon, GPL v3 or later. */
#include <stdlib.h>
#include "gnubg/isaac.h"
#include "gnubg/SFMT.h"
#include "dice.h"

void
yg_dice_lists(int seed, yg_lists * p)
{
    randctx rc;
    int i, j, k, r;

    for (i = 0; i < RANDSIZ; i++)
        rc.randrsl[i] = (ub4) seed;
    irandinit(&rc, 1);
    for (i = 0; i < 6; i++)
        for (j = i; j < YG_QRLEN; j++) {
            for (k = 0; k < 36; k++)
                p->a[i][j][k] = (unsigned char) k;
            for (k = 0; k < 35; k++) {
                unsigned char t;

                r = (int) (irand(&rc) % (ub4) (36 - k));
                t = p->a[i][j][k + r];
                p->a[i][j][k + r] = p->a[i][j][k];
                p->a[i][j][k] = t;
            }
        }
    p->seed = seed;
}

/* late: the game's generator once it is past the lists (made at the first need; yg_dice_free() when the game is over) */
void
yg_dice(const yg_lists * p, int game, int turn, void **late, unsigned char d[2])
{
    unsigned int a, b;

    if (turn < YG_QRLEN) {
        unsigned int i, j = 0, k = 1;

        for (i = 0; i < 6 && i <= (unsigned int) turn; i++, k *= 36)
            j = p->a[i][turn][((unsigned int) game / k + j) % 36];
        a = j / 6 + 1;
        b = j % 6 + 1;
    } else {
        const uint32_t limit = 4294967292u, part = 715827882u;  /* six equal parts of 2^32, and what is left over */
        uint32_t x;

        if (!*late) {
            if (posix_memalign(late, 16, sizeof(sfmt_t)))
                abort();
            sfmt_init_gen_rand(*late, (uint32_t) p->seed + ((uint32_t) game << 8));
        }
        while ((x = sfmt_genrand_uint32(*late)) >= limit);
        a = 1 + x / part;
        while ((x = sfmt_genrand_uint32(*late)) >= limit);
        b = 1 + x / part;
    }
    d[0] = (unsigned char) (a > b ? a : b);
    d[1] = (unsigned char) (a > b ? b : a);
}

void yg_dice_free(void **late) { free(*late); *late = NULL; }
