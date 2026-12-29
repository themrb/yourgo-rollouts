/* Part of yourgo-rollouts, derived from GNU Backgammon, GPL v3 or later: see LICENSE. */
#ifndef YG_DICE_H
#define YG_DICE_H
#define YG_QRLEN 128
typedef struct { unsigned char a[6][YG_QRLEN][36]; int seed; } yg_lists;        /* gnubg's perArray */
void yg_dice_lists(int seed, yg_lists *p);
void yg_dice(const yg_lists *p, int game, int turn, void **late, unsigned char d[2]);
void yg_dice_free(void **late);
#endif
