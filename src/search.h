/* Part of yourgo-rollouts, derived from GNU Backgammon, GPL v3 or later: see LICENSE. */
#ifndef YG_SEARCH_H
#define YG_SEARCH_H
#include "yg.h"
/* what one roll's choice came to */
typedef struct { uint32_t key[7]; float v[5]; uint32_t cls, which; } yg_chosen;
typedef struct { int n, pruned, m; uint32_t key[4096][7]; int kept[4096]; float score[4096]; } yg_choice_detail;
void yg_unpack(const uint32_t *k, yg_board b);
float yg_utility(const float *v);
void yg_choose(const uint32_t *key, int d0, int d1, yg_chosen *res, yg_choice_detail *d);
void yg_reduce(const float (*v)[5], int stride, float *out);
void yg_eval_ply(const uint32_t *key, int plies, float *out);
void yg_eval_ply_mt(const uint32_t *keys, int n, int plies, float (*out)[5], int threads);
typedef struct { double t_gen, t_prune, t_eval; long plays, tasks, pruned, evals, cpu_rows, over, splits; } yg_gs_stats;
#endif
