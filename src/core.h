/* Part of yourgo-rollouts, derived from GNU Backgammon, GPL v3 or later: see LICENSE. */
#ifndef YG_CORE_H
#define YG_CORE_H
#include "yg.h"
typedef unsigned int TanBoard[2][25];
typedef const unsigned int (*ConstTanBoard)[25];
int yg_core_init(const char *os, const char *ts);
int yg_inputs_class(const yg_board b, int pc, float *in);
void yg_base_inputs(const yg_board b, float *in);
void yg_eval_db(const yg_board b, int pc, float out[5]);
void yg_post(const yg_board b, int pc, float out[5]);
#endif
