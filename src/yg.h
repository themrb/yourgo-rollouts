/* yourgo-rollouts: a batch-first backgammon evaluator and rollout loop.
 * Derived from GNU Backgammon (GPL v3 or later); see LICENSE. */
#ifndef YG_H
#define YG_H
#include <stdint.h>

/* A position as gnubg holds it: board[1] is the side on roll, board[0] the other, each from its own
 * point 1 (index 0) to its bar (index 24). */
typedef unsigned int yg_board[2][25];

enum { YG_OVER = 0, YG_BEAROFF2 = 4, YG_BEAROFF1 = 6, YG_RACE = 8, YG_CRASHED = 9, YG_CONTACT = 10 };
enum { YG_NET_RACE = 0, YG_NET_CRASHED = 1, YG_NET_CONTACT = 2, YG_NETP_RACE = 3, YG_NETP_CRASHED = 4, YG_NETP_CONTACT = 5 };

/* How the net's sums are done. EXACT: the same additions in the same order as the reference gnubg build
 * (AVX, no fused multiply-add, table sigmoid, true division). FMA: the same sums with fused multiply-add
 * (answers differ in the last bits). */
enum { YG_EXACT = 0, YG_FMA = 1, YG_GPU = 2 };   /* YG_GPU: gpu.c, after yg_gpu_init(); EXACT's answers */
void yg_gpu_eval_auto(const yg_board *b, int n, float (*out)[5]);

int yg_init(const char *weights_wd, const char *bearoff_os, const char *bearoff_ts);
int yg_classify(const yg_board b);
/* the net inputs of a race (214), crashed or contact (250) position; returns their number, 0 for others */
int yg_inputs(const yg_board b, float *in);
/* n positions, each from the view of the side on roll: win, win gammon, win backgammon, lose gammon,
 * lose backgammon. One thread; positions are grouped by class and each group is run as one batch. */
void yg_eval(const yg_board *b, int n, float (*out)[5], int mode);
/* the same over several threads */
void yg_eval_mt(const yg_board *b, int n, float (*out)[5], int mode, int threads);
/* all plays of a roll: the positions after each, still from the mover's side (not swapped) */
int yg_moves(const yg_board b, int d0, int d1, yg_board *out, int max);

/* stage timers for the benchmark: seconds spent by yg_eval in classify+encode, net, the rest */
typedef struct { double encode, net, post; long n_net, n_db; } yg_times;
void yg_eval_timed(const yg_board *b, int n, float (*out)[5], int mode, yg_times *t);
void yg_encode_only(const yg_board *b, int n, float *in, int *cls);
/* one batch through one net: inputs n x cInput (row per position), outputs n x 5 */
void yg_net_batch(int net, const float *in, int n, float (*out)[5], int mode);
void yg_net_dense(int net, const float *in, int n, float (*out)[5]);
int yg_net_shape(int net, int *cin, int *chid);
const float *yg_net_weights(int net, const float **hw, const float **ow, const float **ht, const float **ot, float *bh, float *bo);

typedef struct {
    int trials;
    int truncate;           /* 0: play to the end; n: stop after n plays and take the evaluation */
    int varredn;            /* variance reduction as gnubg does it for 0-ply play */
    int bearoff_trunc;      /* stop at the two-sided (exact) and one-sided bearoff databases, as gnubg's default */
    int threads;
    int mode;               /* YG_EXACT or YG_FMA */
    uint64_t seed;
    int batch;              /* trials advanced together by one thread */
    int nocache;            /* 1: evaluate every candidate, even one this thread has just evaluated */
} yg_rollout_opts;

typedef struct {
    double mean[6], se[6];  /* the five chances and the cubeless equity, for the side on roll at the start */
    long evals;             /* candidate positions asked for */
    long fresh_evals;       /* of those, evaluated (the rest were found in the thread's table of recent ones) */
    long moves_generated, plays, games_finished;
    double seconds;
} yg_rollout_result;

void yg_rollout(const yg_board b, const yg_rollout_opts *o, yg_rollout_result *r);

/* Test positions: games played from the start by the 0-ply choice, a random play instead with
 * probability random_pct/100, to the end; every position that was a candidate after a roll is kept (other
 * side on roll) until n are collected. calibrate = 1 gives instead gnubg's `calibrate` boards: 15 chequers
 * a side dropped on random points. Returns the number written. */
int yg_gen_positions(uint64_t seed, int n, yg_board *out, int random_pct, int calibrate);
#endif
