/* The scalar parts of the evaluation: classification, the hand-built net inputs, the bearoff databases,
 * the sanity check, move generation. Almost all of it is gnubg's own code, included unchanged from
 * the .inc files of src/gnubg (see tools/extract_gnubg.sh), so that its answers are gnubg's bit for bit; this file
 * supplies the few types and helpers that code expects. Compile without fused multiply-add
 * (-ffp-contract=off): gnubg's build has none in these functions.
 * Derived from GNU Backgammon, GPL v3 or later. */
#include <emmintrin.h>
#define HI_SSE2 1
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "yg.h"
#include "core.h"
#include "gnubg/shim/glib.h"
#undef g_assert
#undef g_assert_not_reached
#define g_assert(x) ((void) 0)
#define g_assert_not_reached() __builtin_unreachable()

#define likely(x) __builtin_expect(!!(x), 1)
#define unlikely(x) __builtin_expect(!!(x), 0)
#define UNUSED(x) x __attribute__((unused))

typedef enum { VARIATION_STANDARD, VARIATION_NACKGAMMON, VARIATION_HYPERGAMMON_1, VARIATION_HYPERGAMMON_2,
    VARIATION_HYPERGAMMON_3, NUM_VARIATIONS } bgvariation;
typedef enum { CLASS_OVER = 0, CLASS_HYPERGAMMON1, CLASS_HYPERGAMMON2, CLASS_HYPERGAMMON3, CLASS_BEAROFF2,
    CLASS_BEAROFF_TS, CLASS_BEAROFF1, CLASS_BEAROFF_OS, CLASS_RACE, CLASS_CRASHED, CLASS_CONTACT } positionclass;
typedef struct NNState NNState;
#define NUM_OUTPUTS 5
#define OUTPUT_WIN 0
#define OUTPUT_WINGAMMON 1
#define OUTPUT_WINBACKGAMMON 2
#define OUTPUT_LOSEGAMMON 3
#define OUTPUT_LOSEBACKGAMMON 4
static int anChequers[NUM_VARIATIONS] = { 15, 15, 1, 2, 3 };

/* ---- position keys and bearoff ids (ported from gnubg's positionid.c) ---- */
typedef union { unsigned int data[7]; } positionkey;
#define EqualKeys(k1, k2) ((k1).data[0]==(k2).data[0]&&(k1).data[1]==(k2).data[1]&&(k1).data[2]==(k2).data[2]&&(k1).data[3]==(k2).data[3]&&(k1).data[4]==(k2).data[4]&&(k1).data[5]==(k2).data[5]&&(k1).data[6]==(k2).data[6])
#define CopyKey(ks, kd) (kd) = (ks)

static inline void
PositionKey(const TanBoard anBoard, positionkey * pkey)
{
    unsigned int i, j;
    unsigned int *anpBoard = pkey->data;

    for (i = 0, j = 0; i < 3; i++, j += 8) {
        anpBoard[i] = anBoard[1][j] + (anBoard[1][j + 1] << 4)
            + (anBoard[1][j + 2] << 8) + (anBoard[1][j + 3] << 12)
            + (anBoard[1][j + 4] << 16) + (anBoard[1][j + 5] << 20)
            + (anBoard[1][j + 6] << 24) + (anBoard[1][j + 7] << 28);
        anpBoard[i + 3] = anBoard[0][j] + (anBoard[0][j + 1] << 4)
            + (anBoard[0][j + 2] << 8) + (anBoard[0][j + 3] << 12)
            + (anBoard[0][j + 4] << 16) + (anBoard[0][j + 5] << 20)
            + (anBoard[0][j + 6] << 24) + (anBoard[0][j + 7] << 28);
    }
    anpBoard[6] = anBoard[0][24] + (anBoard[1][24] << 4);
}

#define MAX_N 40
#define MAX_R 25
static unsigned int anCombination[MAX_N][MAX_R];

static void
InitCombination(void)
{
    unsigned int i, j;

    for (i = 0; i < MAX_N; i++)
        anCombination[i][0] = i + 1;
    for (j = 1; j < MAX_R; j++)
        anCombination[0][j] = 0;
    for (i = 1; i < MAX_N; i++)
        for (j = 1; j < MAX_R; j++)
            anCombination[i][j] = anCombination[i - 1][j - 1] + anCombination[i - 1][j];
}

unsigned int
Combination(const unsigned int n, const unsigned int r)
{
    return anCombination[n - 1][r - 1];
}

static unsigned int
PositionF(unsigned int fBits, unsigned int n, unsigned int r)
{
    if (n == r)
        return 0;
    return (fBits & (1u << (n - 1))) ? Combination(n - 1, r) +
        PositionF(fBits, n - 1, r - 1) : PositionF(fBits, n - 1, r);
}

unsigned int
PositionBearoff(const unsigned int anBoard[], unsigned int nPoints, unsigned int nChequers)
{
    unsigned int i, fBits, j;

    for (j = nPoints - 1, i = 0; i < nPoints; i++)
        j += anBoard[i];
    fBits = 1u << j;
    for (i = 0; i < nPoints - 1; i++) {
        j -= anBoard[i] + 1;
        fBits |= (1u << j);
    }
    return PositionF(fBits, nChequers + nPoints, nPoints);
}

static unsigned int
PositionInv(unsigned int nID, unsigned int n, unsigned int r)
{
    unsigned int nC;

    if (!r)
        return 0;
    else if (n == r)
        return (1u << n) - 1;
    nC = Combination(n - 1, r);
    return (nID >= nC) ? (1u << (n - 1)) | PositionInv(nID - nC, n - 1, r - 1) : PositionInv(nID, n - 1, r);
}

void
PositionFromBearoff(unsigned int anBoard[], unsigned int usID, unsigned int nPoints, unsigned int nChequers)
{
    unsigned int fBits = PositionInv(usID, nChequers + nPoints, nPoints);
    unsigned int i, j;

    for (i = 0; i < nPoints; i++)
        anBoard[i] = 0;
    j = nPoints - 1;
    for (i = 0; i < (nChequers + nPoints); i++) {
        if (fBits & (1u << i)) {
            if (j == 0)
                break;
            j--;
        } else
            anBoard[j]++;
    }
}

/* for bearoff.c's text dump (not used here, but it must link) */
void
PipCount(const TanBoard anBoard, unsigned int anPips[2])
{
    int i;

    anPips[0] = anPips[1] = 0;
    for (i = 0; i < 25; i++) {
        anPips[0] += anBoard[0][i] * (unsigned int) (i + 1);
        anPips[1] += anBoard[1][i] * (unsigned int) (i + 1);
    }
}

unsigned short
PositionIndex(unsigned int g, const unsigned int anBoard[6])
{
    unsigned int i, fBits;
    unsigned int j;

    j = g - 1;
    for (i = 0; i < g; i++)
        j += anBoard[i];
    fBits = 1u << j;
    for (i = 0; i < g - 1; i++) {
        j -= anBoard[i] + 1;
        fBits |= (1u << j);
    }
    return (unsigned short) PositionF(fBits, 15, g);
}

/* ---- bearoff databases: gnubg's bearoff.c is compiled whole and unchanged as its own file
 * (src/gnubg/bearoff.c), as it is in gnubg, so that its sums come out the same ---- */
#include "gnubg/bearoff.h"
bearoffcontext *pbc1;
static bearoffcontext *pbc2, *pbcOS, *pbcTS;
#include "gnubg/bearoffgammon.h"

static int
EvalBearoff1(const TanBoard anBoard, float arOutput[], const bgvariation UNUSED(bgv), NNState * UNUSED(nnStates))
{
    return BearoffEval(pbc1, anBoard, arOutput);
}

static int
EvalBearoff2(const TanBoard anBoard, float arOutput[], const bgvariation UNUSED(bgv), NNState * UNUSED(nnStates))
{
    return BearoffEval(pbc2, anBoard, arOutput);
}

/* ---- gnubg's own code ---- */
#include "gnubg/bearoffgammon.h"
#include "gnubg/input_enums.inc"
static int anEscapes[0x1000];
static int anEscapes1[0x1000];
#include "gnubg/tables.inc"

/* gnubg's baseInputs() (lib/inputs.c), the plain version: the same table values as its SSE one */
static const float inpvec[16][4] = {
    {0.0, 0.0, 0.0, 0.0}, {1.0, 0.0, 0.0, 0.0}, {0.0, 1.0, 0.0, 0.0}, {0.0, 0.0, 1.0, 0.0},
    {0.0, 0.0, 1.0, 0.5}, {0.0, 0.0, 1.0, 1.0}, {0.0, 0.0, 1.0, 1.5}, {0.0, 0.0, 1.0, 2.0},
    {0.0, 0.0, 1.0, 2.5}, {0.0, 0.0, 1.0, 3.0}, {0.0, 0.0, 1.0, 3.5}, {0.0, 0.0, 1.0, 4.0},
    {0.0, 0.0, 1.0, 4.5}, {0.0, 0.0, 1.0, 5.0}, {0.0, 0.0, 1.0, 5.5}, {0.0, 0.0, 1.0, 6.0}
};
static const float inpvecb[16][4] = {
    {0.0, 0.0, 0.0, 0.0}, {1.0, 0.0, 0.0, 0.0}, {1.0, 1.0, 0.0, 0.0}, {1.0, 1.0, 1.0, 0.0},
    {1.0, 1.0, 1.0, 0.5}, {1.0, 1.0, 1.0, 1.0}, {1.0, 1.0, 1.0, 1.5}, {1.0, 1.0, 1.0, 2.0},
    {1.0, 1.0, 1.0, 2.5}, {1.0, 1.0, 1.0, 3.0}, {1.0, 1.0, 1.0, 3.5}, {1.0, 1.0, 1.0, 4.0},
    {1.0, 1.0, 1.0, 4.5}, {1.0, 1.0, 1.0, 5.0}, {1.0, 1.0, 1.0, 5.5}, {1.0, 1.0, 1.0, 6.0}
};

static void
baseInputs(const TanBoard anBoard, float arInput[])
{
    int j, i;

    for (j = 0; j < 2; ++j) {
        float *afInput = arInput + j * 25 * 4;
        const unsigned int *board = anBoard[j];

        for (i = 0; i < 24; i++)
            memcpy(afInput + i * 4, inpvec[board[i]], 4 * sizeof(float));
        memcpy(afInput + 24 * 4, inpvecb[board[24]], 4 * sizeof(float));
    }
}

#include "gnubg/halfinputs.inc"
#include "gnubg/inputs.inc"
#include "gnubg/sanity_classify.inc"
#include "gnubg/racebg.inc"
#include "gnubg/evalover.inc"

/* ---- moves ---- */
typedef enum { CMARK_NONE } CMark;
typedef struct {
    int anMove[8];
    positionkey key;
    unsigned int cMoves, cPips;
    float rScore, rScore2;
    float arEvalMove[NUM_OUTPUTS];
    CMark cmark;
} move;
typedef struct {
    unsigned int cMoves;
    unsigned int cMaxMoves, cMaxPips;
    int iMoveBest;
    float rBestScore;
    move *amMoves;
} movelist;
#define MAX_INCOMPLETE_MOVES 3875
static __thread move *tl_moves;
static move *
MT_Get_aMoves(void)
{
    if (!tl_moves)
        tl_moves = malloc(MAX_INCOMPLETE_MOVES * sizeof(move));
    return tl_moves;
}

static void
swap(int *p0, int *p1)
{
    int n = *p0;

    *p0 = *p1;
    *p1 = n;
}

#include "gnubg/moves.inc"
#include "gnubg/genmoves.inc"

/* ---- what the rest of the program calls ---- */
int
yg_core_init(const char *os, const char *ts)
{
    InitCombination();
    ComputeTable();
    pbc1 = BearoffInit(os, BO_IN_MEMORY | BO_MUST_BE_ONE_SIDED, NULL);
    pbc2 = BearoffInit(ts, BO_IN_MEMORY | BO_MUST_BE_TWO_SIDED, NULL);
    return (pbc1 && pbc2) ? 0 : -1;
}

/* a one-sided bearoff position's chances by roll, as floats and as the file's numbers; raceBGprob()'s table entry (0: none) */
void
yg_os_row(int id, float p[64], unsigned short us[32])
{
    BearoffDist(pbc1, (unsigned) id, p, p + 32, NULL, us, NULL);
}

const long *
yg_race_bg_row(const unsigned int b[6])
{
    return getRaceBGprobs(b);
}

void
yg_bearoff_board(unsigned int b[6], int id)
{
    PositionFromBearoff(b, (unsigned) id, 6, 15);
}

int
yg_max_turns(int id)
{
    return MaxTurns(id);
}

/* the tables the GPU kernel needs a copy of */
void
yg_tables(const int **esc, const int **esc1, const int **enter)
{
    *esc = anEscapes;
    *esc1 = anEscapes1;
    *enter = &aanEnterLoss[0][0];
}

int
yg_classify(const yg_board b)
{
    return (int) ClassifyPosition(b, VARIATION_STANDARD);
}

int
yg_inputs_class(const yg_board b, int pc, float *in)
{
    switch (pc) {
    case CLASS_RACE:
        CalculateRaceInputs(b, in);
        return NUM_RACE_INPUTS;
    case CLASS_CRASHED:
        CalculateCrashedInputs(b, in);
        return NUM_INPUTS;
    case CLASS_CONTACT:
        CalculateContactInputs(b, in);
        return NUM_INPUTS;
    default:
        return 0;
    }
}

int
yg_inputs(const yg_board b, float *in)
{
    return yg_inputs_class(b, yg_classify(b), in);
}

void
yg_base_inputs(const yg_board b, float *in)
{
    baseInputs(b, in);
}

/* the classes with no net: the whole answer */
void
yg_eval_db(const yg_board b, int pc, float out[5])
{
    switch (pc) {
    case CLASS_OVER:
        EvalOver(b, out, VARIATION_STANDARD, NULL);
        break;
    case CLASS_BEAROFF2:
        EvalBearoff2(b, out, VARIATION_STANDARD, NULL);
        break;
    case CLASS_BEAROFF1:
        /* no sanity check: gnubg runs it only on the classes above the bearoff databases */
        EvalBearoff1(b, out, VARIATION_STANDARD, NULL);
        break;
    default:
        abort();
    }
}

/* after the net: gnubg's race backgammon rule, then its sanity check */
void
yg_post(const yg_board b, int pc, float out[5])
{
    if (pc == CLASS_RACE)
        EvalRaceBG(b, out, VARIATION_STANDARD);
    SanityCheck(b, out);
}

int
yg_moves(const yg_board b, int d0, int d1, yg_board *out, int max)
{
    movelist ml;
    unsigned int i, j, k;
    int n = GenerateMoves(&ml, b, d0, d1, FALSE);

    if (n > max)
        n = max;
    for (i = 0; i < (unsigned) n; i++) {
        const unsigned int *a = ml.amMoves[i].key.data;

        for (k = 0, j = 0; k < 3; k++, j += 8) {
            unsigned int x = a[k], y = a[k + 3];
            int s;

            for (s = 0; s < 8; s++) {
                out[i][1][j + s] = (x >> (4 * s)) & 0x0f;
                out[i][0][j + s] = (y >> (4 * s)) & 0x0f;
            }
        }
        out[i][0][24] = a[6] & 0x0f;
        out[i][1][24] = (a[6] >> 4) & 0x0f;
    }
    return n;
}
