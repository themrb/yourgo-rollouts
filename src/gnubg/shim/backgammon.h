/* Stands in for gnubg's backgammon.h where bearoff.c is compiled here: what it uses of eval.h. */
#ifndef YG_SHIM_BACKGAMMON_H
#define YG_SHIM_BACKGAMMON_H
#include <math.h>
#include "glib.h"
#include "gnubg-types.h"
#include "../bearoff.h"
#define NUM_OUTPUTS 5
#define OUTPUT_WIN 0
#define OUTPUT_WINGAMMON 1
#define OUTPUT_WINBACKGAMMON 2
#define OUTPUT_LOSEGAMMON 3
#define OUTPUT_LOSEBACKGAMMON 4
#define F_PI 3.14159265358979323846f
extern bearoffcontext *pbc1;
#define gettext(s) (s)
extern void PipCount(const TanBoard anBoard, unsigned int anPips[2]);
#endif
