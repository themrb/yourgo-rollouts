/* Part of yourgo-rollouts, derived from GNU Backgammon, GPL v3 or later: see LICENSE. */
/* The cube arithmetic of cubemath.h on the CPU, for the tests and for the upper plies of a search. */
#include "cubemath.h"
float yg_cm_cl2cf(const cm_view * w, int si, const float *v, float x) { return w->match ? cm_cl2cf_match(v, &w->s[si], x) : cm_cl2cf_money(v, w->s[si].own, w->jacoby, x); }
float yg_cm_leaf(const cm_view * w, int si, const float *v, float x, const float *eq) { return cm_leaf(w, si, v, x, eq); }
float yg_cm_join(const cm_view * w, int si, float nd, float dt) { return cm_join(w, &w->s[si], nd, dt); }
int yg_cm_sizes(int which) { return which ? (int) sizeof(cm_view) : (int) sizeof(cm_state); }
/* differences in bits from answers already in hand */
int yg_cm_compare(const cm_view * w, int si, const float (*v)[5], const float *x, const float *want, int n, int *first)
{
    int i, bad = 0;

    for (i = 0; i < n; i++) {
        union { float f; unsigned u; } a, b;

        a.f = yg_cm_cl2cf(w, si, v[i], x[i]);
        b.f = want[i];
        if (a.u != b.u && !bad++)
            *first = i;
    }
    return bad;
}
