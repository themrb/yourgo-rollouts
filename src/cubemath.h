/* gnubg's cubeful arithmetic (eval.c: Cl2CfMoney(), Cl2CfMatch(), Utility(), eq2mwc(), mwc2eq(), GetECF3(); matchequity.c:
 * GetPoints()), each sum in the order the reference build's machine code does it. One source for the CPU (src/cube.c) and the
 * card (gpu/build_kernel.py puts it in). Compile with no fused multiply-add and no fast-math.
 * Derived from GNU Backgammon, GPL v3 or later. */
#ifndef CM_FN
#define CM_FN static inline
#endif
#define CM_K 14                 /* cube states a table can hold */
#define CM_L 7                  /* levels of the cube (gnubg's MAXCUBELEVEL) */

enum { CM_DEAD = 0, CM_CENTRED = 1, CM_MINE = 2, CM_THEIRS = 3 };

/* one cube state as one side sees it when it is that side's turn */
typedef struct {
    int kind;                   /* CM_...; CM_DEAD only in match play (the cube cannot be used: gnubg's fDoCubeful()) */
    int dbl;                    /* the state after this side doubles, or -1 */
    int own;                    /* CM_CENTRED, CM_MINE or CM_THEIRS even when dead */
    float dp;                   /* worth of double, pass */
    float gw, gl, bw, bl;       /* gammon and backgammon prices, this side's and the other's */
    float W, L;                 /* match equity if this side wins, or loses, the cube's worth */
    float nd[6];                /* match equity: win, win gammon, win backgammon, lose, lose gammon, lose backgammon */
    int np;                     /* GetPoints(): levels above this one */
    int alive[CM_L];
    float c[CM_L][2][7];        /* by level; [0] this side, [1] the other: lose x 3 (alive: redouble-pass, 0, 0), pass, win x 3 */
} cm_state;
typedef struct { int match, jacoby, k, pad; cm_state s[CM_K]; } cm_view;

CM_FN float
cm_utility_me_money(const float *v)
{
    return ((v[0] + v[0]) - v[3] - v[4]) + ((v[1] + v[2]) - 1.0f);
}

CM_FN float
cm_utility_money(const float *v, float gp)
{
    const float a = (v[1] - v[3]) * gp, b = (v[2] - v[4]) * gp;

    return (a + b) + ((v[0] + v[0]) - 1.0f);
}

CM_FN float
cm_utility_match(const float *v, const cm_state *s)
{
    const float x3 = v[2] * s->bw - v[3] * s->gl;
    float x0 = v[1] * s->gw + ((v[0] + v[0]) - 1.0f);

    x0 = x0 - v[4] * s->bl;
    return x0 + x3;
}

CM_FN float
cm_eq2mwc(float eq, const cm_state *s)
{
    return ((s->W - s->L) * eq + (s->W + s->L)) * 0.5f;
}

CM_FN float
cm_mwc2eq(float m, const cm_state *s)
{
    return ((m + m) - (s->W + s->L)) / (s->W - s->L);
}

/* own: CM_CENTRED, CM_MINE, CM_THEIRS; x: the cube's efficiency */
CM_FN float
cm_cl2cf_money(const float *v, int own, int jacoby, float x)
{
    const float p = v[0], U = cm_utility_money(v, jacoby && own == CM_CENTRED ? 0.0f : 1.0f);
    float w, l, L, d, y;

    if (!(p > 0.0000001f) || !(0.9999999f > p))
        return U;
    l = (v[3] + v[4]) / (1.0f - p);
    w = (v[1] + v[2]) / p;
    L = l + 1.0f;
    d = (1.5f + w) + L;
    if (own == CM_CENTRED) {
        const float t = l + 0.5f, tp = t / d;

        if (tp > p)
            y = jacoby ? -x : ((l * p) / tp - L) * x;
        else {
            const float c = l + 2.0f, cp = c / d;

            if (cp > p) {
                float a = p - tp;

                a = a + a;
                a = a / (c - t);
                y = (a * d - 1.0f) * x;
            } else
                y = jacoby ? x : (((p - cp) * w) / (1.0f - cp) + 1.0f) * x;
        }
    } else if (own == CM_MINE) {
        const float c = l + 2.0f, cp = c / d;

        if (cp > p)
            y = ((p * c) / cp - L) * x;
        else
            y = (((p - cp) * w) / (1.0f - cp) + 1.0f) * x;
    } else {
        const float tp = (l + 0.5f) / d;

        if (tp > p)
            y = ((l * p) / tp - L) * x;
        else
            y = (((w + 2.0f) * (p - tp)) / (1.0f - tp) - 1.0f) * x;
    }
    return (1.0f - x) * U + y;
}

/* GetPoints(): the live cube cash points, this side's and the other's */
CM_FN void
cm_points(const float *v, const cm_state *s, float cp[2])
{
    const float p = v[0];
    float G[2], B[2], N[2], live[2] = { 0.0f, 0.0f };
    int n, k;

    if (p > 0.0f) {
        G[0] = (v[1] - v[2]) / p;
        B[0] = v[2] / p;
        N[0] = (1.0f - B[0]) - G[0];
    } else {
        G[0] = B[0] = 0.0f;
        N[0] = 1.0f;
    }
    if (1.0f > p) {
        const float q = 1.0f - p;

        G[1] = (v[3] - v[4]) / q;
        N[1] = 1.0f - v[3] / q;
        B[1] = v[4] / q;
    } else {
        G[1] = B[1] = 0.0f;
        N[1] = 1.0f;
    }
    for (n = s->np; n >= 0; n--) {
        float now[2];

        for (k = 0; k < 2; k++) {
            const float *c = s->c[n][k];

            if (!s->alive[n]) {
                const float dtl = (N[1 - k] * c[0] + G[1 - k] * c[1]) + B[1 - k] * c[2];

                now[k] = (dtl - c[3]) / ((dtl - N[k] * c[4]) - (G[k] * c[5] + B[k] * c[6]));
            } else {
                const float dtw = (N[k] * c[4] + G[k] * c[5]) + B[k] * c[6];

                now[k] = ((c[3] - dtw) * live[1 - k]) / (dtw - c[0]) + 1.0f;
            }
        }
        live[0] = now[0];
        live[1] = now[1];
    }
    cp[0] = live[0];
    cp[1] = live[1];
}

CM_FN float
cm_lose(const float *v, const cm_state *s)
{
    float G = 0.0f, B = 0.0f;

    if (1.0f > v[0]) {
        const float q = 1.0f - v[0];

        G = (v[3] - v[4]) / q;
        B = v[4] / q;
    }
    return (s->nd[4] * G + s->nd[5] * B) + (1.0f - (G + B)) * s->nd[3];
}

CM_FN float
cm_cl2cf_match(const float *v, const cm_state *s, float x)
{
    const float D = cm_eq2mwc(cm_utility_match(v, s), s), p = v[0];
    float cp[2], G = 0.0f, B = 0.0f, y;

    if (s->kind == CM_DEAD)
        return D;
    cm_points(v, s, cp);
    if (p > 0.0f) {
        G = (v[1] - v[2]) / p;
        B = v[2] / p;
    }
    if (s->kind == CM_MINE) {
        if (cp[0] >= p) {
            y = cm_lose(v, s);
            if (cp[0] > 0.0f)
                y = y + ((s->nd[0] - y) * p) / cp[0];
        } else {
            y = (s->nd[1] * G + s->nd[2] * B) + (1.0f - (G + B)) * s->nd[0];
            if (1.0f > cp[0])
                y = ((y - s->nd[0]) * (p - cp[0])) / (1.0f - cp[0]) + s->nd[0];
        }
    } else {
        const float otg = 1.0f - cp[1];

        if (otg >= p) {
            y = cm_lose(v, s);
            if (1.0f > cp[1])
                y = y + ((s->nd[3] - y) * p) / otg;
        } else if (s->kind == CM_THEIRS) {
            const float z = (s->nd[1] * G + s->nd[2] * B) + ((1.0f - (G + B)) * s->nd[0] - s->nd[3]);

            y = (z * ((p - 1.0f) + cp[1])) / cp[1] + s->nd[3];
        } else if (cp[0] > p) {
            const float a = cp[1] - 1.0f;

            y = ((s->nd[0] - s->nd[3]) * (p + a)) / (a + cp[0]) + s->nd[3];
        } else {
            y = (s->nd[1] * G + s->nd[2] * B) + (1.0f - (G + B)) * s->nd[0];
            if (1.0f > cp[0])
                y = ((y - s->nd[0]) * (p - cp[0])) / (1.0f - cp[0]) + s->nd[0];
        }
    }
    return D * (1.0f - x) + y * x;
}

CM_FN float
cm_perfect(const float *eq, int own)    /* gnubg's CFMONEY(): the two-sided database's equity for this cube */
{
    return own == CM_CENTRED ? eq[2] : own == CM_MINE ? eq[1] : eq[3];
}

/* the cubeful value of a position with this cube, no double (eq: the two-sided database's four equities, or 0) */
CM_FN float
cm_nodouble(const cm_view *w, const cm_state *s, const float *v, float x, const float *eq)
{
    if (!w->match)
        return eq ? cm_perfect(eq, s->own) : cm_cl2cf_money(v, s->own, w->jacoby, x);
    if (eq) {
        const float cl = eq[0], cf = cm_cl2cf_money(v, s->own, 0, 1.0f), m = cm_perfect(eq, s->own), d = cl - cf;
        float y = x;

        if ((d < 0.0f ? -d : d) > 0.0001f)
            y = (m - cl) / (cf - cl);
        if (y < 0.0f)
            y = 0.0f;
        if (y > x)
            y = x;
        x = y;
    }
    return cm_cl2cf_match(v, s, x);
}

/* GetECF3(): the side on roll doubles if it gains, the other takes or passes */
CM_FN float
cm_join(const cm_view *w, const cm_state *s, float nd, float dt)
{
    if (s->dbl < 0)
        return nd;
    if (!w->match)
        dt = dt + dt;
    if (dt >= nd && nd <= s->dp)
        return dt < s->dp ? dt : s->dp;
    return nd;
}

CM_FN float
cm_leaf(const cm_view *w, int si, const float *v, float x, const float *eq)
{
    const cm_state *s = &w->s[si];
    const float nd = cm_nodouble(w, s, v, x, eq);

    return s->dbl < 0 ? nd : cm_join(w, s, nd, cm_nodouble(w, &w->s[s->dbl], v, x, eq));
}
