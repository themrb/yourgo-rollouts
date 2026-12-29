/* Rollouts (DESIGN.md 17): gnubg's BasicCubefulRollout() for many games at once, all of them taking a turn together. Included at the end of gpu.c.
 * A game's result is gnubg's seven numbers: the five chances, the cubeless equity, the cubeful equity (match play: match equity), for the side on roll at
 * the start, variance reduction added in. Derived from GNU Backgammon, GPL v3 or later. */
#include <math.h>
#include "dice.h"

typedef struct { uint32_t key[7]; int cube, basis; } yg_alt;    /* a position to roll out (its key carries the turn and the cube), the cube's value, the value its equity is to be in units of */
typedef struct {
    const yg_alt *alt;
    const yg_lists *dice;
    int plies;                  /* of play and cube: 2 */
    int luck;                   /* variance reduction */
    int dectop;                 /* a cube decision before the first roll (after a play: yes; a cube decision rolled out: no) */
    int invert;                 /* results for the other side (after a play: yes) */
} yg_rolljob;
typedef struct { long turns, cubes, doubles, passes, longest; double t_cube, t_luck, t_play; } yg_rollstat;
typedef struct { uint32_t key[7]; int alt, trial, cube, slot; float vr[7]; void *late; } rgame;

static void
roll_invert(float a[7], int match)
{
    float r;

    a[0] = 1.0f - a[0];
    r = a[1]; a[1] = a[3]; a[3] = r;
    r = a[2]; a[2] = a[4]; a[4] = r;
    a[5] = -a[5];
    a[6] = match ? 1.0f - a[6] : -a[6];
}

/* an evaluation's seven numbers from a row of yg_gc_eval(), for the side on roll there with this cube */
static void
roll_seven(const uint32_t * key, const float *row, float a[7])
{
    const int m = KEYTURN(key), st = (key[6] >> 9) & 15;

    memcpy(a, row, 20);
    a[5] = cube_views[0].match ? cm_utility_match(row, &cube_views[m].s[st]) : cm_utility_me_money(row);
    a[6] = row[5 + st];
}

static void
swap_board_(yg_board b)
{
    unsigned int t[25];

    memcpy(t, b[0], sizeof t);
    memcpy(b[0], b[1], sizeof t);
    memcpy(b[1], t, sizeof t);
}

enum { ROLL_ON = 0, ROLL_TAKE = 1, ROLL_PASS = 2 };

/* gnubg's FindCubeDecision(), as a rollout acts on it (no beavers): nd, dt, dp in match equity in match play; v: the chances of "no double" */
static int
roll_cube(const cm_view * w, const cm_state * s, const float *v, float nd, float dt)
{
    const float near = 1.0e-5f;
    float dp = s->dp;

    if (w->match) {
        nd = cm_mwc2eq(nd, s);
        dt = cm_mwc2eq(dt, s);
        dp = cm_mwc2eq(dp, s);
    }
    if (dt >= nd && dp >= nd) {
        if (dp > dt)            /* double, take: unless it makes no difference, or the game is surely lost */
            return fabsf(dt - nd) <= near || !(v[0] > 0.0f) ? ROLL_ON : ROLL_TAKE;
        /* double, pass: unless playing on for a gammon is worth as much */
        return fabsf(nd - dp) <= near && v[1] > 0.0f && (w->match || s->own != CM_CENTRED || !w->jacoby) ? ROLL_ON : ROLL_PASS;
    }
    if (nd > dt && !(dt > dp))  /* no double, or too good though it would be taken */
        return ROLL_ON;
    return v[1] > 0.0f ? ROLL_ON : ROLL_PASS;   /* too good to double, if there is a gammon to play for */
}

static void
roll_end(const yg_rolljob * j, rgame * g, int turn, float a[7], float (*out)[7])
{
    const yg_alt *t = &j->alt[g->alt];
    const int match = cube_views[0].match;
    int k;

    if (turn & 1)
        roll_invert(a, match);
    if (!match)
        a[6] *= (float) (g->cube / t->cube);
    if (j->luck)
        for (k = 0; k < 7; k++)
            a[k] += g->vr[k];
    if (!match)
        a[6] *= (float) (t->cube / t->basis);
    if (j->invert)
        roll_invert(a, match);
    memcpy(out[g->slot], a, 28);
    yg_dice_free(&g->late);
}

/* the games (which[i]: the position rolled out, the game's number), each to its end, on one stream */
int
yg_roll_games(int ci, const yg_rolljob * j, const int (*which)[2], int n, float (*out)[7], yg_rollstat * stat)
{
    const int match = cube_views[0].match;
    const size_t width = (size_t) (5 + cube_k);
    rgame *g = calloc((size_t) n, sizeof *g);
    uint32_t *keys = malloc((size_t) n * 28), *after = malloc((size_t) n * 28);
    float *rows = malloc((size_t) n * 21 * width * 4);
    int *idx = malloc((size_t) n * sizeof(int));
    unsigned char (*dice)[2] = malloc((size_t) n * 2);
    int i, k, m, live = n, turn = 0, r = 0;

    for (i = 0; i < n; i++) {
        g[i].alt = which[i][0];
        g[i].trial = which[i][1];
        g[i].slot = i;
        g[i].cube = j->alt[g[i].alt].cube;
        memcpy(g[i].key, j->alt[g[i].alt].key, 28);
    }
#define KEEP(cond) do { int o_ = 0; for (i = 0; i < live; i++) if (cond) { if (o_ != i) g[o_] = g[i]; o_++; } live = o_; } while (0)
    for (turn = 0; live && !r; turn++) {
        double t = gnow();

        if (turn > stat->longest)
            stat->longest = turn;
        /* money: the two-sided database is the end */
        if (!match && (turn > 0 || j->dectop)) {
            for (i = m = 0; i < live; i++) {
                yg_board b;

                yg_unpack(g[i].key, b);
                if (yg_classify(b) <= 5) {
                    memcpy(keys + 7 * (size_t) m, g[i].key, 28);
                    idx[m++] = i;
                }
            }
            if (m) {
                if ((r = yg_gc_eval(ci, keys, m, 0, 0, rows)))
                    break;
                for (i = 0; i < m; i++) {
                    float a[7];

                    roll_seven(g[idx[i]].key, rows + width * (size_t) i, a);
                    roll_end(j, &g[idx[i]], turn, a, out);
                    g[idx[i]].alt = -1;
                }
                KEEP(g[i].alt >= 0);
            }
        }
        /* the cube */
        if (turn > 0 || j->dectop) {
            for (i = m = 0; i < live; i++)
                if (cube_views[KEYTURN(g[i].key)].s[(g[i].key[6] >> 9) & 15].dbl >= 0) {
                    memcpy(keys + 7 * (size_t) m, g[i].key, 28);
                    idx[m++] = i;
                }
            stat->cubes += m;
            if (m) {
                int gone = 0;

                if ((r = yg_gc_eval(ci, keys, m, j->plies, 1, rows)))
                    break;
                for (i = 0; i < m; i++) {
                    rgame *q = &g[idx[i]];
                    const cm_view *w = &cube_views[KEYTURN(q->key)];
                    const cm_state *s = &w->s[(q->key[6] >> 9) & 15];
                    const float *row = rows + width * (size_t) i, dt = row[5 + s->dbl];
                    const int what = roll_cube(w, s, row, row[5 + ((q->key[6] >> 9) & 15)], match ? dt : 2.0f * dt);

                    if (what == ROLL_TAKE) {
                        q->key[6] = (q->key[6] & ~(15u << 9)) | (uint32_t) s->dbl << 9;
                        q->cube *= 2;
                        stat->doubles++;
                    } else if (what == ROLL_PASS) {
                        float a[7];

                        roll_seven(q->key, row, a);
                        a[6] = s->dp;
                        roll_end(j, q, turn, a, out);
                        q->alt = -1;
                        stat->passes++;
                        gone++;
                    }
                }
                if (gone)
                    KEEP(g[i].alt >= 0);
            }
        }
        stat->t_cube += gnow() - t;
        if (!live)
            break;
        for (i = 0; i < live; i++) {
            memcpy(keys + 7 * (size_t) i, g[i].key, 28);
            yg_dice(j->dice, g[i].trial, turn, &g[i].late, dice[i]);
        }
        stat->turns += live;
        /* the luck of the roll */
        if (j->luck) {
            const int keep = gcs[ci].shallow;

            t = gnow();
            gcs[ci].shallow = j->plies - 1 < 2;
            r = yg_gc_luck(ci, keys, live, rows);
            gcs[ci].shallow = keep;
            if (r)
                break;
            for (i = 0; i < live; i++) {
                const uint32_t nk[7] = { 0, 0, 0, 0, 0, 0, g[i].key[6] ^ 0x100u };     /* the turn and cube of the position after a play */
                float mean[7] = { 0 }, this[7] = { 0 };
                int d0, d1, q = 0;

                for (d0 = 1; d0 <= 6; d0++)
                    for (d1 = 1; d1 <= d0; d1++, q++) {
                        float a[7];

                        roll_seven(nk, rows + width * (21 * (size_t) i + (size_t) q), a);
                        if (!(turn & 1))
                            roll_invert(a, match);
                        for (k = 0; k < 7; k++)
                            mean[k] += d0 == d1 ? a[k] : a[k] * 2.0f;
                        if (d0 == dice[i][0] && d1 == dice[i][1])
                            memcpy(this, a, sizeof this);
                    }
                for (k = 0; k < 7; k++) {
                    mean[k] *= 1.0f / 36.0f;
                    if (k == 6 && !match)
                        g[i].vr[k] += (mean[k] - this[k]) * (float) (g[i].cube / j->alt[g[i].alt].cube);
                    else
                        g[i].vr[k] = (g[i].vr[k] - this[k]) + mean[k];
                }
            }
            stat->t_luck += gnow() - t;
        }
        /* the play */
        t = gnow();
        if ((r = yg_gc_best(ci, keys, (const unsigned char (*)[2]) dice, live, j->plies, after, NULL, NULL)))
            break;
        m = 0;
        for (i = 0; i < live; i++) {
            const cm_view *w = &cube_views[KEYTURN(g[i].key)];
            const cm_state *s = &w->s[(g[i].key[6] >> 9) & 15];
            yg_board b;

            memcpy(g[i].key, after + 7 * (size_t) i, 28);
            yg_unpack(g[i].key, b);
            if (yg_classify(b) == YG_OVER) {
                float a[7];

                swap_board_(b);
                yg_eval_db(b, YG_OVER, a);
                if (match) {
                    a[5] = cm_utility_match(a, s);
                    a[6] = cm_eq2mwc(a[5], s);
                } else {
                    a[5] = cm_utility_me_money(a);
                    a[6] = cm_utility_money(a, w->jacoby && s->own == CM_CENTRED ? 0.0f : 1.0f);
                }
                roll_end(j, &g[i], turn, a, out);
                g[i].alt = -1;
                m++;
            }
        }
        if (m)
            KEEP(g[i].alt >= 0);
        stat->t_play += gnow() - t;
    }
    for (i = 0; i < live; i++)
        yg_dice_free(&g[i].late);
    free(g); free(keys); free(after); free(rows); free(idx); free(dice);
    return r;
}

typedef struct { int ci, n, r; const yg_rolljob *j; const int (*which)[2]; float (*out)[7]; yg_rollstat st; } rthread;

static void *
roll_thread(void *p)
{
    rthread *t = p;

    t->r = yg_gpu_attach() ? -1 : yg_roll_games(t->ci, t->j, t->which, t->n, t->out, &t->st);
    return NULL;
}

/* the same over several streams (contexts 0 .. streams - 1), the games dealt out in turn so that each has as many of each kind; a game's result does not depend on it */
int
yg_roll(int streams, const yg_rolljob * j, const int (*which)[2], int n, float (*out)[7], yg_rollstat * stat)
{
    pthread_t th[MAXGC];
    rthread t[MAXGC];
    int s, i, r = 0;
    int (*w)[2] = malloc((size_t) n * sizeof *w);
    float (*o)[7] = malloc((size_t) n * sizeof *o);

    memset(t, 0, sizeof t);
    memset(stat, 0, sizeof *stat);
    for (s = i = 0; s < streams; s++) {
        int k;

        t[s].ci = s; t[s].j = j; t[s].which = (const int (*)[2]) (w + i); t[s].out = o + i;
        for (k = s; k < n; k += streams, i++)
            memcpy(w[i], which[k], sizeof *w);
        t[s].n = (int) (w + i - (int (*)[2]) t[s].which);
    }
    for (s = 0; s < streams; s++)
        pthread_create(&th[s], NULL, roll_thread, &t[s]);
    for (s = 0; s < streams; s++) {
        int k;

        pthread_join(th[s], NULL);
        r |= t[s].r;
        for (k = 0; k < t[s].n; k++)
            memcpy(out[s + k * streams], t[s].out[k], sizeof *o);
        stat->turns += t[s].st.turns; stat->cubes += t[s].st.cubes; stat->doubles += t[s].st.doubles; stat->passes += t[s].st.passes;
        stat->t_cube += t[s].st.t_cube; stat->t_luck += t[s].st.t_luck; stat->t_play += t[s].st.t_play;
        if (t[s].st.longest > stat->longest)
            stat->longest = t[s].st.longest;
    }
    free(w); free(o);
    return r;
}
