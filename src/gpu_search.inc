/* Part of yourgo-rollouts, derived from GNU Backgammon, GPL v3 or later: see LICENSE. */
/* The CPU side of gpu/search.cu (included at the end of gpu.c). One "level": N positions, 21 rolls each, the play chosen for
 * each roll. A context is one stream of work with its own buffers; each calling thread uses its own. */
#include "search.h"
#include "cubemath.h"
#include <time.h>

typedef struct { uint32_t off, n, eoff, en; } gtask;
typedef struct { uint32_t nP, nE, unused, nOver, fail, plays, spare[2]; } gctr;
#define OVERCAP 512
#define OVERSLOTS 512
#define GCAP 64
typedef struct {
    void *st;
    int S, all, shallow;        /* all: plays not pruned; shallow: under two plies asked for at the top (the cube's efficiency) */
    uint32_t maxP, maxE;
    dptr nodes, ws, ws2, tasks, P, E, score, pcls, out, cls, esrc, ct, over, rec, res, rows, sums;
    gctr *hct;
    uint32_t *hnodes;
    float *hrows;
    yg_chosen *hres;
} gctx;
#define MAXGC 4
enum { CUBE_INNER = 1, CUBE_LAST = 2 };
static int cube_k;
static gctx gcs[MAXGC];
static void *f_movegen, *f_prune, *f_keep, *f_finish, *f_choose, *f_choosec, *f_leaves, *f_flat, *f_add;
static dptr d_pw, d_po, d_pt;
yg_gs_stats yg_gs_stat;
extern int yg_max_turns(int id);
extern unsigned int Combination(const unsigned int n, const unsigned int r);

extern void yg_os_row(int id, float p[64], unsigned short us[32]);
extern const long *yg_race_bg_row(const unsigned int b[6]);
extern void yg_bearoff_board(unsigned int b[6], int id);
static const char *ts_path;
void yg_gs_two_sided(const char *path) { ts_path = path; }

/* gnubg's bearoff databases unpacked into the card's memory (search.cu: t_os, t_os6, t_ts, t_rbg) */
static int
bearoff_tables(void)
{
    const size_t no = 54264, nt = 924 * 924 * 4;
    float *os = malloc(no * 256), *rb = calloc(2 * 924 * 5, 4);
    unsigned short *o6 = malloc(no * 16), *ts = malloc(nt * 2);
    const struct { const char *name; void *from; size_t n; } up[4] = { { "t_os", os, no * 256 }, { "t_os6", o6, no * 16 }, { "t_ts", ts, nt * 2 }, { "t_rbg", rb, 2 * 924 * 5 * 4 } };
    FILE *f = ts_path ? fopen(ts_path, "rb") : NULL;
    size_t i, n;
    int s, j;

    if (!f || fseek(f, 40, SEEK_SET) || fread(ts, 2, nt, f) != nt) { err = "the two-sided bearoff file"; return -1; }
    fclose(f);
    for (i = 0; i < no; i++) {
        unsigned short us[32];

        yg_os_row((int) i, os + 64 * i, us);
        memcpy(o6 + 8 * i, us, 16);
    }
    for (i = 1; i < 924; i++) {
        unsigned int b[6];
        const long *q;

        yg_bearoff_board(b, (int) i);
        if (b[5])
            continue;
        q = yg_race_bg_row(b);
        for (s = 0; q && s < 2; s++) {
            unsigned long scale = s ? 1 : 36;

            for (j = 1 - s; j < 5; j++) {
                scale *= 36;
                rb[(924 * (size_t) s + i) * 5 + (size_t) j] = (float) q[j] / (float) scale;
            }
        }
    }
    for (i = 0; i < 4; i++) {
        dptr d, g;

        DO(p_alloc(&d, up[i].n)); DO(p_h2d(d, up[i].from, up[i].n));
        DO(p_getglob(&g, &n, module, up[i].name)); DO(p_h2d(g, &d, sizeof d));
    }
    free(os); free(rb); free(o6); free(ts);
    return 0;
}

int
yg_gs_init(int contexts, int S)
{
    static float pw[3][200][16], po[3][5][16], pt[3][24];
    static unsigned char mt[54264];
    static uint32_t combi[40][25];
    float beta[3][2];
    int hid[3], i, k, c;
    size_t n;
    dptr g;

    DO(p_getfn(&f_movegen, module, "movegen")); DO(p_getfn(&f_prune, module, "prune")); DO(p_getfn(&f_keep, module, "keep"));
    DO(p_getfn(&f_finish, module, "finish")); DO(p_getfn(&f_choose, module, "choose"));
    DO(p_getfn(&f_choosec, module, "choose_cube")); DO(p_getfn(&f_leaves, module, "leaves")); DO(p_getfn(&f_flat, module, "flat_leaves"));
    DO(p_getfn(&f_add, module, "add_up"));
    if (bearoff_tables())
        return -1;
    for (i = 0; i < 3; i++) {
        const float *w, *o, *a, *b;
        int cin;

        yg_net_shape(YG_NETP_RACE + i, &cin, &hid[i]);
        if (cin != 200 || (hid[i] != 8 && hid[i] != 16)) { err = "pruning net shape"; return -1; }
        yg_net_weights(YG_NETP_RACE + i, &w, &o, &a, &b, &beta[i][0], &beta[i][1]);
        for (k = 0; k < 200; k++)
            memcpy(pw[i][k], w + k * hid[i], (size_t) hid[i] * 4);
        for (k = 0; k < 5; k++) {
            memcpy(po[i][k], o + k * hid[i], (size_t) hid[i] * 4);
            pt[i][16 + k] = b[k];
        }
        memcpy(pt[i], a, (size_t) hid[i] * 4);
    }
    DO(p_alloc(&d_pw, sizeof pw)); DO(p_h2d(d_pw, pw, sizeof pw));
    DO(p_alloc(&d_po, sizeof po)); DO(p_h2d(d_po, po, sizeof po));
    DO(p_alloc(&d_pt, sizeof pt)); DO(p_h2d(d_pt, pt, sizeof pt));
    DO(p_getglob(&g, &n, module, "c_pbeta")); DO(p_h2d(g, beta, sizeof beta));
    DO(p_getglob(&g, &n, module, "c_phid")); DO(p_h2d(g, hid, sizeof hid));
    for (i = 0; i < 54264; i++)
        mt[i] = (unsigned char) yg_max_turns(i);
    for (i = 0; i < 40; i++)
        for (k = 0; k < 25; k++)
            combi[i][k] = Combination((unsigned) i + 1, (unsigned) k + 1);
    DO(p_getglob(&g, &n, module, "maxTurns")); DO(p_h2d(g, mt, sizeof mt));
    DO(p_getglob(&g, &n, module, "combi")); DO(p_h2d(g, combi, sizeof combi));
    for (c = 0; c < contexts && c < MAXGC; c++) {
        gctx *q = &gcs[c];
        const size_t T = (size_t) S * 21;

        q->S = S;
        q->maxP = (uint32_t) (T * 60);
        q->maxE = (uint32_t) (T * 48);
        DO(p_stream(&q->st, 0));
        DO(p_alloc(&q->nodes, (size_t) S * 28)); DO(p_alloc(&q->ws, T * GCAP * 32)); DO(p_alloc(&q->ws2, (size_t) OVERSLOTS * OVERCAP * 32));
        DO(p_alloc(&q->tasks, T * 16)); DO(p_alloc(&q->P, (size_t) q->maxP * 28)); DO(p_alloc(&q->E, (size_t) q->maxE * 28));
        DO(p_alloc(&q->score, (size_t) q->maxP * 4)); DO(p_alloc(&q->pcls, q->maxP)); DO(p_alloc(&q->out, (size_t) q->maxE * 20));
        DO(p_alloc(&q->cls, q->maxE)); DO(p_alloc(&q->esrc, (size_t) q->maxE * 2)); DO(p_alloc(&q->ct, sizeof(gctr))); DO(p_alloc(&q->over, T * 4));
        DO(p_alloc(&q->rows, T * 4 * (5 + CM_K))); DO(p_alloc(&q->sums, (size_t) S * 4 * (5 + CM_K))); DO(p_alloc(&q->rec, (size_t) CHUNK * RECSIZE));
        DO(p_alloc(&q->res, T * sizeof(yg_chosen)));
        DO(p_hostalloc((void **) &q->hct, sizeof(gctr), 0)); DO(p_hostalloc((void **) &q->hnodes, (size_t) S * 28, 0));
        DO(p_hostalloc((void **) &q->hrows, T * 4 * (5 + CM_K), 0));
        DO(p_hostalloc((void **) &q->hres, T * sizeof(yg_chosen), 0));
    }
    return 0;
}

/* YG_GPU_LAUNCHES set: each launch is waited for and the longest of each kernel kept (slower; for the timing only) */
static int launch_times = -1;
static struct { void *f; const char *name; double most, sum; long n; } launches[16];
static double gnow(void);
static void
launch_note(void *st, void *f, const char *name, double t)
{
    int i;

    p_sync(st);
    t = gnow() - t;
    for (i = 0; i < 15 && launches[i].f && launches[i].f != f; i++);
    launches[i].f = f;
    launches[i].name = name;
    launches[i].sum += t;
    launches[i].n++;
    if (t > launches[i].most)
        launches[i].most = t;
}

int
yg_launch(int i, const char **name, double *most, double *sum, long *n)
{
    *name = launches[i].name; *most = launches[i].most; *sum = launches[i].sum; *n = launches[i].n;
    return launches[i].f != NULL;
}

#define TIMED(f, what) do { double t_ = 0; if (launch_times < 0) launch_times = getenv("YG_GPU_LAUNCHES") != NULL; if (launch_times) { p_sync(q->st); t_ = gnow(); } what; if (launch_times) launch_note(q->st, f, #f, t_); } while (0)
#define RUN(f, count, per, ...) TIMED(f, RUN_(f, count, per, __VA_ARGS__))
#define RUN_(f, count, per, ...) do { void *a_[] = { __VA_ARGS__ }; DO(p_launch(f, (unsigned) (((count) + (per) - 1) / (per)), 1, 1, per, 1, 1, 0, q->st, a_, NULL)); } while (0)

static int
counters(gctx * q)
{
    DO(p_d2ha(q->hct, q->ct, sizeof(gctr), q->st));
    DO(p_sync(q->st));
    if (q->hct->fail) { err = "a list on the card is full"; return -2; }
    return 0;
}

static double
gnow(void)
{
    struct timespec ts;

    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

/* stop: 1 after generation, 2 after pruning; else all. The choices land in gcs[ci].hres: roll r of position i at r * N + i */
static int
level(int ci, const uint32_t * keys, int N, int stop, int cube)
{
    gctx *q = &gcs[ci];
    int T = 21 * N, zero = 0, o, r;
    dptr null = 0;
    double t0 = gnow(), t1, t2, t3;

    if (N > q->S) { err = "too many positions"; return -1; }
    memcpy(q->hnodes, keys, (size_t) N * 28);
    DO(p_h2da(q->nodes, q->hnodes, (size_t) N * 28, q->st));
    memset(q->hct, 0, sizeof(gctr));
    DO(p_h2da(q->ct, q->hct, sizeof(gctr), q->st));
    {
        int cap = GCAP;

        RUN(f_movegen, T, 128, &q->nodes, &N, &null, &T, &zero, &q->ws, &cap, &q->tasks, &q->P, &q->E, &q->ct, &q->over, &q->maxP, &q->maxE, &q->all);
        if ((r = counters(q)))
            return r;
        if (q->hct->nOver) {
            int total = (int) q->hct->nOver, cap2 = OVERCAP;

            for (o = 0; o < total; o += OVERSLOTS) {
                int m = total - o < OVERSLOTS ? total - o : OVERSLOTS;

                RUN(f_movegen, m, 128, &q->nodes, &N, &q->over, &m, &o, &q->ws2, &cap2, &q->tasks, &q->P, &q->E, &q->ct, &q->over, &q->maxP, &q->maxE, &q->all);
            }
            if ((r = counters(q)))
                return r;
            if ((int) q->hct->nOver != total) { err = "a roll (not a double) with more than 512 plays"; return -1; }
            yg_gs_stat.over += total;
        }
    }
    t1 = gnow();
    yg_gs_stat.t_gen += t1 - t0;
    yg_gs_stat.plays += q->hct->plays;
    yg_gs_stat.tasks += T;
    yg_gs_stat.pruned += q->hct->nP;
    if (stop == 1)
        return 0;
    {
        int nP = (int) q->hct->nP;
        if (nP) {
            RUN(f_prune, nP, 128, &q->P, &nP, &d_pw, &d_po, &d_pt, &d_e, &q->score, &q->pcls);
        }
        RUN(f_keep, T, 128, &q->tasks, &T, &q->P, &q->score, &q->pcls, &q->E, &q->esrc, &q->ct, &q->maxE);
        if ((r = counters(q)))
            return r;
        t2 = gnow();
        yg_gs_stat.t_prune += t2 - t1;
        if (stop == 2)
            return 0;
        {
            int nE = (int) q->hct->nE;

            yg_gs_stat.evals += nE;
            for (o = 0; o < nE; o += CHUNK) {
                int m = nE - o < CHUNK ? nE - o : CHUNK;
                dptr k = q->E + (dptr) o * 28, out = q->out + (dptr) o * 20, c = q->cls + (dptr) o;

                RUN(f_encode, m, 128, &k, &q->rec, &m);
                { void *a[] = { &q->rec, &d_hw, &d_ow, &d_th, &d_e, &out, &c, &m }; TIMED(f_net, DO(p_launch(f_net, (unsigned) (m + 7) / 8, 1, 1, 256, 1, 1, 0, q->st, a, NULL))); }
            }
            RUN(f_finish, nE, 128, &q->E, &nE, &q->out, &q->cls);
        }
        if (cube) {
            int width = 5 + cube_k;

            RUN(f_choosec, T, 128, &q->tasks, &T, &q->E, &q->out, &q->cls, &q->esrc, &q->res, &q->shallow);
            RUN(f_leaves, T, 128, &q->res, &T, &q->rows, &width, &q->shallow);
            if (cube == CUBE_LAST) {
                RUN(f_add, N, 128, &q->rows, &N, &width, &q->sums);
                DO(p_d2ha(q->hrows, q->sums, (size_t) N * 4 * (size_t) width, q->st));
            } else {
                DO(p_d2ha(q->hrows, q->rows, (size_t) T * 4 * (size_t) width, q->st));
                DO(p_d2ha(q->hres, q->res, (size_t) T * sizeof(yg_chosen), q->st));
            }
        } else {
            RUN(f_choose, T, 128, &q->tasks, &T, &q->E, &q->out, &q->cls, &q->esrc, &q->res);
            DO(p_d2ha(q->hres, q->res, (size_t) T * sizeof(yg_chosen), q->st));
        }
        DO(p_sync(q->st));
        t3 = gnow();
        yg_gs_stat.t_eval += t3 - t2;
    }
    return 0;
}

int yg_gs_level(int ci, const uint32_t * keys, int N, int stop) { return level(ci, keys, N, stop, 0); }

const yg_chosen *yg_gs_res(int ci) { return gcs[ci].hres; }

/* for the proof: the last level's lists */
int
yg_gs_lists(int ci, int T, gtask * tasks, uint32_t * P, float *score, uint32_t * E, uint16_t * esrc)
{
    gctx *q = &gcs[ci];
    const size_t nP = q->hct->nP, nE = q->hct->nE;

    DO(p_d2h(tasks, q->tasks, (size_t) T * 16));
    if (nP) { DO(p_d2h(P, q->P, nP * 28)); DO(p_d2h(score, q->score, nP * 4)); }
    if (nE) { DO(p_d2h(E, q->E, nE * 28)); DO(p_d2h(esrc, q->esrc, nE * 2)); }
    return 0;
}

static int
level_split(int ci, const uint32_t * keys, int N, yg_chosen * res)      /* res: roll r of position i at i * 21 + r; a full list halves the batch */
{
    int r = yg_gs_level(ci, keys, N, 0), i, k;

    if (r == -2 && N > 1) {
        int h = N / 2;

        yg_gs_stat.splits++;
        if ((r = level_split(ci, keys, h, res)))
            return r;
        return level_split(ci, keys + 7 * (long) h, N - h, res + 21 * (long) h);
    }
    if (r)
        return r;
    for (k = 0; k < 21; k++)
        for (i = 0; i < N; i++)
            res[21 * (long) i + k] = gcs[ci].hres[(long) k * N + i];
    return 0;
}

/* gnubg's cubeless n-ply evaluation (plies 1 or more) of n positions, the last ply in batches of S positions */
int
yg_gs_eval(int ci, const uint32_t * keys, int n, int plies, float (*out)[5])
{
    const int S = gcs[ci].S;
    yg_chosen *res = malloc((size_t) (n < S ? n : S) * 21 * sizeof *res);
    float (*val)[5] = malloc((size_t) S * 21 * sizeof *val);
    uint32_t *kids = malloc((size_t) S * 21 * 28);
    float (*kout)[5] = malloc((size_t) S * 21 * sizeof *kout);
    int *where = malloc((size_t) S * 21 * sizeof *where);
    int o, i, r = 0;

    for (o = 0; o < n && !r; o += S) {
        const int m = n - o < S ? n - o : S;
        int nk = 0;

        if ((r = level_split(ci, keys + 7 * (long) o, m, res)))
            break;
        for (i = 0; i < 21 * m; i++)
            if (plies > 1 && res[i].cls > 5) {
                memcpy(kids + 7 * (long) nk, res[i].key, 28);
                where[nk++] = i;
            } else
                memcpy(val[i], res[i].v, 20);
        if (nk) {
            r = yg_gs_eval(ci, kids, nk, plies - 1, kout);
            for (i = 0; i < nk; i++)
                memcpy(val[where[i]], kout[i], 20);
        }
        for (i = 0; i < m; i++) {
            yg_board b;
            int pc;

            yg_unpack(keys + 7 * (long) (o + i), b);
            pc = yg_classify(b);
            if (pc <= 5)
                yg_eval_db(b, pc, out[o + i]);
            else
                yg_reduce((const float (*)[5]) (val + 21 * (long) i), 1, out[o + i]);
        }
    }
    free(res); free(val); free(kids); free(kout); free(where);
    return r;
}

/* ---- with the cube ---- */
static cm_view cube_views[2];

/* views: the cube states as each side sees them when on roll; shallow: the depth asked for at the top is under two plies */
int
yg_gc_tables(const cm_view views[2], int shallow)
{
    size_t n;
    dptr g;

    if (views[0].k < 1 || views[0].k > CM_K) { err = "cube table"; return -1; }
    memcpy(cube_views, views, sizeof cube_views);
    cube_k = views[0].k;
    { int i; for (i = 0; i < MAXGC; i++) gcs[i].shallow = shallow; }
    DO(p_getglob(&g, &n, module, "g_views"));
    DO(p_h2d(g, views, sizeof cube_views));
    return 0;
}

#define KEYTURN(k) (((k)[6] >> 8) & 1)

/* a row as the side on roll has it once it may double */
static void
join_row(const uint32_t * key, float *row)
{
    const cm_view *w = &cube_views[KEYTURN(key)];
    float nd[CM_K];
    int s;

    memcpy(nd, row + 5, sizeof(float) * (size_t) w->k);
    for (s = 0; s < w->k; s++)
        if (w->s[s].dbl >= 0)
            row[5 + s] = cm_join(w, &w->s[s], nd[s], nd[w->s[s].dbl]);
}

static int
level_cube(int ci, const uint32_t * keys, int N, int last, yg_chosen * res, float *rows)
{
    const size_t width = (size_t) (5 + cube_k);
    int r = level(ci, keys, N, 0, last ? CUBE_LAST : CUBE_INNER), i, k;

    if (r == -2 && N > 1) {
        const int h = N / 2;

        yg_gs_stat.splits++;
        if ((r = level_cube(ci, keys, h, last, res, rows)))
            return r;
        return level_cube(ci, keys + 7 * (long) h, N - h, last, res ? res + 21 * (long) h : NULL, rows + width * (size_t) h * (last ? 1 : 21));
    }
    if (r)
        return r;
    if (last)
        memcpy(rows, gcs[ci].hrows, (size_t) N * width * 4);
    else
        for (k = 0; k < 21; k++)
            for (i = 0; i < N; i++) {
                res[21 * (long) i + k] = gcs[ci].hres[(long) k * N + i];
                memcpy(rows + width * (21 * (size_t) i + (size_t) k), gcs[ci].hrows + width * ((size_t) k * (size_t) N + (size_t) i), width * 4);
            }
    return 0;
}

/* positions as they stand */
static int
flat(int ci, const uint32_t * keys, int n, int raw, float *rows)
{
    gctx *q = &gcs[ci];
    int width = 5 + cube_k, o, p;
    const int cap = q->S * 21;

    for (p = 0; p < n; p += cap) {
        int m = n - p < cap ? n - p : cap;

        DO(p_h2d(q->E, keys + 7 * (size_t) p, (size_t) m * 28));
        for (o = 0; o < m; o += CHUNK) {
            int c = m - o < CHUNK ? m - o : CHUNK;
            dptr k = q->E + (dptr) o * 28, out = q->out + (dptr) o * 20, cl = q->cls + (dptr) o;

            RUN(f_encode, c, 128, &k, &q->rec, &c);
            { void *a[] = { &q->rec, &d_hw, &d_ow, &d_th, &d_e, &out, &cl, &c }; TIMED(f_net, DO(p_launch(f_net, (unsigned) (c + 7) / 8, 1, 1, 256, 1, 1, 0, q->st, a, NULL))); }
        }
        RUN(f_finish, m, 128, &q->E, &m, &q->out, &q->cls);
        RUN(f_flat, m, 128, &q->E, &q->out, &q->cls, &m, &q->rows, &width, &q->shallow, &raw);
        DO(p_d2ha(rows + (size_t) p * (size_t) width, q->rows, (size_t) m * 4 * (size_t) width, q->st));
        DO(p_sync(q->st));
    }
    return 0;
}

/* gnubg's cubeful evaluation of n positions: a row each of the five chances and every cube state's value, for the side on roll.
 * raw: before the side on roll may double (a cube decision's two numbers). The keys carry the turn and the cube (search.cu). */
int
yg_gc_eval(int ci, const uint32_t * keys, int n, int plies, int raw, float *out)
{
    const int S = gcs[ci].S, match = cube_views[0].match;
    const size_t width = (size_t) (5 + cube_k);
    int o, i, k, r = 0, r2, *where;
    yg_chosen *res;
    float *rows, *kout;
    uint32_t *kids;

    if (!plies)
        return flat(ci, keys, n, raw, out);
    {
        /* a position that ends the search (a finished game; money play in the two-sided database) is taken as it stands */
        uint32_t *on = malloc((size_t) n * 28), *end = malloc((size_t) n * 28);
        int *ion = malloc((size_t) n * sizeof(int)), *iend = malloc((size_t) n * sizeof(int)), non = 0, nend = 0;

        for (i = 0; i < n; i++) {
            yg_board b;
            int pc;

            yg_unpack(keys + 7 * (size_t) i, b);
            pc = yg_classify(b);
            if (pc == YG_OVER || (pc <= 5 && !match)) {
                memcpy(end + 7 * (size_t) nend, keys + 7 * (size_t) i, 28);
                iend[nend++] = i;
            } else {
                memcpy(on + 7 * (size_t) non, keys + 7 * (size_t) i, 28);
                ion[non++] = i;
            }
        }
        if (nend) {
            float *t = malloc((size_t) n * width * 4);

            r = flat(ci, end, nend, raw, t);
            for (i = 0; i < nend; i++)
                memcpy(out + width * (size_t) iend[i], t + width * (size_t) i, width * 4);
            if (!r && non) {
                r = yg_gc_eval(ci, on, non, plies, raw, t);
                for (i = 0; i < non; i++)
                    memcpy(out + width * (size_t) ion[i], t + width * (size_t) i, width * 4);
            }
            free(t);
        }
        free(on); free(end); free(ion); free(iend);
        if (nend)
            return r;
    }
    if (plies == 1) {
        for (o = 0; o < n && !r; o += S) {
            const int m = n - o < S ? n - o : S;

            r = level_cube(ci, keys + 7 * (size_t) o, m, 1, NULL, out + width * (size_t) o);
        }
        if (!raw)
            for (i = 0; i < n; i++)
                join_row(keys + 7 * (size_t) i, out + width * (size_t) i);
        return r;
    }
    i = n < S ? n : S;
    res = malloc((size_t) i * 21 * sizeof *res);
    rows = malloc((size_t) i * 21 * width * 4);
    kout = malloc((size_t) i * 21 * width * 4);
    kids = malloc((size_t) i * 21 * 28);
    where = malloc((size_t) i * 21 * sizeof *where);
    for (o = 0; o < n && !r; o += S) {
        const int m = n - o < S ? n - o : S;
        int nk = 0;

        if ((r = level_cube(ci, keys + 7 * (size_t) o, m, 0, res, rows)))
            break;
        for (i = 0; i < 21 * m; i++)
            if (res[i].cls != YG_OVER && (match || res[i].cls > 5)) {
                memcpy(kids + 7 * (size_t) nk, res[i].key, 28);
                where[nk++] = i;
            }
        if (nk && (r = yg_gc_eval(ci, kids, nk, plies - 1, 0, kout)))
            break;
        for (i = 0; i < nk; i++)
            memcpy(rows + width * (size_t) where[i], kout + width * (size_t) i, width * 4);
        for (i = 0; i < m; i++) {
            float *to = out + width * (size_t) (o + i), s[5 + CM_K];
            int a, b, j;

            memset(s, 0, sizeof s);
            for (a = 1, j = 0; a <= 6; a++)
                for (b = 1; b <= a; b++, j++)
                    for (k = 0; k < (int) width; k++)
                        s[k] += (a == b ? 1.0f : 2.0f) * rows[width * (21 * (size_t) i + (size_t) j) + (size_t) k];
            for (k = 0; k < (int) width; k++)
                s[k] *= 1.0f / 36.0f;
            to[0] = 1.0f - s[0];
            to[1] = s[3]; to[2] = s[4]; to[3] = s[1]; to[4] = s[2];
            for (k = 5; k < (int) width; k++)
                to[k] = match ? 1.0f - s[k] : -s[k];
            if (!raw)
                join_row(keys + 7 * (size_t) (o + i), to);
        }
    }
    r2 = r;
    free(res); free(rows); free(kout); free(kids); free(where);
    return r2;
}

/* ---- the play of a roll, through gnubg's move filter (FindnSaveBestMoves(), no play made to look at) ---- */
typedef struct { int accept, extra; float threshold; } yg_filter;
const yg_filter yg_filter_normal[4][4] = {      /* gnubg's MOVEFILTER_NORMAL: used for looks and rollouts */
    { { 0, 12, 0.24f } },
    { { 0, 12, 0.24f }, { 0, 6, 0.12f } },
    { { 0, 16, 0.32f }, { 0, 8, 0.16f }, { 0, 4, 0.06f } },
    { { 0, 16, 0.32f }, { 0, 12, 0.16f }, { 0, 6, 0.08f }, { 0, 4, 0.06f } }
};
typedef struct { float s, s2; int i, at; } scored;     /* at: where it stood before the sort, which keeps ties as they were (as gnubg's does) */

static int
by_score(const void *a, const void *b)
{
    const scored *x = a, *y = b;

    if (x->s != y->s)
        return x->s > y->s ? -1 : 1;
    if (x->s2 != y->s2)
        return x->s2 > y->s2 ? -1 : 1;
    return x->at - y->at;
}

/* n positions, each with its dice (the keys carry the turn and the cube): the position after the play chosen, the other side on roll, and the
 * play's equity for the side that plays. Its chances go unreported. evals: candidates evaluated, by ply. */
int
yg_gc_best(int ci, const uint32_t * keys, const unsigned char (*dice)[2], int n, int plies, uint32_t * after, float *score, long evals[5])
{
    const yg_filter *f = plies ? yg_filter_normal[plies < 4 ? plies - 1 : 3] : NULL;
    const size_t width = (size_t) (5 + cube_k);
    yg_board *mv = malloc(4096 * sizeof *mv);
    int *first = malloc((size_t) (n + 1) * sizeof(int)), *left = malloc((size_t) n * sizeof(int));
    unsigned char *done = calloc((size_t) n, 1);
    size_t cap = (size_t) n * 64 + 4096, tot = 0;
    uint32_t *kids = malloc(cap * 28), *ask;
    scored *sc;
    float *rows;
    int *who;
    int i, j, p, r = 0;

    for (i = 0; i < n; i++) {
        const uint32_t meta = (keys[7 * (size_t) i + 6] & 0xff00u) ^ 0x100u;
        yg_board b;
        int m;

        yg_unpack(keys + 7 * (size_t) i, b);
        m = yg_moves(b, dice[i][0], dice[i][1], mv, 4096);
        if (!m) {
            memcpy(mv[0], b, sizeof b);
            m = 1;
        }
        if (tot + 4096 > cap)
            kids = realloc(kids, (cap *= 2) * 28);
        first[i] = (int) tot;
        for (j = 0; j < m; j++) {
            unsigned int t[25];

            memcpy(t, mv[j][0], sizeof t);
            memcpy(mv[j][0], mv[j][1], sizeof t);
            memcpy(mv[j][1], t, sizeof t);
        }
        yg_pack((const yg_board *) mv, m, kids + 7 * tot);
        for (j = 0; j < m; j++)
            kids[7 * (tot + (size_t) j) + 6] |= meta;
        left[i] = m;
        tot += (size_t) m;
    }
    first[n] = (int) tot;
    sc = malloc(tot * sizeof *sc);
    ask = malloc(tot * 28);
    rows = malloc(tot * width * 4);
    who = malloc(tot * sizeof(int));
    for (i = 0; i < n; i++)
        for (j = first[i]; j < first[i + 1]; j++)
            sc[j].i = j;
    for (p = 0; p <= plies && !r; p++) {
        int na = 0;

        for (i = 0; i < n; i++)
            if (!done[i])
                for (j = 0; j < left[i]; j++) {
                    memcpy(ask + 7 * (size_t) na, kids + 7 * (size_t) sc[first[i] + j].i, 28);
                    who[na++] = first[i] + j;
                }
        if (!na)
            break;
        if (evals)
            evals[p < 4 ? p : 4] += na;
        if ((r = yg_gc_eval(ci, ask, na, p, 0, rows)))
            break;
        for (j = 0; j < na; j++) {
            const uint32_t *k = ask + 7 * (size_t) j;
            const int m = KEYTURN(k), st = (k[6] >> 9) & 15;
            const float *v = rows + width * (size_t) j, V = v[5 + st];
            scored *q = &sc[who[j]];

            if (cube_views[0].match) {
                q->s = cm_mwc2eq(1.0f - V, &cube_views[1 - m].s[st]);
                q->s2 = -cm_utility_match(v, &cube_views[m].s[st]);
            } else {
                q->s = -V;
                q->s2 = -cm_utility_me_money(v);
            }
        }
        for (i = 0; i < n; i++) {
            scored *q = sc + first[i];

            if (done[i])
                continue;
            for (j = 0; j < left[i]; j++)
                q[j].at = j;
            qsort(q, (size_t) left[i], sizeof *q, by_score);
            if (p < plies && p < 4) {
                int lim = f[p].accept + f[p].extra < left[i] ? f[p].accept + f[p].extra : left[i], c = f[p].accept < left[i] ? f[p].accept : left[i];

                while (c < lim && !(q[c].s < q[0].s - f[p].threshold))
                    c++;
                left[i] = c;
                if (c == 1 && f[p].accept != 1)
                    done[i] = 1;
            }
        }
    }
    for (i = 0; i < n && !r; i++) {
        memcpy(after + 7 * (size_t) i, kids + 7 * (size_t) sc[first[i]].i, 28);
        if (score)
            score[i] = sc[first[i]].s;
    }
    free(mv); free(first); free(left); free(done); free(kids); free(sc); free(ask); free(rows); free(who);
    return r;
}

void yg_gc_shallow(int shallow) { gcs[0].shallow = shallow; }

/* variance reduction's question: for each of n positions and 21 rolls, the best play at 0-ply (no pruning) evaluated at 1-ply (rows: roll r of position i at i * 21 + r) */
int
yg_gc_luck(int ci, const uint32_t * keys, int n, float *rows)
{
    const int S = gcs[ci].S;
    const size_t width = (size_t) (5 + cube_k);
    yg_chosen *res = malloc((size_t) S * 21 * sizeof *res);
    float *tmp = malloc((size_t) S * 21 * width * 4);
    uint32_t *kids = malloc((size_t) n * 21 * 28);
    int o, i, r = 0;

    for (o = 0; o < n && !r; o += S) {
        const int m = n - o < S ? n - o : S;

        gcs[ci].all = 1;
        r = level_cube(ci, keys + 7 * (size_t) o, m, 0, res, tmp);
        gcs[ci].all = 0;
        for (i = 0; i < 21 * m; i++)
            memcpy(kids + 7 * (21 * (size_t) o + (size_t) i), res[i].key, 28);
    }
    if (!r)
        r = yg_gc_eval(ci, kids, n * 21, 1, 0, rows);
    free(res); free(tmp); free(kids);
    return r;
}
