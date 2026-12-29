/* One level of gnubg's n-ply search on the GPU, everything on the card from boards to the chosen play: for each position and
 * each of the 21 rolls, the legal plays (gnubg's GenerateMoves(): the same plays in the same order, repeats removed), the
 * pruning net and gnubg's pruning (FindBestMoveInEval()), and, once kernel.cu's encode and net have answered the plays kept,
 * the play chosen. Added to kernel.cu by build_kernel.py. A "task" is one position and one roll; tasks of one roll lie
 * together so that neighbouring GPU threads do alike work.
 * The kernels fill two lists: P (plays to be pruned), E (plays to be evaluated).
 * With the cube, a key's last word also says (bits 8 to 15): 15 the cube counts, 8 whose turn it is (0 or 1), 9 to 12 the cube state its
 * plays are chosen for (cubemath.h). The turn passes to the other side with every play.
 * Derived from GNU Backgammon, GPL v3 or later. */

struct task { u32 off, n, eoff, en; };        /* off, n: its plays in P (n 0: none, they went straight to E); eoff, en: in E */
struct ctr { u32 nP, nE, unused, nOver, fail, plays, spare[2]; };

extern "C" { __device__ cm_view g_views[2]; }        /* the cube states, as each side sees them */
struct chosen { u32 key[7]; float v[5]; u32 cls, which; };

__device__ __forceinline__ u32 squeeze(u32 x) { x &= 0x11111111u; x = (x | x >> 3) & 0x03030303u; x = (x | x >> 6) & 0x000f000fu; return (x | x >> 12) & 0xffu; }
__device__ __forceinline__ u32 some8(u32 w) { return squeeze(w | w >> 1 | w >> 2 | w >> 3); }
__device__ __forceinline__ u32 two8(u32 w) { return squeeze(w >> 1 | w >> 2 | w >> 3); }
__device__ __forceinline__ u32 some24(const u32 *w) { return some8(w[0]) | some8(w[1]) << 8 | some8(w[2]) << 16; }
__device__ __forceinline__ u32 two24(const u32 *w) { return two8(w[0]) | two8(w[1]) << 8 | two8(w[2]) << 16; }
__device__ __forceinline__ int sum8(u32 w) { return (int) (((w & 0x0f0f0f0fu) + ((w >> 4) & 0x0f0f0f0fu)) * 0x01010101u >> 24); }
__device__ __forceinline__ u32 mirror24(u32 m) { return __brev(m) >> 8; }       /* a side's points in the other's numbering */
__device__ __forceinline__ bool packed_crashed(u32 w0, int tot)
{
    const u8 b[2] = { (u8) (w0 & 15), (u8) ((w0 >> 4) & 15) };

    return crashed(b, tot);
}

/* the class of a position from its key (as encode finds it) */
__device__ __forceinline__ int
key_class(const u32 *k, int *t0, int *t1)
{
    const u32 a1 = some24(k) | (u32) ((k[6] & 0xf0) != 0) << 24, a0 = some24(k + 3) | (u32) ((k[6] & 0x0f) != 0) << 24;
    const int n1 = sum8(k[0]) + sum8(k[1]) + sum8(k[2]) + (int) ((k[6] >> 4) & 15);
    const int n0 = sum8(k[3]) + sum8(k[4]) + sum8(k[5]) + (int) (k[6] & 15);

    *t0 = n0;
    *t1 = n1;
    if (!a0 || !a1)
        return C_OVER;
    const int b0 = 31 - __clz(a0), b1 = 31 - __clz(a1);

    if (b0 + b1 > 22)
        return packed_crashed(k[3], n0) || packed_crashed(k[0], n1) ? C_CRASHED : C_CONTACT;
    if (b0 < 6 && b1 < 6)
        return n0 <= 6 && n1 <= 6 ? C_BEAROFF2 : C_BEAROFF1;
    return C_RACE;
}

/* ---- the legal plays ---- */
typedef unsigned long long u64;
struct gen {
    u64 lo, hi, olo, ohi;       /* four bits a point: ours 0 to 15; 16 to 23 and the bar (24); the opponent's, its own numbering */
    u32 any, blot, block;       /* ours (bit 24 the bar); the opponent's blots and points in our numbering */
    u32 next;                   /* the turn-and-cube bits of the position after the play */
};

__device__ __forceinline__ void
gen_start(gen & g, const u32 *key)
{
    g.lo = key[0] | (u64) key[1] << 32;
    g.hi = key[2] | (u64) ((key[6] >> 4) & 15) << 32;
    g.olo = key[3] | (u64) key[4] << 32;
    g.ohi = key[5] | (u64) (key[6] & 15) << 32;
    g.any = some24(key) | (u32) ((key[6] & 0xf0) != 0) << 24;
    g.next = key[6] & 0x8000u ? (key[6] & 0xff00u) ^ 0x100u : 0;
    const u32 p = two24(key + 3);

    g.block = mirror24(p);
    g.blot = mirror24(some24(key + 3) & ~p);
}

__device__ __forceinline__ u32
legal_from(const gen & g, int die, int iPip)
{
    if (g.any >> 24)
        return (g.block >> (24 - die)) & 1 ? 0 : 1u << 24;
    u32 c = g.any & ~(g.block << die) & ~((1u << die) - 1);

    if (!(g.any >> 6) && g.any) {
        const int back = 31 - __clz(g.any);

        c |= g.any & (1u << (die - 1));
        if (back < die)
            c |= 1u << back;
    }
    return c & ((2u << iPip) - 1);
}

__device__ __forceinline__ void put(u64 & lo, u64 & hi, int at, u64 by)
{
    if (at < 16)
        lo += by << (4 * at);
    else
        hi += by << (4 * (at - 16));
}
__device__ __forceinline__ u32 count_at(u64 lo, u64 hi, int at) { return (u32) ((at < 16 ? lo >> (4 * at) : hi >> (4 * (at - 16))) & 15); }

__device__ __forceinline__ bool     /* true: it hit */
play_one(gen & g, int src, int die)
{
    const int dest = src - die;
    bool hit = false;

    put(g.lo, g.hi, src, ~0ull);        /* one fewer */
    if (!count_at(g.lo, g.hi, src))
        g.any &= ~(1u << src);
    if (dest >= 0) {
        if ((g.blot >> dest) & 1) {
            hit = true;
            g.blot &= ~(1u << dest);
            put(g.olo, g.ohi, 23 - dest, ~0ull);
            g.ohi += 1ull << 32;
        }
        put(g.lo, g.hi, dest, 1ull);
        g.any |= 1u << dest;
    }
    return hit;
}

__device__ __forceinline__ void
take_back(gen & g, int src, int die, bool hit)
{
    const int dest = src - die;

    if (dest >= 0) {
        put(g.lo, g.hi, dest, ~0ull);
        if (!count_at(g.lo, g.hi, dest))
            g.any &= ~(1u << dest);
        if (hit) {
            g.blot |= 1u << dest;
            put(g.olo, g.ohi, 23 - dest, 1ull);
            g.ohi -= 1ull << 32;
        }
    }
    put(g.lo, g.hi, src, 1ull);
    g.any |= 1u << src;
}

/* every whole play of the dice in the order gnubg's GenerateMovesSub() comes to them: save(g, chequers moved, pips) */
template <class Save> __device__ __forceinline__ void
all_plays(gen & g, int d0, int d1, Save & save)
{
    const bool dbl = d0 == d1;
    const int nd = dbl ? 4 : 2;

    for (int pass = 0; pass < (dbl ? 1 : 2); pass++) {
        const int first = pass ? d1 : d0, second = pass ? d0 : d1;
        u32 c[4], srcs = 0, hits = 0;
        int depth = 0;

        c[0] = legal_from(g, first, 23);
        if (!c[0])
            continue;
        for (;;) {
            const int die = depth & 1 ? second : first;

            if (!c[depth]) {
                if (--depth < 0)
                    break;
                take_back(g, (srcs >> (5 * depth)) & 31, depth & 1 ? second : first, (hits >> depth) & 1);
                continue;
            }
            const int s = 31 - __clz(c[depth]);

            c[depth] ^= 1u << s;
            const bool hit = play_one(g, s, die);

            if (depth + 1 < nd) {
                const u32 next = legal_from(g, depth & 1 ? first : second, dbl && s != 24 ? s : 23);

                if (next) {
                    srcs = (srcs & ~(31u << (5 * depth))) | (u32) s << (5 * depth);
                    hits = (hits & ~(1u << depth)) | (u32) hit << depth;
                    c[++depth] = next;
                    continue;
                }
            }
            save(g, depth + 1, dbl ? (depth + 1) * d0 : depth ? d0 + d1 : first);
            take_back(g, s, die, hit);
        }
    }
}

__device__ __forceinline__ void
write_key(u32 *q, const gen & g)        /* the other side on roll */
{
    q[0] = (u32) g.olo; q[1] = (u32) (g.olo >> 32); q[2] = (u32) g.ohi;
    q[3] = (u32) g.lo; q[4] = (u32) (g.lo >> 32); q[5] = (u32) g.hi;
    q[6] = (u32) (g.hi >> 32) | (u32) (g.ohi >> 32) << 4 | g.next;
}

/* A double's plays never repeat: the chequers are moved from the back forward, so a play is the list of points moved from, and
 * two lists that differ leave different positions. So they are counted, room is taken, and they are written. */
struct count_double {
    int most, n;
    __device__ __forceinline__ void operator()(const gen &, int moves, int)
    {
        if (moves > most) {
            most = moves;
            n = 0;
        }
        n += moves == most;
    }
};
struct write_double {
    int most;
    u32 *to;
    __device__ __forceinline__ void operator()(const gen & g, int moves, int)
    {
        if (moves == most) {
            write_key(to, g);
            to += 7;
        }
    }
};
/* Other rolls: gnubg's SaveMoves(). ws: cap signatures, then cap keys of 7 words. n -1: more than cap. */
struct save_other {
    u32 *ws;
    int cap, n, maxMoves, maxPips;
    __device__ __forceinline__ void operator()(const gen & g, int moves, int pips)
    {
        if (n < 0 || moves < maxMoves || pips < maxPips)
            return;
        if (moves > maxMoves || pips > maxPips)
            n = 0;
        maxMoves = moves;
        maxPips = pips;
        u32 k[7];
        u32 sig;

        write_key(k, g);
        sig = k[3] * 0x9e3779b1u;
        sig = (sig ^ sig >> 15 ^ k[4]) * 0x85ebca77u;
        sig = (sig ^ sig >> 13 ^ k[5]) * 0xc2b2ae3du;
        sig = (sig ^ sig >> 16 ^ k[0]) * 0x27d4eb2fu;
        sig = (sig ^ sig >> 15 ^ k[1]) * 0x165667b1u;
        sig = (sig ^ sig >> 14 ^ k[2] ^ k[6] << 8) * 0x9e3779b1u;
        for (int i = 0; i < n; i++)
            if (ws[i] == sig) {
                const u32 *q = ws + cap + 7 * i;

                if (q[3] == k[3] && q[4] == k[4] && q[5] == k[5] && q[0] == k[0] && q[1] == k[1] && q[2] == k[2] && q[6] == k[6])
                    return;
            }
        if (n == cap) {
            n = -1;
            return;
        }
        ws[n] = sig;
        for (int i = 0; i < 7; i++)
            ws[cap + 7 * n + i] = k[i];
        n++;
    }
};

__device__ __forceinline__ int floor_log2(u32 n) { return 31 - __clz(n); }

/* list: the tasks to do (0: base .. base + count - 1). More plays than cap: the task goes to the list `over`. */
extern "C" __global__ void
movegen(const u32 *nodes, int N, const u32 *list, int count, int base, u32 *wsAll, int cap, task *tasks, u32 *P, u32 *E, ctr *ct, u32 *over, u32 maxP, u32 maxE, int all)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= count)
        return;
    const u32 t = list ? list[base + i] : (u32) (base + i);
    const int r = t / N, node = t % N;
    int d0 = 1, rr = r;

    while (rr >= d0)
        rr -= d0++;
    const int d1 = rr + 1;
    u32 *ws = wsAll + (size_t) i * 8 * cap;
    u32 key[7];
    gen g;
    int n, most = 0;

    for (int k = 0; k < 7; k++)
        key[k] = nodes[7 * node + k];
    gen_start(g, key);
    if (d0 == d1) {
        count_double c = { 0, 0 };

        all_plays(g, d0, d1, c);
        n = c.n;
        most = c.most;
    } else {
        save_other s = { ws, cap, 0, 0, 0 };

        all_plays(g, d0, d1, s);
        n = s.n;
        if (n < 0) {
            over[atomicAdd(&ct->nOver, 1u)] = t;
            return;
        }
    }
    const bool none = n == 0;

    if (none)
        n = 1;
    else
        atomicAdd(&ct->plays, (u32) n);
    task *q = tasks + t;
    const bool prune = !all && n > 1 && n > 5 + floor_log2((u32) n);     /* all: no pruning (a rollout's luck) */
    const u32 at = atomicAdd(prune ? &ct->nP : &ct->nE, (u32) n);

    if (at + n > (prune ? maxP : maxE)) {
        atomicAdd(&ct->fail, 1u);
        return;
    }
    u32 *dst = (prune ? P : E) + (size_t) at * 7;

    q->off = at;
    q->n = prune ? n : 0;
    q->eoff = at;
    q->en = prune ? 0 : n;
    if (none)
        write_key(dst, g);      /* no legal play: the same position, the other side on roll */
    else if (d0 == d1) {
        write_double w = { most, dst };

        all_plays(g, d0, d1, w);
    } else
        for (int m = 0; m < 7 * n; m++)
            dst[m] = ws[cap + m];
}

/* ---- after a net: gnubg's corrections ---- */
extern "C" { __device__ u8 maxTurns[54264]; __device__ u32 combi[40 * 25]; }   /* MaxTurns() of every one-sided bearoff position */

__device__ __forceinline__ u32
bearoff_id(u32 w0)              /* gnubg's PositionBearoff() of six points, fifteen chequers */
{
    int j = 5;
    u32 bits;

    for (int i = 0; i < 6; i++)
        j += (w0 >> (4 * i)) & 15;
    bits = 1u << j;
    for (int i = 0; i < 5; i++) {
        j -= ((w0 >> (4 * i)) & 15) + 1;
        bits |= 1u << j;
    }
    int n = 21, r = 6;
    u32 id = 0;

    while (n != r) {
        if (bits & (1u << (n - 1))) {
            id += n - 1 >= 1 && r >= 1 ? combi[(n - 2) * 25 + r - 1] : 0;
            r--;
        }
        n--;
        if (r == 0)
            break;
    }
    return id;
}

__device__ __forceinline__ void
bound(float *v, bool noise)
{
    float lose;

    if (v[1] > v[0])
        v[1] = v[0];
    lose = 1.0f - v[0];
    if (v[3] > lose)
        v[3] = lose;
    if (v[2] > v[1])
        v[2] = v[1];
    if (v[4] > v[3])
        v[4] = v[3];
    if (noise)
        for (int k = 1; k < 5; k++)
            if (v[k] < 1 / 10000.0f)
                v[k] = 0.0f;
}

/* ---- the bearoff databases, unpacked by the CPU (gpu_search.inc) ----
 * t_os: the one-sided one, 64 floats a position: chance of being off in 0 .. 31 rolls, then of having saved the gammon;
 * t_os6: its first eight rolls as the file's whole numbers; t_ts: the two-sided one, four a pair;
 * t_rbg: raceBGprob()'s bgp[j] / scale, by side and the other side's few chequers */
extern "C" { __device__ const float *t_os; __device__ const u16 *t_os6; __device__ const u16 *t_ts; __device__ const float *t_rbg; }

/* sum over i, and j from i + d, of a[i] b[j], the 32 of each added in fours as the reference build's BearoffEvalOneSided() does */
__device__ float
os_sum(const float *a, const float *b, int d)
{
    float r = 0.0f;

    for (int i = 0; i < 32 - d; i++) {
        const float p = a[i];
        const int len = 32 - d - i;
        int j = i + d;

        if (p == 0.0f)
            continue;
        if (len >= 4) {
            float x0 = b[j] * p, x1 = b[j + 1] * p, x2 = b[j + 2] * p, x3 = b[j + 3] * p;

            for (j += 4; j + 4 <= 32; j += 4) {
                x0 += b[j] * p;
                x1 += b[j + 1] * p;
                x2 += b[j + 2] * p;
                x3 += b[j + 3] * p;
            }
            r += (x3 + x1) + (x2 + x0);
        }
        for (; j < 32; j++)
            r += b[j] * p;
    }
    return r;
}

__device__ __forceinline__ void
one_sided(const u32 *k, int t0, int t1, float *v)
{
    const float *a = t_os + 64 * (size_t) bearoff_id(k[0]), *b = t_os + 64 * (size_t) bearoff_id(k[3]);

    v[0] = os_sum(a, b, 0);
    v[1] = v[2] = v[3] = v[4] = 0.0f;
    if (t0 == 15 || t1 == 15) {
        v[1] = os_sum(a, b + 32, 0);
        v[3] = os_sum(b, a + 32, 1);
    }
}

__device__ __forceinline__ void
two_sided(const u32 *k, float *eq)
{
    const u16 *q = t_ts + 4 * ((size_t) bearoff_id(k[0]) * 924 + bearoff_id(k[3]));

    for (int i = 0; i < 4; i++)
        eq[i] = (float) q[i] * (1.0f / 32767.5f) - 1.0f;
}

/* raceBGprob(), once a count of pips has not ruled a backgammon out. home: the six home points of the side that may win it;
 * x: the other side's chequers there, from that side's 19 point on */
__device__ float
race_bg(u32 home, u32 x, int side)
{
    const u32 few = bearoff_id(x), id = bearoff_id(home);
    const int tot = (x & 15) + ((x >> 4) & 15) + ((x >> 8) & 15) + ((x >> 12) & 15) + ((x >> 16) & 15);
    float p;

    if (tot <= 6) {
        const float *q = t_rbg + (924 * side + few) * 5;
        const u16 *a = t_os6 + 8 * (size_t) id;
        u32 sum = a[1];

        p = q[1 - side] * (float) sum;
        for (int j = 2 - side; j < 5; j++) {
            sum += a[j + side];
            p = q[j] * (float) sum + p;
        }
        p *= 1.0f / 65535.0f;
    } else {
        const float *h = t_os + 64 * (size_t) id, *o = t_os + 64 * (size_t) few;

        p = side ? os_sum(h, o, 0) : 1.0f - os_sum(o, h, 0);
    }
    return p < 1.0f ? p : 1.0f;
}

/* SanityCheckFull() of a race. EvalRaceBG() first. */
__device__ void
race_check(const u32 *k, int t0, int t1, float *v)
{
    const u32 *w[2] = { k + 3, k };
    const int tot[2] = { t0, t1 };
    int back[2], cross[2], gcross[2], turns[2], home[2];
    bool behind[2];

    for (int j = 0; j < 2; j++) {
        const int q0 = sum8(w[j][0] & 0x00ffffffu), q1 = sum8(w[j][0] & 0xff000000u) + sum8(w[j][1] & 0x0000ffffu);
        const int q2 = sum8(w[j][1] & 0xffff0000u) + sum8(w[j][2] & 0x000000ffu), q3 = sum8(w[j][2] & 0xffffff00u);

        home[j] = q0;
        behind[j] = tot[j] == 15 && q3;
        back[j] = 31 - __clz(some24(w[j]));
        cross[j] = q0 + 2 * q1 + 3 * q2 + 4 * q3;
        gcross[j] = 1 + q1 + 2 * q2 + 3 * q3;
        turns[j] = back[j] < 6 ? maxTurns[bearoff_id(w[j][0])] : cross[j] * 2;
    }
    if (behind[0] || behind[1]) {
        /* EvalRaceBG(): a backgammon may be won. Where a count of pips rules it out, as raceBGprob() first tries, its chance is 0 */
        const int side = behind[0] ? 1 : 0;
        const u32 x = w[1 - side][2] >> 8;      /* the other side's points 19 to 24 */
        const int pips = (int) ((x & 15) + 2 * ((x >> 4) & 15) + 3 * ((x >> 8) & 15) + 4 * ((x >> 12) & 15) + 5 * ((x >> 16) & 15));

        float pr = 0.0f;

        if ((home[side] + 3) / 4 - side <= (pips + 2) / 3)
            pr = race_bg(w[side][0] & 0xffffffu, x, side);
        v[side ? 2 : 4] = pr > 0.0f ? pr : 0.0f;
        if (pr > 0.0f && v[side ? 1 : 3] < pr)
            v[side ? 1 : 3] = pr;
    }
    if (!turns[1])
        turns[1] = 1;
    if (cross[0] > 4 * (turns[1] - 1))
        v[0] = 1.0f;
    if (t0 < 15)
        v[1] = v[2] = 0.0f;
    else {
        if (cross[1] > 8 * gcross[0])
            v[1] = 0.0f;
        else if (gcross[0] > 4 * (turns[1] - 1))
            v[1] = 1.0f;
        if (back[0] < 18)
            v[2] = 0.0f;
    }
    if (cross[1] > 4 * turns[0])
        v[0] = 0.0f;
    if (t1 < 15)
        v[3] = v[4] = 0.0f;
    else {
        if (cross[0] > 8 * gcross[1] - 4)
            v[3] = 0.0f;
        else if (gcross[1] > 4 * turns[0])
            v[3] = 1.0f;
        if (back[1] < 18)
            v[4] = 0.0f;
    }
    bound(v, false);
}

__device__ __forceinline__ float
utility(const float *v)         /* gnubg's UtilityME() for money, in the order its build adds */
{
    return ((v[0] + v[0]) - v[3] - v[4]) + ((v[1] + v[2]) - 1.0f);
}

/* ---- the pruning net: one GPU thread a play ----
 * pw: [net][200][16]; po: [net][5][16]; pt: [net][16 middle, 8 output] (a net of 8 middle nodes has its rows padded) */
extern "C" { __constant__ float c_pbeta[3][2]; __constant__ int c_phid[3]; }

extern "C" __global__ void
prune(const u32 *P, int count, const float4 *pw, const float *po, const float *pt, const float *etab, float *score, u8 *pcls)
{
    const int p = blockIdx.x * blockDim.x + threadIdx.x;

    if (p >= count)
        return;
    u32 k[7];
    int t0, t1;

    for (int i = 0; i < 7; i++)
        k[i] = P[7 * (size_t) p + i];
    const int cls = key_class(k, &t0, &t1);

    pcls[p] = (u8) cls;
    if (cls < C_RACE)
        return;
    const int nn = cls - C_RACE;
    const float4 *w = pw + nn * 800, *th = (const float4 *) (pt + nn * 24);
    float4 a0 = th[0], a1 = th[1], a2 = th[2], a3 = th[3];

#define ADD(idx) do { const float4 *q_ = w + 4 * (idx); const float4 x0 = q_[0], x1 = q_[1], x2 = q_[2], x3 = q_[3]; \
        a0.x += x0.x; a0.y += x0.y; a0.z += x0.z; a0.w += x0.w; a1.x += x1.x; a1.y += x1.y; a1.z += x1.z; a1.w += x1.w; \
        a2.x += x2.x; a2.y += x2.y; a2.z += x2.z; a2.w += x2.w; a3.x += x3.x; a3.y += x3.y; a3.z += x3.z; a3.w += x3.w; } while (0)
#define ADDS(idx, s) do { const float4 *q_ = w + 4 * (idx); const float s_ = (s); const float4 x0 = q_[0], x1 = q_[1], x2 = q_[2], x3 = q_[3]; \
        a0.x += x0.x * s_; a0.y += x0.y * s_; a0.z += x0.z * s_; a0.w += x0.w * s_; a1.x += x1.x * s_; a1.y += x1.y * s_; a1.z += x1.z * s_; a1.w += x1.w * s_; \
        a2.x += x2.x * s_; a2.y += x2.y * s_; a2.z += x2.z * s_; a2.w += x2.w * s_; a3.x += x3.x * s_; a3.y += x3.y * s_; a3.z += x3.z * s_; a3.w += x3.w * s_; } while (0)
    for (int j = 0; j < 2; j++) {
        const u32 *b = j ? k : k + 3;
        const int bar = j ? (k[6] >> 4) & 15 : k[6] & 15;

        for (int word = 0; word < 3; word++)
            for (u32 x = b[word]; x;) {
                const int s = (__ffs(x) - 1) >> 2, nc = (x >> (4 * s)) & 15, at = 100 * j + 4 * (8 * word + s);

                x &= ~(15u << (4 * s));
                ADD(at + (nc < 3 ? nc - 1 : 2));
                if (nc > 3)
                    ADDS(at + 3, 0.5f * (float) (nc - 3));
            }
        for (int i = 0; i < 3 && i < bar; i++)
            ADD(100 * j + 96 + i);
        if (bar > 3)
            ADDS(100 * j + 99, 0.5f * (float) (bar - 3));
    }
    float h[16], v[5];
    const float s = -c_pbeta[nn][0];
    const int nh = c_phid[nn];

    h[0] = node_sigmoid(a0.x * s, etab); h[1] = node_sigmoid(a0.y * s, etab); h[2] = node_sigmoid(a0.z * s, etab); h[3] = node_sigmoid(a0.w * s, etab);
    h[4] = node_sigmoid(a1.x * s, etab); h[5] = node_sigmoid(a1.y * s, etab); h[6] = node_sigmoid(a1.z * s, etab); h[7] = node_sigmoid(a1.w * s, etab);
    h[8] = node_sigmoid(a2.x * s, etab); h[9] = node_sigmoid(a2.y * s, etab); h[10] = node_sigmoid(a2.z * s, etab); h[11] = node_sigmoid(a2.w * s, etab);
    h[12] = node_sigmoid(a3.x * s, etab); h[13] = node_sigmoid(a3.y * s, etab); h[14] = node_sigmoid(a3.z * s, etab); h[15] = node_sigmoid(a3.w * s, etab);
    for (int o = 0; o < 5; o++) {
        const float *q = po + nn * 80 + 16 * o;
        float m[8];

        for (int i = 0; i < 8; i++) {
            m[i] = h[i] * q[i];
            if (nh > 8)
                m[i] += h[8 + i] * q[8 + i];
        }
        v[o] = out_sigmoid(-c_pbeta[nn][1] * (((m[0] + m[1]) + (m[2] + m[3])) + ((m[4] + m[5]) + (m[6] + m[7])) + pt[nn * 24 + 16 + o]), etab);
    }
    if (nn) {
        if (t0 < 15)
            v[1] = v[2] = 0.0f;
        if (t1 < 15)
            v[3] = v[4] = 0.0f;
        bound(v, true);
    } else
        race_check(k, t0, t1, v);
    score[p] = (k[6] & 0x8000u) && g_views[0].match ? cm_utility_match(v, &g_views[(k[6] >> 8) & 1].s[(k[6] >> 9) & 15]) : utility(v);
}

/* ---- gnubg's pruning: which plays of a task are kept, in which order ---- */
extern "C" __global__ void
keep(task *tasks, int ntasks, const u32 *P, const float *score, const u8 *pcls, u32 *E, u16 *esrc, ctr *ct, u32 maxE)
{
    const int t = blockIdx.x * blockDim.x + threadIdx.x;

    if (t >= ntasks)
        return;
    task *q = tasks + t;
    const int n = q->n;

    if (!n) {
        for (u32 i = 0; i < q->en; i++)
            esrc[q->eoff + i] = (u16) i;
        return;
    }
    const int first = pcls[q->off];
    bool same = first >= C_RACE;

    for (int i = 1; i < n && same; i++)
        same = pcls[q->off + i] == first;
    const int prune_moves = 5 + floor_log2((u32) n), m = same ? prune_moves : n;
    const u32 at = atomicAdd(&ct->nE, (u32) m);

    if (at + m > maxE) {
        atomicAdd(&ct->fail, 1u);
        return;
    }
    u16 kept[16];

    if (same) {
        const float *s = score + q->off;

        for (int i = 0; i < n; i++) {
            if (i < prune_moves) {
                kept[i] = (u16) i;
                if (s[i] > s[kept[0]]) {
                    kept[i] = kept[0];
                    kept[0] = (u16) i;
                }
            } else if (s[i] < s[kept[0]]) {
                int mm = 0;

                kept[0] = (u16) i;
                for (int k = 1; k < prune_moves; k++)
                    if (s[kept[k]] > s[kept[mm]])
                        mm = k;
                kept[0] = kept[mm];
                kept[mm] = (u16) i;
            }
        }
    }
    for (int i = 0; i < m; i++) {
        const u32 from = same ? kept[i] : i;

        for (int k = 0; k < 7; k++)
            E[7 * (size_t) (at + i) + k] = P[7 * (size_t) (q->off + from) + k];
        esrc[at + i] = (u16) from;
    }
    q->eoff = at;
    q->en = m;
}

/* what kernel.cu's net leaves unfinished: races, finished games, the bearoff databases */
extern "C" __global__ void
finish(const u32 *E, int count, float *out, const u8 *cls)
{
    const int p = blockIdx.x * blockDim.x + threadIdx.x;

    if (p >= count || cls[p] > C_RACE)
        return;
    u32 k[7];
    float v[5] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
    int t0, t1;

    for (int i = 0; i < 7; i++)
        k[i] = E[7 * (size_t) p + i];
    key_class(k, &t0, &t1);
    if (cls[p] == C_RACE) {
        for (int i = 0; i < 5; i++)
            v[i] = out[5 * (size_t) p + i];
        race_check(k, t0, t1, v);
    } else if (cls[p] == C_OVER) {
        if (!t0) {              /* the other side has no chequer left: lost */
            if (t1 == 15) {
                v[3] = 1.0f;
                if ((k[2] & 0xffffff00u) || (k[6] & 0xf0))
                    v[4] = 1.0f;
            }
        } else {
            v[0] = 1.0f;
            if (t0 == 15) {
                v[1] = 1.0f;
                if ((k[5] & 0xffffff00u) || (k[6] & 0x0f))
                    v[2] = 1.0f;
            }
        }
    } else if (cls[p] == C_BEAROFF1)
        one_sided(k, t0, t1, v);
    else {
        float eq[4];

        two_sided(k, eq);
        v[0] = k[6] & 0x8000u ? (eq[0] + 1.0f) * 0.5f : eq[0] * 0.5f + 0.5f;
    }
    for (int i = 0; i < 5; i++)
        out[5 * (size_t) p + i] = v[i];
}

extern "C" __global__ void
choose(const task *tasks, int ntasks, const u32 *E, const float *out, const u8 *cls, const u16 *esrc, chosen *res)
{
    const int t = blockIdx.x * blockDim.x + threadIdx.x;

    if (t >= ntasks)
        return;
    const task q = tasks[t];
    float best = -99999.9f;
    u32 b = q.eoff;

    for (u32 i = q.eoff; i < q.eoff + q.en; i++) {
        const float s = -utility(out + 5 * (size_t) i);

        if (s > best) {
            best = s;
            b = i;
        }
    }
    chosen *r = res + t;

    for (int k = 0; k < 7; k++)
        r->key[k] = E[7 * (size_t) b + k];
    for (int k = 0; k < 5; k++)
        r->v[k] = out[5 * (size_t) b + k];
    r->cls = cls[b];
    r->which = esrc[b];
}

/* ---- with the cube ---- */
__device__ __forceinline__ float
efficiency(const u32 *k, int cls, int shallow)  /* EvalEfficiency(); shallow: fewer than two plies asked for at the top */
{
    if (cls == C_RACE) {
        int pips = 0;

        for (int i = 0; i < 24; i++)
            pips += (i + 1) * ((k[i >> 3] >> (4 * (i & 7))) & 15);
        const float e = (float) pips * (shallow ? 0.00250f : 0.00125f) + (shallow ? 0.60f : 0.55f), most = shallow ? 0.8f : 0.7f;

        return e > most ? most : e < 0.6f ? 0.6f : e;
    }
    if (cls >= C_CRASHED)
        return shallow ? 0.76f : 0.68f;
    return cls == C_OVER ? 0.0f : 0.6f;
}

/* the play chosen with the cube: the best cubeful equity, then the best cubeless one */
extern "C" __global__ void
choose_cube(const task *tasks, int ntasks, const u32 *E, const float *out, const u8 *cls, const u16 *esrc, chosen *res, int shallow)
{
    const int t = blockIdx.x * blockDim.x + threadIdx.x;

    if (t >= ntasks)
        return;
    const task q = tasks[t];
    float best = -99999.9f, best2 = 0.0f;
    u32 b = q.eoff;

    if (q.en > 1)
        for (u32 i = q.eoff; i < q.eoff + q.en; i++) {
            u32 k[7];
            float eq[4], s, s2;
            const float *v = out + 5 * (size_t) i;

            for (int j = 0; j < 7; j++)
                k[j] = E[7 * (size_t) i + j];
            const int m = (k[6] >> 8) & 1, st = (k[6] >> 9) & 15;
            const bool ts = cls[i] == C_BEAROFF2;

            if (ts)
                two_sided(k, eq);
            const float V = cm_leaf(&g_views[m], st, v, efficiency(k, cls[i], shallow), ts ? eq : 0);

            if (g_views[m].match) {
                s = cm_mwc2eq(1.0f - V, &g_views[1 - m].s[st]);
                s2 = -cm_utility_match(v, &g_views[m].s[st]);
            } else {
                s = -V;
                s2 = -cm_utility_me_money(v);
            }
            if (s > best || (s == best && s2 > best2)) {
                best = s;
                best2 = s2;
                b = i;
            }
        }
    chosen *r = res + t;

    for (int k = 0; k < 7; k++)
        r->key[k] = E[7 * (size_t) b + k];
    for (int k = 0; k < 5; k++)
        r->v[k] = out[5 * (size_t) b + k];
    r->cls = cls[b];
    r->which = esrc[b];
}

/* a row of a position's values: the five chances, then the cubeful value for each cube state (raw: before the side on roll may double) */
__device__ __forceinline__ void
leaf_row(const u32 *k, const float *v, int cls, int shallow, int raw, float *row)
{
    const cm_view *w = &g_views[(k[6] >> 8) & 1];
    const float x = efficiency(k, cls, shallow);
    float eq[4], nd[CM_K];
    const bool ts = cls == C_BEAROFF2;

    if (ts)
        two_sided(k, eq);
    for (int i = 0; i < 5; i++)
        row[i] = v[i];
    for (int s = 0; s < w->k; s++)
        nd[s] = cm_nodouble(w, &w->s[s], v, x, ts ? eq : 0);
    for (int s = 0; s < w->k; s++)
        row[5 + s] = raw || w->s[s].dbl < 0 ? nd[s] : cm_join(w, &w->s[s], nd[s], nd[w->s[s].dbl]);
}

extern "C" __global__ void
leaves(const chosen *res, int count, float *rows, int width, int shallow)
{
    const int t = blockIdx.x * blockDim.x + threadIdx.x;

    if (t < count) {
        const chosen q = res[t];

        leaf_row(q.key, q.v, (int) q.cls, shallow, 0, rows + (size_t) t * width);
    }
}

/* positions evaluated as they stand (no roll played): both kinds of row */
extern "C" __global__ void
flat_leaves(const u32 *E, const float *out, const u8 *cls, int count, float *rows, int width, int shallow, int raw)
{
    const int t = blockIdx.x * blockDim.x + threadIdx.x;

    if (t < count) {
        u32 k[7];

        for (int j = 0; j < 7; j++)
            k[j] = E[7 * (size_t) t + j];
        leaf_row(k, out + 5 * (size_t) t, cls[t], shallow, raw, rows + (size_t) t * width);
    }
}

/* the 21 rolls of each position added up (EvaluatePositionCubeful4()), before the side on roll may double */
extern "C" __global__ void
add_up(const float *rows, int N, int width, float *sums)
{
    const int n = blockIdx.x * blockDim.x + threadIdx.x;

    if (n >= N)
        return;
    const int match = g_views[0].match;
    float s[5 + CM_K];

    for (int i = 0; i < width; i++)
        s[i] = 0.0f;
    for (int d0 = 1, r = 0; d0 <= 6; d0++)
        for (int d1 = 1; d1 <= d0; d1++, r++) {
            const float *q = rows + ((size_t) r * N + n) * width;
            const float w = d0 == d1 ? 1.0f : 2.0f;

            for (int i = 0; i < width; i++)
                s[i] += w * q[i];
        }
    for (int i = 0; i < width; i++)
        s[i] *= 1.0f / 36.0f;
    float *o = sums + (size_t) n * width;

    o[0] = 1.0f - s[0];
    o[1] = s[3];
    o[2] = s[4];
    o[3] = s[1];
    o[4] = s[2];
    for (int i = 5; i < width; i++)
        o[i] = match ? 1.0f - s[i] : -s[i];
}
