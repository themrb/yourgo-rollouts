/* Copied unchanged from GNU Backgammon (GPL v3 or later), themrb/gnubg's eval.c at commit 84b920b3, lines 768-1391. */
/* Bit helpers for CalculateHalfInputs. x must not be 0. */
#if defined(__GNUC__)
#define HI_LSB(x) __builtin_ctz(x)
#define HI_MSB(x) (31 - __builtin_clz(x))
#else
static inline int
HI_LSB(unsigned int x)
{
    int n = 0;

    while (!(x & 1)) {
        x >>= 1;
        n++;
    }
    return n;
}

static inline int
HI_MSB(unsigned int x)
{
    int n = 0;

    while (x >>= 1)
        n++;
    return n;
}
#endif

/* bit i to bit 24 - i, for the 25 low bits */
static inline unsigned int
HI_REV25(unsigned int x)
{
    x = ((x >> 1) & 0x55555555u) | ((x & 0x55555555u) << 1);
    x = ((x >> 2) & 0x33333333u) | ((x & 0x33333333u) << 2);
    x = ((x >> 4) & 0x0f0f0f0fu) | ((x & 0x0f0f0f0fu) << 4);
    x = (x >> 24) | ((x >> 8) & 0xff00u) | ((x << 8) & 0xff0000u) | (x << 24);
    return x >> 7;
}

/* number of bits set in a 6 bit value */
static const unsigned char acBits6[64] = {
    0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4, 1, 2, 2, 3, 2, 3, 3, 4, 2, 3, 3, 4, 3, 4, 4, 5,
    1, 2, 2, 3, 2, 3, 3, 4, 2, 3, 3, 4, 3, 4, 4, 5, 2, 3, 3, 4, 3, 4, 4, 5, 3, 4, 4, 5, 4, 5, 5, 6
};

/* I_BACKBONE: the weights of our points 7 to 11 pips in front of our
 * highest point (bit 4 = 7 pips ... bit 0 = 11 pips), summed */
static const unsigned char acBackbone5[32] = {
    0, 2, 3, 5, 4, 6, 7, 9, 5, 7, 8, 10, 9, 11, 12, 14, 6, 8, 9, 11, 10, 12, 13, 15, 11, 13, 14, 16, 15, 17, 18, 20
};

/* Escapes(anBoard, n) and Escapes1(anBoard, n) from the mask of the board's
 * points: bit i of mPoint is set when anBoard[i] >= 2, 0 <= i < 24 only. */
#define ESCAPES_MASK(mPoint, n) (((mPoint) >> (24 - (n))) & 0xfff)

/* Calculates inputs for any contact position, for one player only.
 *
 * Same results as the plain version it replaces (which walked the boards
 * point by point), bit for bit. The boards are first turned into bit masks:
 * one bit per point, for "any chequer", "a point", "a blot". The hitting
 * inputs (I_PIPLOSS, I_P1, I_P2) are then worked out per roll with shifts
 * of those masks, in the opponent's numbering:
 *
 *   a blot on the opponent's point i is hit from a distance of d pips by
 *   our chequer on our point 23 - i + d (24 is the bar);
 *   the points passed on the way are the opponent's points i - m.
 */

static void
CalculateHalfInputs(const unsigned int anBoard[25], const unsigned int anBoardOpp[25], float afInput[])
{
    int i, j, k, n, nOppBack, nBoard;
    int nChequers, nPipSum;      /* our chequers, and the sum of their points */

    /* our board: mAny bit i = some chequer on point i (0..24),
     * mPoint bit i = two or more (0..23, not the bar),
     * mTwo bit i = exactly two (0..23),
     * mHitRev bit 24 - i = a chequer on i we are willing to hit with
     * (not one of exactly two on a home point). */
    unsigned int mAny, mPoint, mTwo, mHitRev, m;
    /* opponent's board, its own numbering: mOppAny (0..24),
     * mOppBlot (exactly one, 0..23), mOppPoint (two or more, 0..23) */
    unsigned int mOppAny, mOppBlot, mOppPoint;

#if defined(HI_SSE2)
    {
        /* the 24 points of each board as bytes, 16 and 8 */
        const __m128i zero = _mm_setzero_si128();
        const __m128i one = _mm_set1_epi8(1);
        const __m128i two = _mm_set1_epi8(2);
        const __m128i lo = _mm_packs_epi16(_mm_packs_epi32(_mm_loadu_si128((const __m128i *) (anBoard)),
                                                            _mm_loadu_si128((const __m128i *) (anBoard + 4))),
                                           _mm_packs_epi32(_mm_loadu_si128((const __m128i *) (anBoard + 8)),
                                                            _mm_loadu_si128((const __m128i *) (anBoard + 12))));
        const __m128i hi = _mm_packs_epi16(_mm_packs_epi32(_mm_loadu_si128((const __m128i *) (anBoard + 16)),
                                                            _mm_loadu_si128((const __m128i *) (anBoard + 20))), zero);
        const __m128i olo = _mm_packs_epi16(_mm_packs_epi32(_mm_loadu_si128((const __m128i *) (anBoardOpp)),
                                                             _mm_loadu_si128((const __m128i *) (anBoardOpp + 4))),
                                            _mm_packs_epi32(_mm_loadu_si128((const __m128i *) (anBoardOpp + 8)),
                                                             _mm_loadu_si128((const __m128i *) (anBoardOpp + 12))));
        const __m128i ohi = _mm_packs_epi16(_mm_packs_epi32(_mm_loadu_si128((const __m128i *) (anBoardOpp + 16)),
                                                             _mm_loadu_si128((const __m128i *) (anBoardOpp + 20))), zero);

#define HI_MASK24(op, lo, hi, c) ((unsigned int) _mm_movemask_epi8(op(lo, c)) | ((unsigned int) (_mm_movemask_epi8(op(hi, c)) & 0xff) << 16))
        mAny = (~HI_MASK24(_mm_cmpeq_epi8, lo, hi, zero) & 0xffffff) | ((unsigned int) (anBoard[24] != 0) << 24);
        mPoint = HI_MASK24(_mm_cmpgt_epi8, lo, hi, one);
        mTwo = HI_MASK24(_mm_cmpeq_epi8, lo, hi, two);
        mOppAny = (~HI_MASK24(_mm_cmpeq_epi8, olo, ohi, zero) & 0xffffff) | ((unsigned int) (anBoardOpp[24] != 0) << 24);
        mOppBlot = HI_MASK24(_mm_cmpeq_epi8, olo, ohi, one);
        mOppPoint = HI_MASK24(_mm_cmpgt_epi8, olo, ohi, one);
#undef HI_MASK24
    }
#else
    mAny = mPoint = mTwo = mOppAny = mOppBlot = mOppPoint = 0;

    for (i = 0; i < 24; i++) {
        unsigned int nc = anBoard[i];
        unsigned int no = anBoardOpp[i];

        mAny |= (unsigned int) (nc != 0) << i;
        mPoint |= (unsigned int) (nc >= 2) << i;
        mTwo |= (unsigned int) (nc == 2) << i;
        mOppAny |= (unsigned int) (no != 0) << i;
        mOppBlot |= (unsigned int) (no == 1) << i;
        mOppPoint |= (unsigned int) (no > 1) << i;
    }
    mAny |= (unsigned int) (anBoard[24] != 0) << 24;
    mOppAny |= (unsigned int) (anBoardOpp[24] != 0) << 24;
#endif
    mHitRev = HI_REV25(mAny & ~(mTwo & 0x3f));

    nOppBack = mOppAny ? 23 - HI_MSB(mOppAny) : 24;

    {
        /* chequers and their points, behind the opponent's back chequer,
         * level with it, and past it */
        int nc = 0, np = 0;
        unsigned int c = 0, p = 0;

        for (m = mAny >> (nOppBack + 1); m; m &= m - 1) {
            i = nOppBack + 1 + HI_LSB(m);
            nc += anBoard[i];
            np += i * anBoard[i];
        }

        nChequers = nc;
        nPipSum = np;

        afInput[I_BREAK_CONTACT] = (float) (np + (1 - nOppBack) * nc) / (15 + 152.0f);

        if (nOppBack >= 0 && nOppBack < 25) {
            nChequers += anBoard[nOppBack];
            nPipSum += nOppBack * anBoard[nOppBack];

            for (m = mAny & ((1u << nOppBack) - 1); m; m &= m - 1) {
                i = HI_LSB(m);
                c += anBoard[i];
                p += i * anBoard[i];
            }

            nChequers += c;
            nPipSum += p;
        }

        afInput[I_FREEPIP] = (float) (p + c) / 100.0f;
    }

    {
        int t = 0;
        int no = 0;

        int nMid = (nOppBack >= 11) ? nOppBack : 11;

        t += 24 * anBoard[24];
        no += anBoard[24];

        /* behind the opponent's back chequer (and past our midpoint):
         * the chequers a point can spare */
        for (m = mAny & ~mTwo & 0xffffff & ~((2u << nMid) - 1); m; m &= m - 1) {
            int ns;

            i = HI_LSB(m);
            ns = ((anBoard[i] > 2) ? (anBoard[i] - 2) : 1);
            no += ns;
            t += i * ns;
        }

        /* from there to our bar point: all of them */
        for (m = mAny & ((2u << (nMid < 23 ? nMid : 23)) - 1) & ~0x3fu; m; m &= m - 1) {
            int nc;

            i = HI_LSB(m);
            nc = anBoard[i];
            no += nc;
            t += i * nc;
        }

        /* home: a point takes or gives what it has over or under two;
         * it takes only when that many are to spare */
        for (i = 5; i >= 0; --i) {
            const int nd = (int) anBoard[i] - 2;

            if (no + nd >= 0) {
                t += i * nd;
                no += nd;
            }
        }

        afInput[I_TIMING] = (float) t / 100.0f;
    }

    /* Back chequer */

    {
        int nBack = mAny ? HI_MSB(mAny) : -1;

        afInput[I_BACK_CHEQUER] = (float) nBack / 24.0f;

        /* Back anchor: every point of ours on the board is at or in front
         * of the back chequer, so it is the highest one */

        i = mPoint ? HI_MSB(mPoint) : -1;

        afInput[I_BACK_ANCHOR] = (float) i / 24.0f;

        /* Forward anchor */

        n = 0;
        if (mPoint & 0xfc0000)
            n = 24 - HI_LSB(mPoint & 0xfc0000);
        else if (mPoint & 0x03f000)
            n = 24 - HI_MSB(mPoint & 0x03f000);

        afInput[I_FORWARD_ANCHOR] = n == 0 ? 2.0f : (float) n / 6.0f;
    }


    /* Piploss */

    nBoard = acBits6[mPoint & 0x3f];

    {
        int np = 0;
        int n1 = 0;
        int n2 = 0;
        int a, b;

        /* blots we would consider hitting: not on the opponent's points
         * 23 and 24 when our board is weak */
        const unsigned int mBlot = (nBoard > 2) ? mOppBlot : (mOppBlot & 0x3fffff);

/* blots hit from exactly d pips away, whatever lies between */
#define SHOT(d) (mBlot & (mHitRev << ((d) - 1)))

        if (!mBlot) {
            /* nothing to hit */
        } else if (!anBoard[24]) {
            /* we're not on the bar */

            /* by distance: the blots hit, as SHOT() */
            unsigned int aShot[25];
            /* by die: the opponent's points and blots, moved up that far */
            unsigned int aPoint[7], aBlot[7];
            /* by die, direct shots: any (0 or 1), pips lost by the lowest
             * blot hit, and the point its hitter stands on when that is a
             * single chequer (else a number no other die has) */
            int afDirect[7], anDirectPips[7], anLoneHitter[7];
            unsigned int mShots = 0;

            for (i = 1; i <= 12; i++) {
                aShot[i] = SHOT(i);
                mShots |= aShot[i];
            }
            mShots |= (aShot[15] = SHOT(15));
            mShots |= (aShot[16] = SHOT(16));
            mShots |= (aShot[18] = SHOT(18));
            mShots |= (aShot[20] = SHOT(20));
            mShots |= (aShot[24] = SHOT(24));

            if (mShots) {
                for (a = 1; a <= 6; a++) {
                    const unsigned int e0 = aShot[a];
                    const int l = HI_LSB(e0 | 0x1000000);       /* 24 when there is none */

                    aPoint[a] = mOppPoint << a;
                    aBlot[a] = mOppBlot << a;
                    afDirect[a] = (e0 != 0);
                    anDirectPips[a] = 24 - l;
                    anLoneHitter[a] = (e0 && !((mPoint >> (23 - l + a)) & 1)) ? 23 - l + a : 32 + a;
                }

                for (a = 1; a <= 6; a++) {
                    /* a double: a direct shot and three indirect ones, which
                     * need every point on the way open */
                    const unsigned int e0 = aShot[a];
                    /* a direct shot, and a second one from elsewhere */
                    int nc = afDirect[a] + ((e0 & (e0 - 1)) != 0);
                    int nPips = anDirectPips[a];

                    if (aShot[2 * a] | aShot[3 * a] | aShot[4 * a]) {
                        const unsigned int b1 = mOppPoint << a;
                        const unsigned int b2 = b1 | (mOppPoint << 2 * a);
                        const unsigned int b3 = b2 | (mOppPoint << 3 * a);
                        const unsigned int e1 = aShot[2 * a] & ~b1;
                        const unsigned int e2 = aShot[3 * a] & ~b2;
                        const unsigned int e3 = aShot[4 * a] & ~b3;

                        if (e1 | e2 | e3) {
                            /* blots on the way of the most advanced hitter */
                            const unsigned int x1 = mOppBlot << a;
                            const unsigned int x2 = x1 | (mOppBlot << 2 * a);
                            const unsigned int x3 = x2 | (mOppBlot << 3 * a);

                            /* the most advanced hitter hits the lowest blot */
                            if (24 - HI_LSB(e1 | e2 | e3) > nPips)
                                nPips = 24 - HI_LSB(e1 | e2 | e3);

                            if (!nc)
                                nc = 1;
                            if (e1)
                                nc += (x1 >> HI_LSB(e1)) & 1;
                            if (e2)
                                nc += (x2 >> HI_LSB(e2)) & 1;
                            if (e3)
                                nc += (x3 >> HI_LSB(e3)) & 1;
                        }
                    }

                    np += nPips;
                    n1 += (nc > 0);
                    n2 += (nc > 1);
                }

                for (a = 1; a < 6; a++)
                    for (b = a + 1; b <= 6; b++) {
                        /* two direct shots, and the two dice together, which
                         * need one of the two points on the way open */
                        const unsigned int e2 = aShot[a + b] & ~(aPoint[a] & aPoint[b]);
                        int nPips = anDirectPips[a] > anDirectPips[b] ? anDirectPips[a] : anDirectPips[b];
                        /* the second die counts unless it is the same single
                         * chequer that the first die hits with */
                        int nc = afDirect[a] + (afDirect[b] & (anLoneHitter[a] != anLoneHitter[b]));

                        if (e2) {
                            const int l = HI_LSB(e2);

                            if (24 - l > nPips)
                                nPips = 24 - l;
                            if (!nc)
                                nc = 1;
                            nc += ((aBlot[a] | aBlot[b]) >> l) & 1;
                        }

                        np += 2 * nPips;
                        n1 += 2 * (nc > 0);
                        n2 += 2 * (nc > 1);
                    }
            }
        } else if (anBoard[24] == 1) {
            /* we have one on the bar: it hits a blot on the opponent's
             * point d - 1 with d pips. Another chequer hits with one die
             * only when the other die enters, and only once per roll. */

            for (a = 1; a <= 6; a++) {
                const unsigned int b1 = mOppPoint << a;
                const unsigned int b2 = b1 | (mOppPoint << 2 * a);
                const unsigned int b3 = b2 | (mOppPoint << 3 * a);
                const unsigned int e0 = SHOT(a);
                const unsigned int e0b = e0 & ~(1u << (a - 1));
                int nc = 0;
                int nPips = 0;

                if ((e0 >> (a - 1)) & 1) {
                    nc = 1;
                    nPips = 25 - a;
                }

                if (e0b && !((mOppPoint >> (2 * a - 1)) & 1)) {
                    nc++;
                    if (24 - HI_LSB(e0b) > nPips)
                        nPips = 24 - HI_LSB(e0b);
                }

                /* indirect shots from the bar only */
                if (((SHOT(2 * a) & ~b1) >> (2 * a - 1)) & 1) {
                    if (!nc)
                        nc = 1;
                    if (25 - 2 * a > nPips)
                        nPips = 25 - 2 * a;
                    if ((mOppBlot >> (a + 1)) & 1)
                        nc++;
                }

                if (((SHOT(3 * a) & ~b2) >> (3 * a - 1)) & 1) {
                    if (!nc)
                        nc = 1;
                    if (25 - 3 * a > nPips)
                        nPips = 25 - 3 * a;
                    if (mOppBlot & ((1u << (a + 1)) | (1u << (2 * a + 1))))
                        nc++;
                }

                if (((SHOT(4 * a) & ~b3) >> (4 * a - 1)) & 1) {
                    if (!nc)
                        nc = 1;
                    if (25 - 4 * a > nPips)
                        nPips = 25 - 4 * a;
                    if (mOppBlot & ((1u << (a + 1)) | (1u << (2 * a + 1)) | (1u << (3 * a + 1))))
                        nc++;
                }

                np += nPips;
                if (nc > 0)
                    n1 += 1;
                if (nc > 1)
                    n2 += 1;
            }

            for (a = 1; a < 6; a++)
                for (b = a + 1; b <= 6; b++) {
                    const unsigned int e0 = SHOT(a);
                    const unsigned int e1 = SHOT(b);
                    const unsigned int e0b = e0 & ~(1u << (a - 1));
                    const unsigned int e1b = e1 & ~(1u << (b - 1));
                    const unsigned int e2 = SHOT(a + b) & ~((mOppPoint << a) & (mOppPoint << b));
                    int nc = 0;
                    int nPips = 0;
                    int fEntered = 0;   /* a die is taken to enter */

                    if ((e0 >> (a - 1)) & 1) {
                        nc = 1;
                        nPips = 25 - a;
                    }

                    if (e0b && !((mOppPoint >> (b - 1)) & 1)) {
                        fEntered = 1;
                        nc++;
                        if (24 - HI_LSB(e0b) > nPips)
                            nPips = 24 - HI_LSB(e0b);
                    }

                    if ((e1 >> (b - 1)) & 1) {
                        nc++;
                        if (25 - b > nPips)
                            nPips = 25 - b;
                    }

                    if (e1b && !fEntered && !((mOppPoint >> (a - 1)) & 1)) {
                        nc++;
                        if (24 - HI_LSB(e1b) > nPips)
                            nPips = 24 - HI_LSB(e1b);
                    }

                    if ((e2 >> (a + b - 1)) & 1) {
                        if (!nc)
                            nc = 1;
                        if (25 - a - b > nPips)
                            nPips = 25 - a - b;
                        if (mOppBlot & ((1u << (a + 1)) | (1u << (b + 1))))
                            nc++;
                    }

                    np += 2 * nPips;
                    if (nc > 0)
                        n1 += 2;
                    if (nc > 1)
                        n2 += 2;
                }
        } else {
            /* we have more than one on the bar --
             * count only direct shots from point 24 */

            for (a = 1; a <= 6; a++)
                if ((mBlot >> (a - 1)) & 1) {
                    np += 25 - a;
                    n1 += 1;
                }

            for (a = 1; a < 6; a++)
                for (b = a + 1; b <= 6; b++) {
                    const int fa = (mBlot >> (a - 1)) & 1;
                    const int fb = (mBlot >> (b - 1)) & 1;

                    if (fa)
                        np += 2 * (25 - a);
                    else if (fb)
                        np += 2 * (25 - b);
                    if (fa | fb)
                        n1 += 2;
                    if (fa & fb)
                        n2 += 2;
                }
        }
#undef SHOT

        afInput[I_PIPLOSS] = (float) np / (12.0f * 36.0f);

        afInput[I_P1] = (float) n1 / 36.0f;
        afInput[I_P2] = (float) n2 / 36.0f;
    }

    afInput[I_BACKESCAPES] = (float) anEscapes[ESCAPES_MASK(mPoint, 23 - nOppBack)] / 36.0f;

    afInput[I_BACKRESCAPES] = (float) anEscapes1[ESCAPES_MASK(mPoint, 23 - nOppBack)] / 36.0f;

    {
        /* least escapes from our points 9 to 1 (n), and from those of them
         * the opponent's back chequer has still to pass (na) */
        int na = 36;

        n = 36;
        for (i = 15; i < 24; i++) {
            j = anEscapes[ESCAPES_MASK(mPoint, i)];
            if (j < n)
                n = j;
            if (i < 24 - nOppBack && j < na)
                na = j;
        }

        if (nOppBack < 0) {
            /* the opponent's back chequer is on the bar */
            j = anEscapes[ESCAPES_MASK(mPoint, 24)];
            if (j < na)
                na = j;
        }

        afInput[I_ACONTAIN] = (float) (36 - na) / 36.0f;
        afInput[I_ACONTAIN2] = afInput[I_ACONTAIN] * afInput[I_ACONTAIN];
    }

    afInput[I_CONTAIN] = (float) (36 - n) / 36.0f;
    afInput[I_CONTAIN2] = afInput[I_CONTAIN] * afInput[I_CONTAIN];

    for (n = 0, m = mAny >> 6; m; m &= m - 1) {
        i = 6 + HI_LSB(m);
        n += (i - 5) * anBoard[i] * anEscapes[ESCAPES_MASK(mOppPoint, i)];
    }

    afInput[I_MOBILITY] = (float) n / 3600.0f;

    j = nChequers;
    n = nPipSum;

// cppcheck-suppress zerodiv
    n = (n + j - 1) / j;

    j = 0;
    for (k = 0, m = mAny >> (n + 1); m; m &= m - 1) {
        int d = 1 + HI_LSB(m);
        int ni = anBoard[n + d];

        j += ni;
        k += ni * d * d;
    }

    if (j) {
        k = (k + j - 1) / j;
    }

    afInput[I_MOMENT2] = (float) k / 400.0f;

    if (anBoard[24] > 0) {
        int loss = aanEnterLoss[anBoard[24] > 1][mOppPoint & 0x3f];

        afInput[I_ENTER] = (float) loss / (36.0f * (49.0f / 6.0f));
    } else {
        afInput[I_ENTER] = 0.0f;
    }

    n = acBits6[mOppPoint & 0x3f];

    afInput[I_ENTER2] = (float) (36 - (n - 6) * (n - 6)) / 36.0f;

    {
        int pa;
        int w = 0;
        int tot = 0;

        /* our points but the ace point: the highest, then every other
         * one by its distance from that one: 11 each up to 6 pips away,
         * then 6, 5, 4, 3, 2, and nothing from 12 pips */
        m = mPoint & 0xfffffe;
        if (m) {
            unsigned int mFront;

            pa = HI_MSB(m);
            m ^= 1u << pa;
            mFront = m << (31 - pa);    /* d pips in front: bit 31 - d */

            w = anBoard[pa] * (11 * acBits6[(mFront >> 25) & 0x3f] + acBackbone5[(mFront >> 20) & 0x1f]);
            tot = anBoard[pa] * (acBits6[(m >> 1) & 0x3f] + acBits6[(m >> 7) & 0x3f]
                                 + acBits6[(m >> 13) & 0x3f] + acBits6[(m >> 19) & 0x3f]);
        }

        if (tot) {
            afInput[I_BACKBONE] = 1.0f - ((float) w / ((float) tot * 11.0f));
        } else {
            afInput[I_BACKBONE] = 0.0f;
        }
    }

    {
        unsigned int nAc = acBits6[(mPoint >> 18) & 0x3f];

        afInput[I_BACKG] = 0.0f;
        afInput[I_BACKG1] = 0.0f;

        if (nAc >= 1) {
            unsigned int tot = 0;
            for (i = 18; i < 25; ++i) {
                tot += anBoard[i];
            }

            if (nAc > 1) {
                /* g_assert( tot >= 4 ); */

                afInput[I_BACKG] = (float) (tot - 3) / 4.0f;
            } else {	/* nAc == 1 */
                afInput[I_BACKG1] = (float) tot / 8.0f;
            }
        }
    }
}

