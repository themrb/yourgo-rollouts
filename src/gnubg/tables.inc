/* Copied unchanged from GNU Backgammon (GPL v3 or later), themrb/gnubg's eval.c at commit 84b920b3, lines 405-499. */
static void
ComputeTable0(void)
{
    int i, n0, n1;

    for (i = 0; i < 0x1000; i++) {
        int c = 0;

        for (n0 = 0; n0 <= 5; n0++)
            for (n1 = 0; n1 <= n0; n1++)
                if (!(i & (1 << (n0 + n1 + 1))) && !((i & (1 << n0)) && (i & (1 << n1))))
                    c += (n0 == n1) ? 1 : 2;

        anEscapes[i] = c;
    }
}

static void
ComputeTable1(void)
{
    int i, n0, n1;

    anEscapes1[0] = 0;

    for (i = 1; i < 0x1000; i++) {
        int c = 0;
        int low = 0;

        while (!(i & (1 << low))) {
            ++low;
        }

        for (n0 = 0; n0 <= 5; n0++)
            for (n1 = 0; n1 <= n0; n1++) {

                if ((n0 + n1 + 1 > low) && !(i & (1 << (n0 + n1 + 1))) && !((i & (1 << n0)) && (i & (1 << n1)))) {
                    c += (n0 == n1) ? 1 : 2;
                }
            }

        anEscapes1[i] = c;
    }
}

/* I_ENTER: pips lost from the bar, by the opponent's home points (bit i =
 * its point i made) and whether we have more than one chequer there */
static int aanEnterLoss[2][64];

static void
ComputeTableEnter(void)
{
    int m, two, i, j;

    for (two = 0; two < 2; two++)
        for (m = 0; m < 64; m++) {
            int loss = 0;

            for (i = 0; i < 6; ++i) {
                if (m & (1 << i)) {
                    /* any double loses */

                    loss += 4 * (i + 1);

                    for (j = i + 1; j < 6; ++j) {
                        if (m & (1 << j)) {
                            loss += 2 * (i + j + 2);
                        } else {
                            if (two) {
                                loss += 2 * (i + 1);
                            }
                        }
                    }
                } else {
                    if (two) {
                        for (j = i + 1; j < 6; ++j) {
                            if (m & (1 << j)) {
                                loss += 2 * (j + 1);
                            }
                        }
                    }
                }
            }

            aanEnterLoss[two][m] = loss;
        }
}


static void
ComputeTable(void)
{
    ComputeTable0();
    ComputeTable1();
    ComputeTableEnter();
}
