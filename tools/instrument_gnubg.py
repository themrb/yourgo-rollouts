"""instrument_gnubg.py ENGINE_CLONE : patch a throw-away clone of the fork's engine (commit 19cb8121) so that, with
YG_LOG=FILE set, a one-thread analysis writes what its n-ply search asks for (tools/count_search.py reads it). Not for
use: the numbers it gives are the engine's own, only slower. 16-byte records: kind, stage, plies, class, n, hash.
  stage: the plies of the evaluation asked for from outside the search (+16 for a cube decision's, +32 luck/other cubeless)
  plies: the plies left at the position whose rolls are being played (0: outside the search)
  kind 1 a position whose 21 rolls are played out;  2 a roll's plays generated (n of them);  3 a 0-ply answer worked out
  (class);  4 a pruning-net answer worked out;  5 a cubeful answer asked for and found in the cache (class = plies asked);
  6 the same, not found;  7 a pruning answer found in the cache;  8 a plain 0-ply answer found in the cache;
  9 an evaluation asked for from outside."""
import sys
p = sys.argv[1] + "/eval.c"; s = open(p).read()
def once(old, new, count=1):
    global s
    assert s.count(old) == count, (s.count(old), old); s = s.replace(old, new)
once("#if !defined(LOCKING_VERSION)\n\nf_FindnSave", r"""#include <stdint.h>
#if !defined(LOCKING_VERSION)
typedef struct { unsigned char kind, stage, plies, cls; unsigned int n; uint64_t h; } ygrec;
static ygrec yl_buf[65536]; int yl_n, yl_depth, yl_stage, yl_plies; static FILE *yl_f; static int yl_on = -1;
static void yl_flush(void) { if (yl_f) { fwrite(yl_buf, sizeof(ygrec), (size_t) yl_n, yl_f); fflush(yl_f); } yl_n = 0; }
void yl_end(void) { if (!yl_depth) yl_flush(); }
void yl_log(int kind, int cls, unsigned int n, const unsigned int *k)
{
    uint64_t h = 1469598103934665603ULL; int i; ygrec *r;
    if (yl_on < 0) { const char *e = getenv("YG_LOG"); yl_on = 0; if (e && (yl_f = fopen(e, "ab"))) yl_on = 1; }
    if (!yl_on) return;
    if (k) for (i = 0; i < 7; i++) { h ^= k[i]; h *= 0xff51afd7ed558ccdULL; h ^= h >> 29; } else h = 0;
    r = &yl_buf[yl_n++]; r->kind = (unsigned char) kind; r->stage = (unsigned char) yl_stage; r->plies = (unsigned char) yl_plies;
    r->cls = (unsigned char) cls; r->n = n; r->h = h;
    if (yl_n == 65536) yl_flush();
}
#else
extern int yl_depth, yl_stage, yl_plies; extern void yl_log(int, int, unsigned int, const unsigned int *); extern void yl_end(void);
#endif
#if !defined(LOCKING_VERSION)

f_FindnSave""")
# the search's own plays
once("    GenerateMoves(&ml, anBoardIn, nDice0, nDice1, FALSE);\n\n    if (ml.cMoves == 0) {\n        /* no legal moves */\n        return;",
     "    GenerateMoves(&ml, anBoardIn, nDice0, nDice1, FALSE);\n    yl_log(2, 0, ml.cMoves, NULL);\n\n    if (ml.cMoves == 0) {\n        /* no legal moves */\n        return;")
once("if ((l = CacheLookup(&cpEval, &ec, arOutput, NULL)) != CACHEHIT) {\n            SSE_ALIGN(",
     "l = CacheLookup(&cpEval, &ec, arOutput, NULL);\n        yl_log(l != CACHEHIT ? 4 : 7, pc, 0, l != CACHEHIT ? ec.key.data : NULL);\n        if (l != CACHEHIT) {\n            SSE_ALIGN(")
once("    if ((l = CacheLookup(&cEval, &ec, arOutput, NULL)) == CACHEHIT) {\n        return 0;\n    }",
     "    if ((l = CacheLookup(&cEval, &ec, arOutput, NULL)) == CACHEHIT) {\n        yl_log(8, pc, (unsigned) nPlies, NULL);\n        return 0;\n    }\n    yl_log(nPlies ? 10 : 3, pc, (unsigned) nPlies, ec.key.data);")
# a position whose rolls are played out, and the plies left there
once("        MakeCubePos(aciCubePos, cci, fTop, aci, TRUE);\n", """        MakeCubePos(aciCubePos, cci, fTop, aci, TRUE);
        { positionkey k_; PositionKey(anBoard, &k_); k_.data[6] |= 1u << 20 | (unsigned) (pciMove->fCubeOwner < 0 ? 2 : pciMove->fCubeOwner == pciMove->fMove) << 8; yl_plies = (int) nPlies; yl_log(1, pc, (unsigned) cci, k_.data); }
""")
once("                    FindBestMoveInEval(nnStates, n0, n1, anBoard, anBoardNew, pciMove, pec);", "                    { yl_plies = (int) nPlies; FindBestMoveInEval(nnStates, n0, n1, anBoard, anBoardNew, pciMove, pec); }")
# a cubeful answer: found or not; from outside or not
once("    int ici;\n    int fAll;\n    evalcache ec;\n    uint32_t *anSlot = NULL;\n", "    int ici;\n    int fAll;\n    evalcache ec;\n    uint32_t *anSlot = NULL;\n    const int out_ = !yl_depth;\n\n    if (out_) { yl_stage = nPlies + (fTop ? 16 : 0); yl_plies = 0; yl_log(9, 0, (unsigned) cci, NULL); }\n    yl_depth++;\n")
once("    /* get equities */\n\n    if (!fAll) {\n\n        /* cache miss */", "    /* get equities */\n    yl_log(fAll ? 5 : 6, nPlies, (unsigned) cci, NULL);\n\n    if (!fAll) {\n\n        /* cache miss */")
a = s.index("        /* cache miss */\n        if (EvaluatePositionCubeful4("); b = s.index("    return 0;\n", s.index("CacheAdd(&cEval, &ec, anSlot[ici]);", a))
s = s[:b] + "    yl_depth--;\n    yl_end();\n" + s[b:]
open(p, "w").write(s)
