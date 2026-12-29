/* Stands in for gnubg's positionid.h: the functions are in src/core.c (ported from positionid.c). */
#ifndef YG_SHIM_POSITIONID_H
#define YG_SHIM_POSITIONID_H
extern unsigned short PositionIndex(unsigned int g, const unsigned int anBoard[6]);
extern unsigned int PositionBearoff(const unsigned int anBoard[], unsigned int nPoints, unsigned int nChequers);
extern unsigned int Combination(const unsigned int n, const unsigned int r);

extern void PositionFromBearoff(unsigned int anBoard[], unsigned int usID, unsigned int nPoints, unsigned int nChequers);
#endif
