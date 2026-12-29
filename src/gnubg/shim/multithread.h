/* Stands in for gnubg's multithread.h: the databases are in memory, nothing to lock. */
#define MT_Exclusive() ((void) 0)
#define MT_Release() ((void) 0)
