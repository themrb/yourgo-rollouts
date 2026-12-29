/* Stands in for <glib.h> where gnubg's bearoff.c and bearoffgammon.c are compiled here unchanged: the few
 * names they use, with the C library behind them. */
#ifndef YG_SHIM_GLIB_H
#define YG_SHIM_GLIB_H
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifndef TRUE
#define TRUE 1
#define FALSE 0
#endif
#ifndef MIN
#define MIN(a, b) ((a) < (b) ? (a) : (b))
#define MAX(a, b) ((a) > (b) ? (a) : (b))
#endif
#define _(s) s
#define N_(s) s
#define g_assert(x) do { if (!(x)) abort(); } while (0)
#define g_assert_not_reached() abort()
#define g_return_val_if_fail(c, v) do { if (!(c)) return (v); } while (0)
#define g_printerr(...) fprintf(stderr, __VA_ARGS__)
#define g_warning(...) fprintf(stderr, __VA_ARGS__)
#define g_free free
#define g_fopen fopen
#define g_strdup strdup
#define g_strerror strerror
#define g_new0(T, n) ((T *) calloc((n), sizeof(T)))
#define G_FILE_TEST_IS_REGULAR 0
typedef struct { const char *message; } GError;
typedef struct { unsigned char *p; } GMappedFile;
static inline int
g_file_test(const char *f, int t)
{
    FILE *x = fopen(f, "rb");

    (void) t;
    if (x)
        fclose(x);
    return x != NULL;
}
static inline void g_error_free(GError * e) { (void) e; }
static inline void g_mapped_file_unref(GMappedFile * m) { free(m->p); free(m); }
static inline unsigned char *g_mapped_file_get_contents(GMappedFile * m) { return m->p; }
static inline GMappedFile *
g_mapped_file_new(const char *fn, int writable, GError ** err)
{
    static GError e = { "cannot read" };
    FILE *f = fopen(fn, "rb");
    GMappedFile *m;
    long size;

    (void) writable;
    *err = &e;
    if (!f)
        return NULL;
    fseek(f, 0, SEEK_END);
    size = ftell(f);
    fseek(f, 0, SEEK_SET);
    m = malloc(sizeof *m);
    m->p = malloc((size_t) size + 256);
    if (fread(m->p, 1, (size_t) size, f) != (size_t) size) {
        fclose(f);
        return NULL;
    }
    fclose(f);
    return m;
}
#endif
