"""build_kernel.py OUT.cubin [--plain] [--old NEW ...] : compile gpu/kernel.cu for the RTX 3080 (sm_86) with NVRTC.

gnubg's CalculateHalfInputs() is taken from src/gnubg/halfinputs.inc and put in with four mechanical changes: the
functions become GPU functions, the boards bytes, the tables GPU memory, and each division by a constant a
multiplication by its rounded reciprocal (what gcc's -ffast-math makes of it in the reference build; proved input by
input by gpu/prove.py). --sub OLD NEW replaces one piece of the finished source (a planted fault; OLD must occur once).
--plain: a true sigmoid, for a timing comparison only (not gnubg's numbers)."""
import argparse, ctypes, glob, os, re, sys
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)

def half_inputs():
    enums = open(f"{ROOT}/src/gnubg/input_enums.inc").read()
    s = open(f"{ROOT}/src/gnubg/halfinputs.inc").read()
    def once(old, new, count=1):
        nonlocal s
        assert s.count(old) == count, (old, s.count(old)); s = s.replace(old, new)
    a, b = s.index("#if defined(__GNUC__)"), s.index("#endif") + len("#endif")
    s = s[:a] + "#define HI_LSB(x) (__ffs((int) (x)) - 1)\n#define HI_MSB(x) (31 - __clz((int) (x)))" + s[b:]
    once("static inline unsigned int\nHI_REV25", "__device__ __forceinline__ unsigned int\nHI_REV25")
    once("static void\nCalculateHalfInputs(const unsigned int anBoard[25], const unsigned int anBoardOpp[25], float afInput[])",
         "__device__ __forceinline__ void\nCalculateHalfInputs(const u8 *anBoard, const u8 *anBoardOpp, float *afInput)")
    s = s.replace("static const unsigned char ", "__constant__ unsigned char ")
    s, n = re.subn(r"/ (\(15 \+ 152\.0f\)|\(12\.0f \* 36\.0f\)|\(36\.0f \* \(49\.0f / 6\.0f\)\)|[0-9]+\.0f)(?=[;)])", r"OVER(\1)", s)
    assert n == 19, n
    once("1.0f - ((float) w / ((float) tot * 11.0f))", "1.0f - ((float) w * (1.0f / 11.0f)) / (float) tot")     # the form gcc gives it
    tabs = ("#define OVER(c) * (1.0f / (c))\nextern \"C\" { __device__ int anEscapes[4096]; __device__ int anEscapes1[4096]; "
            "__device__ int aanEnterLoss[2][64]; }\n")
    return tabs + enums + s

def compile_(src, opts):
    d = glob.glob(f"{ROOT}/.venv-gpu/lib/python3*/site-packages/nvidia/cu13/lib/libnvrtc.so.13")[0]
    rt = ctypes.CDLL(d); prog = ctypes.c_void_p()
    def ok(r):
        if r: raise RuntimeError(f"nvrtc error {r}")
    ok(rt.nvrtcCreateProgram(ctypes.byref(prog), src.encode(), b"kernel.cu", 0, None, None))
    o = (ctypes.c_char_p * len(opts))(*[x.encode() for x in opts])
    r = rt.nvrtcCompileProgram(prog, len(opts), o)
    n = ctypes.c_size_t(); rt.nvrtcGetProgramLogSize(prog, ctypes.byref(n)); log = ctypes.create_string_buffer(n.value)
    rt.nvrtcGetProgramLog(prog, log)
    if r: sys.exit(log.value.decode())
    rt.nvrtcGetCUBINSize(prog, ctypes.byref(n)); buf = ctypes.create_string_buffer(n.value); ok(rt.nvrtcGetCUBIN(prog, buf))
    return buf.raw

def build(out, plain=False, subs=()):
    src = open(f"{HERE}/kernel.cu").read().replace("/*@HALFINPUTS@*/", half_inputs()) + "#define CM_FN __device__ __forceinline__\n" + open(f"{ROOT}/src/cubemath.h").read() + open(f"{HERE}/search.cu").read()
    for old, new in subs:
        assert src.count(old) == 1, (old, src.count(old)); src = src.replace(old, new)
    opts = ["-arch=sm_86", "-fmad=false", "-ftz=false", "-prec-div=true"] + (["-DPLAIN_SIGMOID"] if plain else [])
    open(out, "wb").write(compile_(src, opts))

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--plain", action="store_true")
    ap.add_argument("--sub", nargs=2, action="append", default=[]); a = ap.parse_args()
    build(a.out, a.plain, a.sub); print(a.out, os.path.getsize(a.out), "bytes")
