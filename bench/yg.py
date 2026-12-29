"""ctypes access to build/libyg.so, and where gnubg's data files are (the installed gnubg package's)."""
import ctypes, os, sys
from ctypes import c_int, c_float, c_double, c_long, c_uint, c_uint64, c_char_p, POINTER, Structure, byref

HERE = os.path.dirname(os.path.abspath(__file__))
Board = (c_uint * 25) * 2
Out5 = c_float * 5

class Times(Structure):
    _fields_ = [("encode", c_double), ("net", c_double), ("post", c_double), ("n_net", c_long), ("n_db", c_long)]

class RolloutOpts(Structure):
    _fields_ = [("trials", c_int), ("truncate", c_int), ("varredn", c_int), ("bearoff_trunc", c_int), ("threads", c_int),
                ("mode", c_int), ("seed", c_uint64), ("batch", c_int), ("nocache", c_int)]

class RolloutResult(Structure):
    _fields_ = [("mean", c_double * 6), ("se", c_double * 6), ("evals", c_long), ("fresh_evals", c_long),
                ("moves_generated", c_long), ("plays", c_long), ("games_finished", c_long), ("seconds", c_double)]

def data_dir():
    d = os.environ.get("YG_DATA")
    if d: return d
    import importlib.util
    spec = importlib.util.find_spec("gnubg")
    if spec is None: sys.exit("set YG_DATA to the folder holding gnubg.wd, gnubg_os0.bd and gnubg_ts0.bd")
    return os.path.join(os.path.dirname(spec.origin), "data")

def load(lib=None):
    L = ctypes.CDLL(lib or os.environ.get("YG_LIB") or os.path.join(HERE, "..", "build", "libyg.so"))
    L.yg_init.argtypes = [c_char_p] * 3
    L.yg_gen_positions.argtypes = [c_uint64, c_int, POINTER(Board), c_int, c_int]
    L.yg_eval.argtypes = [POINTER(Board), c_int, POINTER(Out5), c_int]
    L.yg_eval_mt.argtypes = [POINTER(Board), c_int, POINTER(Out5), c_int, c_int]
    L.yg_eval_timed.argtypes = [POINTER(Board), c_int, POINTER(Out5), c_int, POINTER(Times)]
    L.yg_encode_only.argtypes = [POINTER(Board), c_int, POINTER(c_float), POINTER(c_int)]
    L.yg_net_batch.argtypes = [c_int, POINTER(c_float), c_int, POINTER(Out5), c_int]
    L.yg_net_dense.argtypes = [c_int, POINTER(c_float), c_int, POINTER(Out5)]
    L.yg_classify.argtypes = [Board]
    L.yg_moves.argtypes = [Board, c_int, c_int, POINTER(Board), c_int]
    L.yg_rollout.argtypes = [Board, POINTER(RolloutOpts), POINTER(RolloutResult)]
    d = data_dir().encode()
    r = L.yg_init(os.path.join(d, b"gnubg.wd"), os.path.join(d, b"gnubg_os0.bd"), os.path.join(d, b"gnubg_ts0.bd"))
    if r: sys.exit(f"yg_init failed ({r}) with data in {d.decode()}")
    return L

def board_from_tuple(t):
    b = Board()
    for s in range(2):
        for i in range(25): b[s][i] = t[s][i]
    return b

def tuple_from_board(b):
    return (tuple(b[0]), tuple(b[1]))
