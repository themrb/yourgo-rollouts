"""bench_gpu.py [OUT.json] [--cpu] : is the GPU usable, and if so how many positions per second does gnubg's contact
net do on it, fed from this machine's CPU?

Needs a Python with torch and numpy (gpu/setup.sh makes one in .venv-gpu) and build/libyg.so. Data files: set YG_DATA
to the folder with gnubg.wd, gnubg_os0.bd, gnubg_ts0.bd (it must be set).

It first says whether CUDA works. On 2026-12-09 `nvidia-smi` failed here ("Driver/library version mismatch": kernel
module 595.99, user library 595.112) but CUDA through this torch worked all the same, so the figures in DESIGN.md
were measured that day without a reboot. With --cpu the same code runs on the CPU, which checks the arithmetic and
says nothing about speed.

Measured, for batches of 256 to 262,144 contact positions:
  layout 1   the CPU encodes all 250 inputs (1,000 bytes a position); the GPU does the net.
  layout 2a  the CPU sends the board (50 bytes) and the 50 hand-built inputs (200 bytes); the GPU makes the 200
             per-point inputs by table lookup, then the net. (Layout 2 proper, the hand-built inputs on the GPU too,
             is gpu/kernel.cu: see DESIGN.md 14.)
  each with gnubg's table sigmoid (gather from the 101-entry table) and with a true sigmoid;
  each as: transfer in + compute + transfer out (what a rollout would see), and compute alone (inputs already there).
Also: the largest difference of each variant's outputs from this engine's exact (gnubg-identical) net outputs, and the
CPU-side rates that would feed the GPU (encode only, per thread and on all threads of this process's allowance)."""
import sys, os, time, json, ctypes, struct
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "bench"))
if "YG_DATA" not in os.environ: sys.exit("set YG_DATA to the gnubg package's data folder")
import numpy as np, torch, yg
args = [x for x in sys.argv[1:] if not x.startswith("--")]; force_cpu = "--cpu" in sys.argv
R = {"torch": torch.__version__}
usable = False; why = ""
try:
    usable = torch.cuda.is_available()
    if not usable: why = "torch.cuda.is_available() is False (driver not loaded or of another version than the library, or a CPU-only torch)"
    else:
        torch.zeros(1, device="cuda"); R["gpu"] = torch.cuda.get_device_name(0)
except Exception as e:
    usable = False; why = repr(e)
R["gpu_usable"] = usable; R["gpu_unusable_reason"] = why
print("GPU usable:", usable, R.get("gpu", why), flush=True)
if not usable and not force_cpu:
    if args: json.dump(R, open(args[0], "w"), indent=1)
    sys.exit(2)
dev = torch.device("cuda" if usable and not force_cpu else "cpu"); R["device"] = str(dev)

# gnubg.wd: magic, version, then six nets (contact, race, crashed, pruning contact, crashed, race)
def read_nets(path):
    d = open(path, "rb").read(); off = 8; nets = []
    for _ in range(6):
        ci, ch, co, _t = struct.unpack_from("iiii", d, off); bh, bo = struct.unpack_from("ff", d, off + 16); off += 24
        hw = np.frombuffer(d, np.float32, ci * ch, off).reshape(ci, ch); off += 4 * ci * ch
        ow = np.frombuffer(d, np.float32, ch * co, off).reshape(co, ch); off += 4 * ch * co
        ht = np.frombuffer(d, np.float32, ch, off); off += 4 * ch
        ot = np.frombuffer(d, np.float32, co, off); off += 4 * co
        nets.append((hw, ow, ht, ot, bh, bo))
    return nets
hw, ow, ht, ot, bh, bo = read_nets(os.path.join(os.environ["YG_DATA"], "gnubg.wd"))[0]
W1 = torch.tensor(hw.copy(), device=dev); B1 = torch.tensor(ht.copy(), device=dev)
W2 = torch.tensor(ow.T.copy(), device=dev); B2 = torch.tensor(ot.copy(), device=dev)
E = torch.tensor(np.array([np.exp(k / 10.0) / 10.0 for k in range(100)] + [np.exp(9.9) / 10.0], dtype=np.float32), device=dev)

def sig_table(x):
    """gnubg's 1 / (1 + e^x) by its table: the same steps as its vector code"""
    neg = x < 0; a = torch.clamp(x.abs(), max=10.0) * 10.0; i = a.to(torch.int32)
    c = 1.0 / (((a - i.to(torch.float32)) + 10.0) * E[i.long()] + 1.0)
    return torch.where(neg, 1.0 - c, c)
def sig_true(x): return torch.sigmoid(-x)
def net(x, sig): return sig((sig((x @ W1 + B1) * -bh) @ W2 + B2) * -bo)
# base inputs of a point by its number of chequers: points, and the bar
PT = torch.tensor([[0, 0, 0, 0], [1, 0, 0, 0], [0, 1, 0, 0]] + [[0, 0, 1, (n - 3) / 2] for n in range(3, 16)], dtype=torch.float32, device=dev)
BAR = torch.tensor([[0, 0, 0, 0], [1, 0, 0, 0], [1, 1, 0, 0]] + [[1, 1, 1, (n - 3) / 2] for n in range(3, 16)], dtype=torch.float32, device=dev)
def inputs_2a(boards, extra):
    b = boards.long().view(-1, 2, 25)
    base = torch.cat([PT[b[:, :, :24]], BAR[b[:, :, 24:]]], dim=2).view(-1, 200)
    return torch.cat([base, extra], dim=1)

# positions and their inputs from this engine
L = yg.load(); N = 262144
pool = (yg.Board * (2 * N))(); L.yg_gen_positions(4242, 2 * N, pool, 10, 0)
inp = np.zeros((2 * N, 250), np.float32); cls = np.zeros(2 * N, np.int32)
t = time.perf_counter()
L.yg_encode_only(pool, 2 * N, inp.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), cls.ctypes.data_as(ctypes.POINTER(ctypes.c_int)))
R["cpu_encode_positions_per_second_1thread"] = 2 * N / (time.perf_counter() - t)
keep = np.nonzero(cls == 10)[0][:N]; n = len(keep)
X = np.ascontiguousarray(inp[keep]); boards = np.ctypeslib.as_array(pool).reshape(2 * N, 50)[keep].astype(np.uint8)
ref = np.zeros((n, 5), np.float32)
L.yg_net_batch(2, X.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), n, ref.ctypes.data_as(ctypes.POINTER(yg.Out5)), 0)
# check: the 2a inputs are the encoder's inputs
with torch.no_grad():
    chk = inputs_2a(torch.tensor(boards[:4096], device=dev), torch.tensor(X[:4096, 200:], device=dev)).cpu().numpy()
    R["layout2a_inputs_identical"] = bool((chk == X[:4096]).all())
    for name, sig in (("table", sig_table), ("true", sig_true)):
        o = net(torch.tensor(X[:65536], device=dev), sig).cpu().numpy()
        d = np.abs(o - ref[:65536]); R[f"net_{name}_sigmoid_vs_exact"] = {"largest": float(d.max()), "mean": float(d.mean()), "identical_fraction": float((d == 0).mean())}
print({k: v for k, v in R.items() if "sigmoid" in k or "identical" in k}, flush=True)

def sync():
    if dev.type == "cuda": torch.cuda.synchronize()
pin = dev.type == "cuda"
Xt = torch.from_numpy(X); Bt = torch.from_numpy(boards); Et = torch.from_numpy(np.ascontiguousarray(X[:, 200:]))
if pin: Xt, Bt, Et = Xt.pin_memory(), Bt.pin_memory(), Et.pin_memory()
rows = []
with torch.no_grad():
    for B in (256, 1024, 4096, 16384, 65536, 262144):
        if B > n: break
        reps = max(3, min(200, (1 << 21) // B))
        for layout in ("1", "2a"):
            for name, sig in (("table", sig_table), ("true", sig_true)):
                def whole():
                    for r in range(reps):
                        s = (r * B) % (n - B + 1)
                        if layout == "1": x = Xt[s:s + B].to(dev, non_blocking=True)
                        else: x = inputs_2a(Bt[s:s + B].to(dev, non_blocking=True), Et[s:s + B].to(dev, non_blocking=True))
                        net(x, sig).cpu()
                    sync()
                xg = Xt[:B].to(dev); bg = Bt[:B].to(dev); eg = Et[:B].to(dev)
                def compute():
                    for r in range(reps):
                        net(xg if layout == "1" else inputs_2a(bg, eg), sig)
                    sync()
                res = {"batch": B, "layout": layout, "sigmoid": name}
                for label, f in (("with_transfers", whole), ("compute_only", compute)):
                    f(); best = 1e99
                    for _ in range(3):
                        t = time.perf_counter(); f(); best = min(best, time.perf_counter() - t)
                    res[label + "_positions_per_second"] = B * reps / best; res[label + "_milliseconds_per_batch"] = 1000 * best / reps
                rows.append(res); print(res, flush=True)
R["rows"] = rows
if args: json.dump(R, open(args[0], "w"), indent=1)
