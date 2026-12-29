"""make_wheel.py [OUTDIR] : a wheel of what a rollout needs at run time (default OUTDIR: dist/ here), and the sha256 of each file in it, for a program that wants to pin them.

Run it with .venv-gpu/bin/python (gpu/setup.sh). It builds libyg.so and the GPU kernel afresh from this source in a temporary folder, never from build/, and puts in what a rollout needs at run time,
in the folders it has here (roll.py and yg.py find each other and the two built files by them):
  yourgo_rollouts/{gpu/roll.py, gpu/cube_tables.py, bench/yg.py, build/libyg.so, build/yg_gpu.cubin}
Not the kernel compiler (NVRTC) nor gnubg: the Python it is installed in must have the gnubg it was proved against. The same source gives the same bytes. VERSION goes up with any change to those files.
The licences go with it (COPYING, LICENSE, LICENSE.SFMT)."""
import base64, hashlib, os, subprocess, sys, tempfile, zipfile
VERSION = "0.1.0"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TAG = "py3-none-linux_x86_64"
META = f"Metadata-Version: 2.1\nName: yourgo-rollouts\nVersion: {VERSION}\nSummary: gnubg's rollouts on an NVIDIA card (sm_86)\nLicense: GPL-3.0-or-later AND BSD-3-Clause\n"
WHEEL = f"Wheel-Version: 1.0\nGenerator: make_wheel.py\nRoot-Is-Purelib: false\nTag: {TAG}\n"


def main():
    out = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "dist"))
    os.makedirs(out, exist_ok=True)
    read = lambda p: open(p, "rb").read()
    with tempfile.TemporaryDirectory() as b:
        subprocess.run(["make", "-s", "-C", ROOT, f"B={b}", f"{b}/libyg.so"], check=True)
        subprocess.run([sys.executable, "-B", f"{ROOT}/gpu/build_kernel.py", f"{b}/yg_gpu.cubin"], check=True, stdout=subprocess.DEVNULL)
        code = {"gpu/roll.py": read(f"{ROOT}/gpu/roll.py"), "gpu/cube_tables.py": read(f"{ROOT}/gpu/cube_tables.py"), "bench/yg.py": read(f"{ROOT}/bench/yg.py"),
                "build/libyg.so": read(f"{b}/libyg.so"), "build/yg_gpu.cubin": read(f"{b}/yg_gpu.cubin")}
    info = f"yourgo_rollouts-{VERSION}.dist-info"
    files = {f"yourgo_rollouts/{k}": v for k, v in code.items()}
    files |= {f"{info}/METADATA": META.encode(), f"{info}/WHEEL": WHEEL.encode(), f"{info}/COPYING": read(f"{ROOT}/COPYING"), f"{info}/LICENSE": read(f"{ROOT}/LICENSE"), f"{info}/LICENSE.SFMT": read(f"{ROOT}/LICENSE.SFMT")}
    digest = lambda v: base64.urlsafe_b64encode(hashlib.sha256(v).digest()).decode().rstrip("=")
    files[f"{info}/RECORD"] = ("".join(f"{k},sha256={digest(v)},{len(v)}\n" for k, v in files.items()) + f"{info}/RECORD,,\n").encode()
    path = os.path.join(out, f"yourgo_rollouts-{VERSION}-{TAG}.whl")
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        for k, v in files.items():
            i = zipfile.ZipInfo(k, (2026, 1, 1, 0, 0, 0)); i.external_attr = 0o644 << 16; i.compress_type = zipfile.ZIP_DEFLATED; z.writestr(i, v)
    print(path)
    print(f'ADOPTED_ROLLOUTS = "{VERSION}"')
    for k, v in code.items(): print(f'    "{k}": "{hashlib.sha256(v).hexdigest()}",')


main()
