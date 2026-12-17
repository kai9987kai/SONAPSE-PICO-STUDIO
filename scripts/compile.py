"""Build Studio against the byte-for-byte GitLab source snapshot (offline)."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = Path("native/upstream")
BUILD = Path("native/build")
ZIG = [sys.executable, "-m", "ziglang"]
FLAGS = [
    "-std=c99", "-O3", "-fassociative-math", "-fno-signed-zeros",
    "-fno-trapping-math", "-Inative/upstream/src",
]
# Request the same reduction tree on both builds. LLVM scalarizes the
# baseline lanes without requiring the browser to support SIMD instructions.
WASM = [
    "-target", "wasm32-wasi", "-mexec-model=reactor",
    "-Wl,--max-memory=134217728", "-Wl,-z,stack-size=131072",
    "-mllvm", "-force-vector-width=4", "-mllvm", "-force-vector-interleave=2",
]
RUNTIME = UPSTREAM / "src/pico_runtime.c"
SUFFIX = ".exe" if os.name == "nt" else ""


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compile_c(target, *args, record=False):
    print("Building", target, flush=True)
    invocation = ["cc", *FLAGS, *args, "-o", target]
    subprocess.run([*ZIG, *invocation], check=True)
    print(sha(target), target, flush=True)
    if record:
        # Keep exact build arguments beside the ignored build products. The
        # verifier binds this metadata to the file digest before publication.
        triple = ["-target", args[args.index("-target") + 1]] if "-target" in args else []
        lines = subprocess.check_output([*ZIG, "cc", *triple, "--version"], text=True).splitlines()
        sources = [p for p in args if isinstance(p, Path) or str(p).endswith(".c")]
        sources.append(UPSTREAM / "src/pico_runtime.h")
        receipt = {
            "sha256": sha(target),
            "zig": subprocess.check_output([*ZIG, "version"], text=True).strip(),
            "clang": lines[0],
            "target": next(line.split(": ", 1)[1] for line in lines if line.startswith("Target: ")),
            "command": ["python", "-m", "ziglang", *[Path(v).as_posix() if isinstance(v, Path) else v
                                                   for v in invocation]],
            "sources": {Path(p).as_posix(): sha(Path(p)) for p in sources},
            "scriptSHA256": sha(Path(__file__)),
        }
        (BUILD / (target.name + ".json")).write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf8")


def static_test():
    # The hooks in upstream/scripts/test_static.c instrument only the runtime.
    obj = BUILD / "instrumented.o"
    exe = BUILD / ("test_static" + SUFFIX)
    redirects = ["-D" + f + "=test_" + f for f in ("malloc", "calloc", "realloc", "free")]
    compile_c(obj, *redirects, "-c", RUNTIME)
    compile_c(exe, UPSTREAM / "scripts/test_static.c", obj, "-lm")
    subprocess.run([exe.resolve()], cwd=UPSTREAM, check=True)


def main():
    os.chdir(ROOT)
    parser = argparse.ArgumentParser(description=__doc__)
    subset = parser.add_mutually_exclusive_group()
    subset.add_argument("--native", action="store_true", help="only build the host CLI")
    subset.add_argument("--wasm", action="store_true", help="only build the browser modules")
    subset.add_argument("--arm64", action="store_true", help="only build the Windows ARM64 CLI")
    parser.add_argument("--test-static", action="store_true", help="also run the upstream heap-free C suite")
    args = parser.parse_args()

    pin = json.loads(Path("native/pin.json").read_text(encoding="utf-8"))
    for name, expected in pin["sha256"].items():
        if sha(UPSTREAM / name) != expected:
            raise SystemExit("Source hash mismatch: " + name)
    print("C99 source verified", pin["commit"], flush=True)
    version = subprocess.check_output([*ZIG, "version"], text=True).strip()
    print("Zig", version, flush=True)
    if version != "0.17.1":
        print("This build was tested with ziglang==0.17.1. Recheck numerical parity.")

    BUILD.mkdir(parents=True, exist_ok=True)
    if args.arm64:
        # Isolate MinGW import libraries from caches for the default target.
        os.environ["ZIG_GLOBAL_CACHE_DIR"] = str(ROOT / ".work/zig-arm-cache")
        compile_c(BUILD / "pico_cli_arm64.exe", RUNTIME, UPSTREAM / "src/pico_cli.c",
                  "-target", "aarch64-windows-gnu", "-lm", "-lpsapi", record=True)
    elif not args.wasm:
        winlibs = ["-lpsapi"] if os.name == "nt" else []
        compile_c(BUILD / ("pico_cli" + SUFFIX), RUNTIME, UPSTREAM / "src/pico_cli.c", "-lm", *winlibs, record=True)
    if not (args.native or args.arm64):
        Path("wasm").mkdir(exist_ok=True)
        for name, extra in [("pico", []), ("pico-simd", ["-msimd128"])]:
            compile_c(Path("wasm") / (name + ".wasm"), RUNTIME,
                      "native/bindings/studio.c", *WASM, *extra, "-s", record=True)
    if args.test_static:
        static_test()


if __name__ == "__main__":
    main()
