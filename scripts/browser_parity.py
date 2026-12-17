"""Offline Chromium evaluation of Studio source modules, independent of the UI."""
import base64
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import tempfile
import uuid
from datetime import datetime, timezone

from playwright.sync_api import sync_playwright
from compile import FLAGS, WASM


ROOT = Path(__file__).resolve().parents[1]
ENTRY = """
import { open } from './src/runtime/engine.js'
import { inspect, binary, sha, check } from './src/models/format.js'
import { strategies } from './src/memory/planner.js'
import { trace, verify } from './src/benchmarks/trace.js'
import { measure } from './src/benchmarks/measure.js'

const modules = new Map()
window.compileRuntime = async ({backend, data, digest}) => {
  const bytes = binary(data)
  check(await sha(bytes) === digest, 'Unexpected runtime bytes')
  const start = performance.now()
  modules.set(backend, await WebAssembly.compile(bytes))
  return performance.now() - start
}
window.evaluateModel = async ({backend, descriptor, file, fixture, config}) => {
  const bytes = binary(file), raw = binary(fixture)
  const meta = await inspect(bytes, descriptor.sha)
  check(await sha(raw) === descriptor.traceSha, 'Reference checksum mismatch')
  const episodes = trace(raw, meta)
  const wasm = modules.get(backend)
  const rows = []
  for (const opt of strategies) {
    const e = await open(wasm, bytes, opt)
    check(e.info.backend === backend, 'Wrong backend')
    rows.push({...opt, ...verify(e, episodes)})
  }
  const bench = ['pico1','ascent'].includes(descriptor.id)
    ? await measure(wasm, bytes, episodes[0].steps.map(s => s.obs), config)
    : null
  return {id: descriptor.id, backend, episodes: episodes.length, firstSeed:episodes[0].seed, rows, bench}
}
"""


def digest(data):
    return hashlib.sha256(data).hexdigest()


def encode(data):
    return base64.b64encode(data).decode("ascii")


def node(expression):
    return subprocess.check_output(["node", "-e", expression], input=ENTRY.encode()).decode()


def browser_machine(browser):
    """Identify only our headless Chromium binary. The user agent can mask ARM64."""
    if os.name != "nt":
        return None
    import ctypes as ct
    from ctypes import wintypes as wt

    session = browser.new_browser_cdp_session()
    try:
        processes = session.send("SystemInfo.getProcessInfo")["processInfo"]
        pid = next(proc["id"] for proc in processes if proc["type"] == "browser")
    finally:
        session.detach()
    kernel = ct.WinDLL("kernel32", use_last_error=True)
    kernel.OpenProcess.restype = wt.HANDLE
    handle = kernel.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
    if not handle:
        return None
    try:
        path = ct.create_unicode_buffer(32768)
        size = wt.DWORD(len(path))
        if not kernel.QueryFullProcessImageNameW(wt.HANDLE(handle), 0, path, ct.byref(size)):
            return None
        with open(path.value, "rb") as exe:
            exe.seek(0x3C)
            exe.seek(int.from_bytes(exe.read(4), "little"))
            if exe.read(4) == b"PE\0\0":
                return hex(int.from_bytes(exe.read(2), "little"))
    finally:
        kernel.CloseHandle(wt.HANDLE(handle))


def main():
    os.chdir(ROOT)
    bundle = node("""
        const result = require('esbuild').buildSync({
          stdin: {contents: require('node:fs').readFileSync(0,'utf8'), resolveDir:process.cwd()},
          bundle:true, write:false, target:'es2022', platform:'browser', format:'iife'
        })
        process.stdout.write(result.outputFiles[0].text)
    """)
    manifest = json.loads(Path("models/manifest.json").read_text("utf8"))
    config = {"samples": 20, "iters": 128, "warmup": 10, "sessions": 1}
    report = {
        "id": str(uuid.uuid4()), "timestamp": datetime.now(timezone.utc).isoformat(),
        "runtimeCommit": manifest["repositories"]["C99"][1], "config": config,
        "protocol": "Every PTRC episode from reset. Exact actions, max absolute logit error <= 1e-5. Time the first episode repeated with warmup after parity. See docs/BROWSER.md.",
        "reproduce": "python scripts/browser_parity.py",
        "limitations": "One offline headless browser and host. No UI, display or worker transport overhead. Single-step times subject to browser clock quantization.",
        "models": manifest["models"], "bundleSHA256": digest(bundle.encode()),
        "build": {
            "scriptSHA256": digest(Path("scripts/compile.py").read_bytes()),
            "flags": FLAGS + WASM + ["-s"], "simdExtra": ["-msimd128"],
            "ziglangInstalled": importlib.metadata.version("ziglang"),
            "esbuild": node("process.stdout.write(require('esbuild').version)"),
        },
        "environment": {
            "platform": platform.platform(), "arch": platform.machine(),
            "cpu": node("process.stdout.write(require('node:os').cpus()[0].model)"),
            "playwright": importlib.metadata.version("playwright"),
        },
        "runtimes": {}, "runs": [],
    }
    with tempfile.TemporaryDirectory() as tmp, sync_playwright() as pw:
        path = Path(tmp) / "parity.html"
        path.write_text("<!doctype html><title>Local parity runner</title>", encoding="utf8")
        browser = pw.chromium.launch(headless=True)
        context = browser.new_context(offline=True, service_workers="block")
        page = context.new_page()
        page.goto(path.as_uri())
        page.add_script_tag(content=bundle)
        report["environment"]["chromium"] = browser.version
        machine = browser_machine(browser)
        report["environment"]["browserPEMachine"] = machine
        if machine == "0x8664" and platform.machine().lower() in ("arm64", "aarch64"):
            report["limitations"] += " The x64 Chromium process ran under Windows emulation on ARM64."
        report["environment"].update(page.evaluate("""() => ({
          userAgent:navigator.userAgent, logicalThreads:navigator.hardwareConcurrency,
          online:navigator.onLine, crossOriginIsolated
        })"""))
        for backend, name in (("baseline", "pico"), ("simd", "pico-simd")):
            wasm = Path(f"wasm/{name}.wasm").read_bytes()
            sha = digest(wasm)
            ms = page.evaluate("window.compileRuntime", {"backend": backend, "data": encode(wasm), "digest": sha})
            report["runtimes"][backend] = {"sha256": sha, "bytes": len(wasm), "compileMs": ms}
            for m in manifest["models"]:
                print(backend, m["id"], flush=True)
                result = page.evaluate("window.evaluateModel", {
                    "backend": backend, "descriptor": m, "config": config,
                    "file": encode(Path(f"models/{m['id']}.pico").read_bytes()),
                    "fixture": encode(Path(f"fixtures/{m['trace']}.ptrc").read_bytes()),
                })
                report["runs"].append(result)
        browser.close()
    rows = [row for run in report["runs"] for row in run["rows"]]
    report["summary"] = {
        "configurations": len(rows), "passed": sum(r["pass"] for r in rows),
        "steps": sum(r["steps"] for r in rows), "actionMismatches": sum(r["mismatches"] for r in rows),
        "maxLogitError": max(r["maxError"] for r in rows),
    }
    print(report["summary"])
    passed = len(rows) == 16 * len(manifest["models"]) and all(r["pass"] for r in rows)
    report["status"] = "Verified" if passed else "Failed"
    out = Path("benchmarks/browser-parity.json")
    out.write_text(json.dumps(report, allow_nan=False, indent=2) + "\n", encoding="utf8", newline="\n")
    if not passed:
        raise SystemExit("Fixture checks failed. Inspect " + str(out))


if __name__ == "__main__":
    main()
