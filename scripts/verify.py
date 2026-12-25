#!/usr/bin/env python3
"""Cross-platform end-to-end Phase A Gates 1-3 certification runner.
Executes every heavy command sequentially through scripts/heavy.py."""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PY = sys.executable
HEAVY = [PY, str(ROOT / "scripts" / "heavy.py")]
EXE = ".exe" if os.name == "nt" else ""


def run(cmd: list[str], capture_to: Path | None = None) -> None:
    print(f"\n>>> {' '.join(cmd)}", flush=True)
    if capture_to is None:
        res = subprocess.run(cmd, cwd=ROOT)
        if res.returncode != 0:
            raise SystemExit(res.returncode)
    else:
        capture_to.parent.mkdir(parents=True, exist_ok=True)
        res = subprocess.run(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        print(res.stdout, end="", flush=True)
        with capture_to.open("a", encoding="utf-8") as f:
            f.write(res.stdout)
        if res.returncode != 0:
            raise SystemExit(res.returncode)


def main() -> int:
    parser = argparse.ArgumentParser(description="Genesis Engine v2 Phase A Gates 1-3 verifier")
    parser.add_argument("out_dir", nargs="?", default=None, help="Optional fresh evidence output directory")
    parser.add_argument("--out", dest="out_flag", default=None, help="Evidence output directory")
    parser.add_argument("--report", default=None, help="Gate report directory (default: <out>/report or verification/report)")
    parser.add_argument("--fresh", action="store_true", help="Replace evolution and replicates results of another build in the output directory")
    args = parser.parse_args()
    fresh = ["--fresh"] if args.fresh else []
    out_raw = args.out_flag or args.out_dir
    out = Path(out_raw).resolve() if out_raw else (ROOT / "artifacts")
    report = Path(args.report).resolve() if args.report else (ROOT / "verification" / "report")
    out.mkdir(parents=True, exist_ok=True)
    tests_log = out / "tests.log"
    tests_log.write_text("", encoding="utf-8")

    run([PY, str(ROOT / "scripts" / "static_audit.py"), str(out / "static_audit.json")])
    run(HEAVY + ["cargo", "test", "--locked", "--release", "--workspace", "--", "--test-threads=1"], capture_to=tests_log)
    if shutil.which("glslangValidator"):
        run(HEAVY + ["cargo", "test", "--locked", "--release", "--workspace", "--test", "shaders", "--", "--ignored"], capture_to=tests_log)
    else:
        print("glslangValidator is not installed; the shaders were checked by naga alone", flush=True)
    run(["node", str(ROOT / "protocol" / "golden_vectors" / "verify.ts")], capture_to=tests_log)
    run(HEAVY + ["cargo", "build", "--locked", "--release", "--bins"])

    ver = str(ROOT / "target" / "release" / f"verification{EXE}")
    run(HEAVY + [ver, "mechanisms", "--out", str(out)])
    run(HEAVY + [ver, "ablations", "--out", str(out)])
    run(HEAVY + [ver, "saturation-bench", "--out", str(out)])
    run(HEAVY + [ver, "mutations", "--out", str(out)])
    run(HEAVY + [ver, "evolution", "--out", str(out)] + fresh)
    run(HEAVY + [ver, "deep", "--out", str(out)])
    run(HEAVY + [ver, "replicates", "--out", str(out)] + fresh)
    run(HEAVY + [ver, "recovery-origin", "--out", str(out)])
    run(HEAVY + [ver, "audit", "--out", str(out)])
    run(HEAVY + [PY, str(ROOT / "scripts" / "server_evidence.py"), "recovery", "--out", str(out)])
    run(HEAVY + [PY, str(ROOT / "scripts" / "server_evidence.py"), "soak", "--out", str(out)])
    run([PY, str(ROOT / "scripts" / "assess.py"), "--out", str(out), "--report", str(report)])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
