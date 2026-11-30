"""Cross-platform Gate 1 saturated 9-phase CPU profiler wrapper.
Delegates directly to `target/release/verification saturation-bench` which runs
4,096 free articulated organisms + 16,384 modal-reduced sessile flora."""
import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXE = ".exe" if os.name == "nt" else ""
VERIFICATION = ROOT / "target" / "release" / f"verification{EXE}"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=ROOT / "artifacts")
    out = p.parse_args().out
    res = subprocess.run([str(VERIFICATION), "saturation-bench", "--out", str(out)], cwd=ROOT)
    raise SystemExit(res.returncode)


if __name__ == "__main__":
    main()
