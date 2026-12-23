import argparse
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(r"C:\Users\George\.gemini\antigravity\scratch\evolution\Evolution")
REV_DIR = ROOT / "scratch" / "wave2b2_review"

REVIEWS = {
    "sol62": (
        "gpt-6.2-sol",
        REV_DIR / "prompt_sol62_r10.md",
        REV_DIR / "sol62_r10.md",
        REV_DIR / "sol62_r10_stderr.log",
    ),
    "astra63": (
        "gpt-6.3-astra",
        REV_DIR / "prompt_astra63_r7.md",
        REV_DIR / "astra63_r7.md",
        REV_DIR / "astra63_r7_stderr.log",
    ),
}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", choices=["sol62", "astra63", "all"], default="all")
    args = parser.parse_args()

    codex_bin = shutil.which("codex")
    if not codex_bin:
        print("ERROR: codex binary/shim not found on PATH", file=sys.stderr)
        return 2

    order = ["sol62", "astra63"] if args.only == "all" else [args.only]
    for label in order:
        model, prompt_path, out_path, log_path = REVIEWS[label]
        print(f"=== Running {label} ({model}, xhigh) ===", flush=True)
        t0 = time.perf_counter()
        with open(prompt_path, "r", encoding="utf-8") as pf:
            proc = subprocess.run(
                [
                    codex_bin,
                    "exec",
                    "--skip-git-repo-check",
                    "-m",
                    model,
                    "-c",
                    "model_reasoning_effort=xhigh",
                    "-o",
                    str(out_path),
                    "-",
                ],
                cwd=str(ROOT),
                stdin=pf,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
        elapsed = time.perf_counter() - t0
        log_path.write_text(
            f"MODEL: {model}\nRC: {proc.returncode}\nELAPSED_SEC: {elapsed:.2f}\n\n{proc.stdout}",
            encoding="utf-8",
        )
        size = out_path.stat().st_size if out_path.exists() else 0
        print(
            f"Finished {label}: rc={proc.returncode}, elapsed={elapsed:.2f}s, out_exists={out_path.exists()}, size={size}",
            flush=True,
        )
        if proc.returncode != 0 or not out_path.exists() or size == 0:
            print(
                f"ERROR in {label}! Output tail:\n" + "\n".join(proc.stdout.splitlines()[-40:]),
                flush=True,
            )
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
