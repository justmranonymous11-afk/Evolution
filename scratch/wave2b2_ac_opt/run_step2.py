import json
import pathlib
import re
import shutil
import subprocess
import sys


def run(cmd, log_path=None):
    p = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if log_path:
        pathlib.Path(log_path).write_text(p.stdout, encoding="utf-8")
    return p.returncode, p.stdout


def main():
    frozen = [
        "verification/gates.toml",
        "sim-world/src/flux.rs",
        "verification/src/bench.rs",
        "scripts/static_audit.py",
        "scripts/bench_ac.py",
        "sim-life/src/mechanics/quad_avx2.rs",
    ]
    rc, out = run(["git", "diff", "--exit-code", "7c0d4f9", "--"] + frozen)
    print(f"FROZEN_RC={rc}")
    if rc != 0:
        print(out)
        sys.exit(rc)

    ban_re = re.compile(r"\.(mul_add|sqrt|sin|cos)\(")
    ban_hits = []
    for path in [
        "sim-life/src/mechanics.rs",
        "sim-life/src/mechanics/proto3_simd.rs",
        "sim-life/src/mechanics/legged_oct_avx2.rs",
    ]:
        for idx, line in enumerate(pathlib.Path(path).read_text(encoding="utf-8").splitlines(), 1):
            if ban_re.search(line):
                ban_hits.append(f"{path}:{idx}: {line.strip()}")
    print(f"MATH_BAN_HITS={len(ban_hits)}")
    if ban_hits:
        print("\n".join(ban_hits[:20]))
        sys.exit(1)

    rc, out = run(["python", "scripts/static_audit.py"])
    print("STATIC_AUDIT:", out.strip())
    if rc != 0:
        sys.exit(rc)

    rc, out = run(["cargo", "build", "--release", "--workspace"], "scratch/wave2b2_ac_opt/cargo_build_clean.log")
    warns = [ln for ln in out.splitlines() if ln.strip().startswith("warning:")]
    print(f"BUILD_RC={rc} WARNING_LINES={len(warns)}")
    for w in warns[:20]:
        print(" ", w)
    if rc != 0 or len(warns) > 0:
        print(out[-2000:])
        sys.exit(rc if rc != 0 else 2)

    rc, out = run(
        ["cargo", "test", "--release", "--workspace", "--", "--test-threads=1"],
        "scratch/wave2b2_ac_opt/cargo_test_clean.log",
    )
    print(f"TEST_RC={rc}")
    for ln in out.splitlines():
        if ln.startswith("test result:") or "FAILED" in ln or "panicked at" in ln:
            print(" ", ln)
    if rc != 0:
        sys.exit(rc)

    rc, out = run(
        [
            r"target\release\verification.exe",
            "step0-check",
            "--ckpt",
            r"target\astra63_replay_b0_30\pilot_20261130_40000.gnsz",
            "--out",
            r"scratch\wave2b2_ac_opt",
        ],
        "scratch/wave2b2_ac_opt/step0_clean.log",
    )
    print(f"STEP0_RC={rc}")
    print(out.strip())
    if rc != 0:
        sys.exit(rc)

    rc, out = run(
        [
            "python",
            "scripts/bench_ac.py",
            "--mode",
            "saturation-bench",
            "--settle",
            "45",
            "--defender-max",
            "8.0",
            "--retries",
            "5",
            "--out",
            r"artifacts\performance.json",
        ],
        "scratch/wave2b2_ac_opt/perf_refresh.log",
    )
    print(f"BENCH_AC_RC={rc}")
    print(out.strip())
    if rc != 0:
        sys.exit(rc)

    perf = json.loads(pathlib.Path("artifacts/performance.json").read_text(encoding="utf-8"))
    xpbd = next(p["measured_core_ms_per_tick"] for p in perf["phases"] if p["phase"] == "xpbd")
    tps = perf["measured_8thread_saturated_tps"]
    passed = perf["passed"]
    wall_ms = perf.get("measured_total_core_ms_per_tick")
    telem = pathlib.Path("artifacts/performance.json.telemetry.json")
    if telem.exists():
        shutil.copy2(telem, "scratch/wave2b2_ac_opt/perf_refresh_telemetry.json")
        tjson = json.loads(telem.read_text(encoding="utf-8"))
        verdict = tjson.get("final_verdict")
        telem.unlink()
    else:
        verdict = "NO_TELEMETRY"
    for p in pathlib.Path("artifacts").glob("performance_contended_*.json"):
        p.unlink()
    print(f"PERF_SUMMARY: verdict={verdict} passed={passed} tps={tps:.2f} xpbd_ms={xpbd:.4f} wall_ms={wall_ms:.4f}")
    if not (verdict == "CLEAN_OK" and passed and tps >= 400.0 and xpbd <= 10.12 and wall_ms <= 20.0):
        sys.exit(3)


if __name__ == "__main__":
    main()
