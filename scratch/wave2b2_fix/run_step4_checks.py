import json
import pathlib
import re
import shutil
import subprocess
import sys

ROOT = pathlib.Path(r"C:\Users\George\.gemini\antigravity\scratch\evolution\Evolution")


def main() -> int:
    log_path = ROOT / "scratch" / "wave2b2_fix" / "cargo_test_release.log"
    log = log_path.read_text(encoding="utf-8")
    summaries = re.findall(r"test result: ok\. (\d+) passed; (\d+) failed; (\d+) ignored;", log)
    tot_p = sum(int(x[0]) for x in summaries)
    tot_f = sum(int(x[1]) for x in summaries)
    tot_i = sum(int(x[2]) for x in summaries)
    warns = re.findall(r"^warning:", log, re.M)
    print(f"TEST_TALLY: suites={len(summaries)} passed={tot_p} failed={tot_f} ignored={tot_i} warnings={len(warns)}")
    assert tot_f == 0 and tot_p >= 545 and len(warns) == 0

    frozen = [
        "verification/gates.toml",
        "sim-world/src/flux.rs",
        "verification/src/bench.rs",
        "scripts/static_audit.py",
        "scripts/bench_ac.py",
        "sim-life/src/mechanics/quad_avx2.rs",
    ]
    d = subprocess.run(["git", "diff", "7c0d4f9", "--"] + frozen, cwd=ROOT, capture_output=True, text=True, check=True)
    assert d.stdout.strip() == "", f"FROZEN DIFF NONEMPTY:\n{d.stdout}"
    print("FROZEN_DIFF=0")

    sa = subprocess.run(
        ["python", "scripts/static_audit.py", "--with-self-test"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    print("STATIC_AUDIT_TAIL:", sa.stdout.splitlines()[-3:])
    sa_obj = json.loads(sa.stdout.splitlines()[-1])
    assert sa_obj["ok"] is True and sa_obj["finding_count"] == 0 and sa_obj["self_test"]["passed"] == 235 and sa_obj["self_test"]["total"] == 235

    sealed_pats = [str(20261226 + k) for k in range(5)]
    sealed_hits = []
    sqrt_hits = []
    for top in ["protocol", "sim-geo", "sim-life", "sim-patho", "sim-world", "verification", "world-server", "scripts"]:
        for p in (ROOT / top).rglob("*"):
            if p.is_file() and p.suffix in (".rs", ".py", ".toml", ".ts", ".js", ".json"):
                txt = p.read_text(encoding="utf-8", errors="ignore")
                for idx, line in enumerate(txt.splitlines(), 1):
                    for sp in sealed_pats:
                        if sp in line:
                            sealed_hits.append(f"{p}:{idx}:{line.strip()}")
                    if top in ("sim-geo", "sim-life", "sim-patho", "sim-world") and ".sqrt(" in line:
                        sqrt_hits.append(f"{p}:{idx}:{line.strip()}")
    print(f"SEALED_HITS={len(sealed_hits)} SQRT_HITS={len(sqrt_hits)}")
    assert len(sealed_hits) == 0, sealed_hits
    assert len(sqrt_hits) == 0, sqrt_hits

    da = subprocess.run(
        ["python", str(ROOT / "scratch" / "wave2b2_fix" / "disasm_audit.py")],
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    (ROOT / "scratch" / "wave2b2_fix" / "disasm_unwind.log").write_text(da.stdout, encoding="utf-8")
    print(da.stdout.strip())
    assert (
        "FMA_WHOLE_EXE=0" in da.stdout
        and "FMA_MECHANICS=0" in da.stdout
        and "AUDITED_OCT_MONOS=4" in da.stdout
        and "OVER_65536_FRAMES=0" in da.stdout
    )

    bad_dir = ROOT / "scratch" / "wave2b2_fix" / "bad_cap63"
    shutil.rmtree(bad_dir, ignore_errors=True)
    exe = str(ROOT / "target" / "release" / "verification.exe")
    c63 = subprocess.run(
        [
            exe,
            "pilot-taxis",
            "--ticks",
            "16",
            "--seeds",
            "1",
            "--start-seed",
            "98",
            "--diagnostic-strain-cap",
            "63",
            "--save-ckpt",
            str(bad_dir),
            "--out",
            str(bad_dir),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    (ROOT / "scratch" / "wave2b2_fix" / "bad_cap63.log").write_text(
        c63.stdout + "\n" + c63.stderr, encoding="utf-8"
    )
    gnsz_cnt = len(list(bad_dir.glob("*.gnsz"))) if bad_dir.exists() else 0
    print(f"CAP63_RC={c63.returncode} GNSZ_COUNT={gnsz_cnt}")
    assert c63.returncode == 1 and gnsz_cnt == 0

    s0 = subprocess.run(
        [
            exe,
            "step0-check",
            "--ckpt",
            str(ROOT / "target" / "astra63_replay_b0_30" / "pilot_20261130_40000.gnsz"),
            "--out",
            str(ROOT / "scratch" / "wave2b2_fix"),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    print(f"STEP0_RC={s0.returncode}")
    if s0.returncode != 0:
        print(s0.stdout)
        print(s0.stderr)
        return s0.returncode
    s0j = json.loads((ROOT / "scratch" / "wave2b2_fix" / "step0_check.json").read_text(encoding="utf-8"))
    print(s0.stdout.strip())
    assert s0j.get("sat_zero_drift") is True
    assert s0j.get("sat_cand_zero_drift") is True
    assert s0j.get("ckpt_zero_drift") is True
    assert s0j.get("sat_64t_hash_1t") and s0j.get("sat_64t_hash_1t") == s0j.get("sat_64t_hash_8t")
    assert s0j.get("sat_cand_64t_hash_1t") and s0j.get("sat_cand_64t_hash_1t") == s0j.get("sat_cand_64t_hash_8t")
    assert s0j.get("ckpt_512t_legacy_v9_hash") == "26e108ffa16122b10144380804b1c7ea67df1b3745075aeab6ae28ab6786eac4"
    assert s0j.get("ckpt_woken_sexual_spores_preserved") == 124
    print("STEP0_AND_ALL_AUDITS_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
