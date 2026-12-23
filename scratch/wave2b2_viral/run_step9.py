import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(r"C:\Users\George\.gemini\antigravity\scratch\evolution\Evolution")
EXE = ROOT / "target" / "release" / "verification.exe"
VIRAL_DIR = ROOT / "scratch" / "wave2b2_viral"
VIRAL_DIR.mkdir(parents=True, exist_ok=True)
BASELINE_JSON = ROOT / "scratch" / "step1_r2_A5_matched" / "pilot_20261224_40000.json"

ARMS = [
    ("arm_4096_2048", 4096, 2048),
    ("arm_16384_2048", 16384, 2048),
    ("arm_16384_8192", 16384, 8192),
]

COMMON_FLAGS = [
    "pilot-taxis",
    "--ticks", "40000",
    "--seeds", "1",
    "--start-seed", "98",
    "--mutation-rate", "0.05",
    "--enable-intralocus-recomb=true",
    "--disable-p1=false",
    "--p2-eps", "0.15",
    "--disable-p3=false",
    "--use-unified-feeding-kernel=true",
    "--use-stock-dependent-sediment=true",
    "--use-prepaid-stroke-escrow=true",
    "--use-age-expenditure-senescence=true",
    "--use-energetic-germination=true",
    "--use-swept-contact-predation=true",
    "--use-non-interpenetrating-birth=true",
    "--disable-optical-relief=true",
    "--use-projected-area-optical=true",
    "--enable-f2-same-layer-par=false",
    "--disable-fixed-rollout-candidates=true",
    "--disable-sh-linear-slip=true",
    "--use-physical-modal-admission=true",
    "--use-settled-interoception=true",
    "--use-funded-target-slew=true",
]


def parse_json_from_text(raw_text: str) -> dict:
    idx = raw_text.find("{")
    if idx < 0:
        raise ValueError("No JSON object start '{' found in output")
    return json.loads(raw_text[idx:])


def load_or_extract_existing(out_json: Path, log_path: Path) -> tuple[dict, float] | None:
    if out_json.exists():
        with open(out_json, "r", encoding="utf-8") as f:
            data = json.load(f)
        if data.get("seeds") and data["seeds"][0].get("seed") == 20261224:
            elapsed = 0.0
            if log_path.exists():
                for line in log_path.read_text(encoding="utf-8", errors="replace").splitlines()[:10]:
                    if line.startswith("ELAPSED_SEC:"):
                        elapsed = float(line.split(":", 1)[1].strip())
                        break
            return data, elapsed

    if log_path.exists():
        text = log_path.read_text(encoding="utf-8", errors="replace")
        rc_ok = False
        elapsed = 0.0
        for line in text.splitlines()[:10]:
            if line.strip() == "RC: 0":
                rc_ok = True
            elif line.startswith("ELAPSED_SEC:"):
                elapsed = float(line.split(":", 1)[1].strip())
        if rc_ok:
            try:
                data = parse_json_from_text(text)
                if data.get("seeds") and data["seeds"][0].get("seed") == 20261224:
                    out_json.parent.mkdir(parents=True, exist_ok=True)
                    with open(out_json, "w", encoding="utf-8") as f:
                        json.dump(data, f, indent=2)
                    return data, elapsed
            except Exception as exc:
                print(f"Warning: could not reuse {log_path}: {exc}", flush=True)
    return None


def extract_seed_metrics(data: dict, source_label: str) -> dict:
    seeds = data.get("seeds", [])
    if not seeds:
        return {"error": f"No seeds in {source_label}"}
    s0 = seeds[0]
    seed_val = s0.get("seed")
    if seed_val != 20261224:
        raise RuntimeError(f"Expected seed 20261224 in {source_label}, got {seed_val}")
    keys_of_interest = [
        "seed",
        "ticks",
        "zero_drift",
        "arena_capacity_audit",
        "cap_telemetry",
        "r2_audit",
        "modal_conv_diag",
        "mut_stats",
        "pred_funnel",
        "d5b_funnel",
        "auto",
        "hetero",
        "cues",
        "clades",
        "top32",
        "reset_heritable_top32",
        "ablation_audit",
        "raw_live_top32",
        "buoyancy_census",
        "senescence_deaths",
        "spore_cap_denied",
        "cap_denied_births",
        "birth_placement_denied",
        "substep_clamp_activations",
        "substep_guard_entries",
        "substep_nonfinite_recoveries",
        "extant_substep_clamp_activations",
        "extant_substep_guard_entries",
        "extant_substep_nonfinite_recoveries",
        "cohort_telemetry",
        "neural_gt05_sub",
        "flat_field_gain",
    ]
    out = {}
    for k in keys_of_interest:
        if k in s0:
            out[k] = s0[k]
    return {"config": data.get("config"), "symmetry_audit": data.get("symmetry_audit"), "seed0": out}


def main() -> int:
    extract_only = "--extract-only" in sys.argv
    if not extract_only and not EXE.exists():
        print(f"ERROR: {EXE} does not exist", file=sys.stderr)
        return 2

    run_records = []
    for name, cap, p2 in ARMS:
        out_dir = VIRAL_DIR / name
        out_dir.mkdir(parents=True, exist_ok=True)
        out_json = out_dir / "pilot_20261224_40000.json"
        log_path = VIRAL_DIR / f"{name}.log"

        cached = load_or_extract_existing(out_json, log_path)
        if cached is not None:
            data, elapsed = cached
            print(f"=== Reused existing {name} (elapsed={elapsed:.2f}s) ===", flush=True)
        elif extract_only:
            print(f"=== Skipped missing {name} in --extract-only mode ===", flush=True)
            continue
        else:
            cmd = (
                [str(EXE)]
                + COMMON_FLAGS
                + [
                    "--diagnostic-strain-cap", str(cap),
                    "--diagnostic-phase2-threshold", str(p2),
                    "--out", str(out_dir),
                ]
            )
            print(f"=== Running {name} (cap={cap}, p2={p2}) ===", flush=True)
            t0 = time.perf_counter()
            proc = subprocess.run(
                cmd,
                cwd=str(ROOT),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            elapsed = time.perf_counter() - t0
            with open(log_path, "w", encoding="utf-8") as lf:
                lf.write(f"CMD: {' '.join(cmd)}\n")
                lf.write(f"RC: {proc.returncode}\nELAPSED_SEC: {elapsed:.2f}\n\n")
                lf.write(proc.stdout)

            print(f"Finished {name}: rc={proc.returncode}, elapsed={elapsed:.2f}s", flush=True)
            if proc.returncode != 0:
                print(f"FAILED {name}! Tail of log:", flush=True)
                print("\n".join(proc.stdout.splitlines()[-40:]), flush=True)
                return 1

            data = parse_json_from_text(proc.stdout)
            with open(out_json, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2)
            print(f"Saved {out_json}", flush=True)

        metrics = extract_seed_metrics(data, str(out_json))
        run_records.append({
            "arm": name,
            "diagnostic_strain_cap": cap,
            "diagnostic_phase2_threshold": p2,
            "elapsed_sec": round(elapsed, 2),
            "json_path": str(out_json),
            "log_path": str(log_path),
            "metrics": metrics,
        })

    baseline_record = None
    if BASELINE_JSON.exists():
        with open(BASELINE_JSON, "r", encoding="utf-8") as f:
            bdata = json.load(f)
        # Note baseline file may be either seed0 directly or {"seeds": [seed0]}
        if "seeds" not in bdata and bdata.get("seed") == 20261224:
            bdata = {"seeds": [bdata]}
        if "seeds" in bdata:
            baseline_record = {
                "arm": "baseline_step1_r2_A5_matched",
                "json_path": str(BASELINE_JSON),
                "metrics": extract_seed_metrics(bdata, str(BASELINE_JSON)),
            }

    summary_json = {
        "baseline": baseline_record,
        "arms": run_records,
    }
    summary_json_path = VIRAL_DIR / "summary_3arm_raw.json"
    with open(summary_json_path, "w", encoding="utf-8") as f:
        json.dump(summary_json, f, indent=2)

    lines = ["# Step 9: 3-Arm Seed-24 (20261224) Viral Capacity Sensitivity\n"]
    if baseline_record:
        bs0 = baseline_record["metrics"]["seed0"]
        lines.append(f"## {baseline_record['arm']}")
        for k in [
            "zero_drift", "r2_audit", "arena_capacity_audit", "cap_telemetry",
            "mut_stats", "modal_conv_diag", "pred_funnel", "d5b_funnel",
            "auto", "hetero", "top32", "reset_heritable_top32",
        ]:
            lines.append(f"- `{k}`: `{json.dumps(bs0.get(k), sort_keys=True)}`")
        lines.append("")

    for rec in run_records:
        s0 = rec["metrics"]["seed0"]
        lines.append(f"## {rec['arm']} (cap={rec['diagnostic_strain_cap']}, p2={rec['diagnostic_phase2_threshold']}, elapsed={rec['elapsed_sec']}s)")
        for k in [
            "zero_drift",
            "r2_audit",
            "arena_capacity_audit",
            "cap_telemetry",
            "mut_stats",
            "modal_conv_diag",
            "pred_funnel",
            "d5b_funnel",
            "auto",
            "hetero",
            "top32",
            "reset_heritable_top32",
        ]:
            lines.append(f"- `{k}`: `{json.dumps(s0.get(k), sort_keys=True)}`")
        lines.append("")

    summary_md_path = VIRAL_DIR / "summary_3arm.md"
    with open(summary_md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print(f"Wrote {summary_json_path} and {summary_md_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
