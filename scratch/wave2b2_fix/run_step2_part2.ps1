$ErrorActionPreference = 'Stop'
Set-Location 'C:\Users\George\.gemini\antigravity\scratch\evolution\Evolution'
$env:CARGO_BUILD_JOBS = '4'
$expectedSha = (Get-Content 'scratch\wave2b2_fix\exe_sha256.txt' -Raw).Trim()
Write-Host ("EXPECTED_EXE_SHA256=" + $expectedSha)

Write-Host "=== 1. Clean AC saturation-bench (--mode saturation-bench --settle 120 --retry-settle 60 --max-wait 300 --defender-max 8 --bg-cpu-max 3 --retries 5) ==="
Remove-Item -Force -ErrorAction SilentlyContinue 'artifacts\performance*.contended*'
Remove-Item -Force -ErrorAction SilentlyContinue 'artifacts\performance.json.telemetry.json'
$ErrorActionPreference = 'Continue'
& python 'scripts\bench_ac.py' --mode saturation-bench --out 'artifacts\performance.json' --settle 120 --retry-settle 60 --max-wait 300 --defender-max 8 --bg-cpu-max 3 --retries 5
$rc = $LASTEXITCODE
$ErrorActionPreference = 'Stop'
Remove-Item -Force -ErrorAction SilentlyContinue 'artifacts\performance*.contended*'
if ($rc -ne 0) { Write-Error "bench_ac.py failed with $rc"; exit $rc }
if (Test-Path 'artifacts\performance.json.telemetry.json') {
    Move-Item -Force 'artifacts\performance.json.telemetry.json' 'scratch\wave2b2_fix\perf_refresh_telemetry.json'
} else {
    Write-Error "Missing artifacts\performance.json.telemetry.json"
    exit 11
}

Write-Host "=== 2. Clean AC saturation-bench-r2b (--settle 60 --retry-settle 45 --max-wait 300 --defender-max 8 --retries 5) ==="
Remove-Item -Force -ErrorAction SilentlyContinue 'scratch\wave2b2_fix\performance_r2b.json*'
Remove-Item -Force -ErrorAction SilentlyContinue 'scratch\wave2b2_fix\performance_r2b_contended*'
$ErrorActionPreference = 'Continue'
& python 'scripts\bench_ac_r2b.py' --out 'scratch\wave2b2_fix\performance_r2b.json' --settle 60 --retry-settle 45 --max-wait 300 --defender-max 8 --retries 5
$r2bRc = $LASTEXITCODE
$ErrorActionPreference = 'Stop'
Remove-Item -Force -ErrorAction SilentlyContinue 'scratch\wave2b2_fix\performance_r2b_contended*'
Write-Host ("R2B_BENCH_RC=" + $r2bRc)
if ($r2bRc -ne 0 -and $r2bRc -ne 5) {
    Write-Error "bench_ac_r2b.py failed unexpectedly with rc=$r2bRc"
    exit $r2bRc
}

Write-Host "=== 3. Verify AC payloads and sidecars ==="
@'
import json
exp = open('scratch/wave2b2_fix/exe_sha256.txt').read().strip().lower()
p1 = json.load(open('artifacts/performance.json'))
t1 = json.load(open('scratch/wave2b2_fix/perf_refresh_telemetry.json'))
p2 = json.load(open('scratch/wave2b2_fix/performance_r2b.json'))
t2 = json.load(open('scratch/wave2b2_fix/performance_r2b.json.telemetry.json'))

assert t1.get('args', {}).get('mode') == 'saturation-bench', f"Wrong mode: {t1.get('args')}"
xpbd1 = [ph['measured_core_ms_per_tick'] for ph in p1['phases'] if ph['phase'] == 'xpbd'][0]
a1 = t1['attempts'][-1]
print('SAT:', {
    'verdict': t1.get('final_verdict'),
    'tps': p1.get('measured_8thread_saturated_tps'),
    'xpbd_ms': xpbd1,
    'total_core_ms': p1.get('wall_derived_total_core_ms'),
    'max_overrun': p1.get('max_phase_overrun_factor'),
    'passed': p1.get('passed'),
    'exe_sha256': t1.get('exe_sha256'),
    'payload_sha256': t1.get('payload_sha256'),
    'checks': a1.get('checks'),
})
assert t1.get('final_verdict') == 'CLEAN_OK'
assert all(bool(v) for v in a1['checks'].values()), f"SAT checks failed: {a1['checks']}"
assert t1.get('exe_sha256', '').lower() == exp, 'SAT sidecar sha mismatch!'
assert p1.get('passed') is True, 'SAT failed gate!'
assert p1.get('measured_8thread_saturated_tps', 0) >= 400.0, 'SAT TPS < 400!'
assert xpbd1 <= 10.12, f'SAT xpbd {xpbd1} > 10.12!'

a2 = t2['attempts'][-1]
d2 = p2.get('r2b_work_diagnostics') or {}
print('R2B:', {
    'verdict': t2.get('final_verdict'),
    'tps': p2.get('measured_8thread_saturated_tps'),
    'xpbd_core_ms': p2.get('xpbd_core_ms'),
    'total_core_ms': p2.get('wall_derived_total_core_ms'),
    'diag': d2,
    'exe_sha256': t2.get('exe_sha256'),
    'payload_sha256': t2.get('payload_sha256'),
    'checks': a2.get('checks'),
})
assert t2.get('final_verdict') in ('CLEAN_OK', 'BENCH_GATE_FAILED')
assert all(bool(v) for v in a2['checks'].values()), f"R2B checks failed: {a2['checks']}"
assert t2.get('exe_sha256', '').lower() == exp, 'R2B sidecar sha mismatch!'
for k in ('in_run_perf', 'in_run_def', 'in_run_util', 'checks'):
    assert k in a2 and a2[k] is not None, f'R2B attempt missing {k}!'
assert d2.get('work_closure_ok') is True
assert d2.get('diag_hash_matches_timed') is True
assert d2.get('work_closure_violations') == 0
assert d2.get('work_unaudited_ticks') == 0
assert d2.get('work_nonfinite_ticks') == 0
assert d2.get('timed_audited_quad_hits', 0) > 0
assert d2.get('timed_audited_leg_oct_hits', 0) > 0
assert p2.get('workload_hashes_match') is True
assert p2.get('world_audit_passed') is True
print('AC_VERIFICATION_OK=True')
'@ | python -
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "=== 4. Full-flag Seed-24 16384/2048 40k pilot + inspect-world ==="
Remove-Item -Recurse -Force -ErrorAction SilentlyContinue 'scratch\wave2b2_fix\arm_16384_2048'
Remove-Item -Force -ErrorAction SilentlyContinue 'scratch\wave2b2_fix\arm_16384_2048.log'
New-Item -ItemType Directory -Force -Path 'scratch\wave2b2_fix\arm_16384_2048' | Out-Null
$ErrorActionPreference = 'Continue'
& 'target\release\verification.exe' pilot-taxis --ticks 40000 --seeds 1 --start-seed 98 --mutation-rate 0.05 --enable-intralocus-recomb=true --disable-p1=false --p2-eps 0.15 --disable-p3=false --use-unified-feeding-kernel=true --use-stock-dependent-sediment=true --use-prepaid-stroke-escrow=true --use-age-expenditure-senescence=true --use-energetic-germination=true --use-swept-contact-predation=true --use-non-interpenetrating-birth=true --disable-optical-relief=true --use-projected-area-optical=true --enable-f2-same-layer-par=false --disable-fixed-rollout-candidates=true --disable-sh-linear-slip=true --use-physical-modal-admission=true --use-settled-interoception=true --use-funded-target-slew=true --diagnostic-strain-cap 16384 --diagnostic-phase2-threshold 2048 --save-ckpt 'scratch\wave2b2_fix\arm_16384_2048' --out 'scratch\wave2b2_fix\arm_16384_2048' > 'scratch\wave2b2_fix\arm_16384_2048.log' 2>&1
$rc = $LASTEXITCODE
$ErrorActionPreference = 'Stop'
Write-Host ("PILOT_RC=" + $rc)
if ($rc -ne 0) { Write-Error "pilot-taxis exited $rc"; exit $rc }

$ErrorActionPreference = 'Continue'
& 'target\release\verification.exe' inspect-world --ckpt 'scratch\wave2b2_fix\arm_16384_2048\pilot_20261224_40000.gnsz' > 'scratch\wave2b2_fix\inspect_ckpt.log' 2>&1
$rc = $LASTEXITCODE
$ErrorActionPreference = 'Stop'
Write-Host ("INSPECT_RC=" + $rc)
if ($rc -ne 0) { Write-Error "inspect-world failed with $rc"; exit $rc }

@'
import json
r = json.load(open('scratch/wave2b2_fix/arm_16384_2048/pilot_20261224_40000.json'))
ca = r.get('conservation_audit') or {}
sc = (r.get('r2_audit') or {}).get('stroke_counters') or {}
aca = r.get('arena_capacity_audit') or {}
print('PILOT_SUMMARY:', {
    'use_funded_target_slew': r.get('use_funded_target_slew'),
    'zero_drift': r.get('zero_drift'),
    'conservation_audit': ca,
    'stroke_counters': {
        'work_closure_violations': sc.get('work_closure_violations'),
        'work_unaudited_ticks': sc.get('work_unaudited_ticks'),
        'work_nonfinite_ticks': sc.get('work_nonfinite_ticks'),
        'work_max_excess_j': sc.get('work_max_excess_j'),
        'work_audited_ticks': sc.get('work_audited_ticks'),
        'work_funded_audited_ticks': sc.get('work_funded_audited_ticks'),
        'audited_quad_hits': sc.get('audited_quad_hits'),
        'audited_quad_budget_fallbacks': sc.get('audited_quad_budget_fallbacks'),
    },
    'arena_capacity_audit': {
        'active_strains': aca.get('active_strains'),
        'peak_arena_occupancy': aca.get('peak_arena_occupancy'),
        'total_capacity_refusals': aca.get('total_capacity_refusals'),
        'strain_cap': aca.get('strain_cap'),
        'phase2_prune_threshold': aca.get('phase2_prune_threshold'),
    },
})
assert r.get('use_funded_target_slew') is True
assert r.get('zero_drift') is True
assert ca.get('world_audit_ok') is True
assert ca.get('elemental_zero_drift') is True
assert all(v == '0' for v in ca.get('elemental_deltas_umol', {}).values())
assert ca.get('living_water_delta_umol') == 0
assert ca.get('living_organic_delta_umol') == 0
assert ca.get('particle_partition_delta_umol') == 0
assert ca.get('orphan_infected_hosts') == 0
assert ca.get('duplicate_host_owners') == 0
assert sc.get('work_closure_violations') == 0
assert sc.get('work_unaudited_ticks') == 0
assert sc.get('work_nonfinite_ticks') == 0
assert sc.get('work_max_excess_j') == 0.0
assert aca.get('total_capacity_refusals') == 0

insp = json.loads(open('scratch/wave2b2_fix/inspect_ckpt.log', encoding='utf-8').read())
print('INSPECT_SUMMARY:', {
    'checkpoint_format_version': insp.get('checkpoint_format_version'),
    'checkpoint_provenance_notes': insp.get('checkpoint_provenance_notes'),
    'zero_drift': insp.get('zero_drift'),
    'active_strains': (insp.get('arena_capacity_audit') or {}).get('active_strains'),
    'peak_arena_occupancy': (insp.get('arena_capacity_audit') or {}).get('peak_arena_occupancy'),
    'strain_cap': (insp.get('arena_capacity_audit') or {}).get('strain_cap'),
    'phase2_prune_threshold': (insp.get('arena_capacity_audit') or {}).get('phase2_prune_threshold'),
})
assert insp.get('checkpoint_format_version') == 15
assert insp.get('checkpoint_provenance_notes') == []
assert insp.get('zero_drift') is True
print('PILOT_AND_INSPECT_OK=True')
'@ | python -
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "STEP2_PART2_DONE=True"
