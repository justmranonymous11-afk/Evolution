$ErrorActionPreference = 'Stop'
Set-Location 'C:\Users\George\.gemini\antigravity\scratch\evolution\Evolution'
$expectedSha = (Get-Content 'scratch\wave2b2_fix\exe_sha256.txt' -Raw).Trim().ToLower()

Write-Host "=== 1. Re-run live clean AC saturation-bench-r2b ==="
Remove-Item -Force -ErrorAction SilentlyContinue 'scratch\wave2b2_fix\performance_r2b.json*'
Remove-Item -Force -ErrorAction SilentlyContinue 'scratch\wave2b2_fix\performance_r2b_contended*'
$ErrorActionPreference = 'Continue'
& python 'scripts\bench_ac_r2b.py' --out 'scratch\wave2b2_fix\performance_r2b.json' --settle 60 --retry-settle 60 --max-wait 300 --defender-max 8 --retries 5
$r2bRc = $LASTEXITCODE
$ErrorActionPreference = 'Stop'
Remove-Item -Force -ErrorAction SilentlyContinue 'scratch\wave2b2_fix\performance_r2b_contended*'
Write-Host ("LIVE_R2B_RC=" + $r2bRc)
if ($r2bRc -ne 5) { Write-Error "Expected rc=5 on live R2B pre-perf-close, got $r2bRc"; exit 9 }

@'
import hashlib, json
from pathlib import Path
exp = Path('scratch/wave2b2_fix/exe_sha256.txt').read_text().strip().lower()
p_path = Path('scratch/wave2b2_fix/performance_r2b.json')
p_sha = hashlib.sha256(p_path.read_bytes()).hexdigest().lower()
p2 = json.loads(p_path.read_text(encoding='utf-8'))
t2 = json.loads(Path('scratch/wave2b2_fix/performance_r2b.json.telemetry.json').read_text(encoding='utf-8'))
a2 = t2['attempts'][-1]
print('LIVE_R2B_VERIFIED:', {
    'verdict': t2.get('final_verdict'),
    'exit_code': t2.get('exit_code'),
    'exe_sha256_match': t2.get('exe_sha256', '').lower() == exp,
    'payload_sha256_match': t2.get('payload_sha256', '').lower() == p_sha,
    'checks': a2.get('checks'),
    'tps8': round(p2['measured_8thread_saturated_tps'], 2),
    'xpbd_ms': round(p2['xpbd_core_ms'], 4),
    'work_closure_ok': p2['r2b_work_diagnostics']['work_closure_ok'],
    'diag_hash_matches_timed': p2['r2b_work_diagnostics']['diag_hash_matches_timed'],
})
assert t2['final_verdict'] == 'BENCH_GATE_FAILED'
assert t2['exit_code'] == 5
assert t2['exe_sha256'].lower() == exp
assert t2['payload_sha256'].lower() == p_sha
assert all(bool(v) for v in a2['checks'].values())
assert p2['r2b_work_diagnostics']['work_closure_ok'] is True
assert p2['r2b_work_diagnostics']['diag_hash_matches_timed'] is True
assert p2['r2b_work_diagnostics']['work_closure_violations'] == 0
'@ | python -
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "=== 2. Run 10-case fault-injection test_r2b_wrapper.py ==="
$ErrorActionPreference = 'Continue'
& python 'scratch\wave2b2_fix\test_r2b_wrapper.py' 2>&1 | Tee-Object -FilePath 'scratch\wave2b2_fix\test_r2b_wrapper.log'
$rc = $LASTEXITCODE
$ErrorActionPreference = 'Stop'
if ($rc -ne 0) { Write-Error "test_r2b_wrapper failed with $rc"; exit $rc }

Write-Host "=== 3. static_audit.py and frozen diff ==="
$ErrorActionPreference = 'Continue'
& python 'scripts\static_audit.py' 'scratch\wave2b2_fix\static_audit.json' --with-self-test
$rc = $LASTEXITCODE
$ErrorActionPreference = 'Stop'
if ($rc -ne 0) { Write-Error "static_audit failed with $rc"; exit $rc }

$frozenDiff = & git diff 7c0d4f9 -- verification/gates.toml sim-world/src/flux.rs verification/src/bench.rs scripts/static_audit.py scripts/bench_ac.py sim-life/src/mechanics/quad_avx2.rs
if ($frozenDiff) { Write-Error "Frozen files modified!"; exit 4 }
Write-Host "FROZEN_DIFF_LINES=0"
Write-Host "WRAPPER_STEP2_DONE=True"
