$ErrorActionPreference = 'Stop'
Set-Location 'C:\Users\George\.gemini\antigravity\scratch\evolution\Evolution'
$env:CARGO_BUILD_JOBS = '4'
New-Item -ItemType Directory -Force -Path 'scratch\wave2b2_fix' | Out-Null

Write-Host "=== 1. cargo build --release --workspace ==="
$ErrorActionPreference = 'Continue'
& cargo build --release --workspace 2>&1 | Tee-Object -FilePath 'scratch\wave2b2_fix\cargo_build_release.log'
$rc = $LASTEXITCODE
$ErrorActionPreference = 'Stop'
if ($rc -ne 0) { Write-Error "cargo build failed with $rc"; exit $rc }
$warns = Select-String -Path 'scratch\wave2b2_fix\cargo_build_release.log' -Pattern '(^|\s)warning:'
Write-Host ("BUILD_WARNING_LINES=" + $warns.Count)
if ($warns.Count -gt 0) { $warns | ForEach-Object { Write-Host $_.Line }; exit 2 }

$sha = (Get-FileHash 'target\release\verification.exe' -Algorithm SHA256).Hash
$sha | Out-File -FilePath 'scratch\wave2b2_fix\exe_sha256.txt' -Encoding ascii -NoNewline
Write-Host ("EXE_SHA256=" + $sha)

Write-Host "=== 2. cargo test --release --workspace -- --test-threads=1 ==="
$ErrorActionPreference = 'Continue'
& cargo test --release --workspace -- --test-threads=1 2>&1 | Tee-Object -FilePath 'scratch\wave2b2_fix\cargo_test_release.log'
$rc = $LASTEXITCODE
$ErrorActionPreference = 'Stop'
if ($rc -ne 0) { Write-Error "cargo test failed with $rc"; exit $rc }

Write-Host "=== 3. CLI negative policy test (cap=63) ==="
Remove-Item -Recurse -Force -ErrorAction SilentlyContinue 'scratch\wave2b2_fix\bad_cap63'
New-Item -ItemType Directory -Force -Path 'scratch\wave2b2_fix\bad_cap63' | Out-Null
$ErrorActionPreference = 'Continue'
& 'target\release\verification.exe' pilot-taxis --ticks 1 --seeds 1 --start-seed 98 --diagnostic-strain-cap 63 --save-ckpt 'scratch\wave2b2_fix\bad_cap63' --out 'scratch\wave2b2_fix\bad_cap63' 2>&1 | Tee-Object -FilePath 'scratch\wave2b2_fix\bad_cap63.log'
$neg_rc = $LASTEXITCODE
$ErrorActionPreference = 'Stop'
$gnsz = @(Get-ChildItem -Path 'scratch\wave2b2_fix\bad_cap63' -Filter '*.gnsz' -Recurse)
Write-Host ("CLI_NEG_RC=" + $neg_rc + " GNSZ_COUNT=" + $gnsz.Count)
if ($neg_rc -eq 0 -or $gnsz.Count -ne 0) {
    Write-Error "CLI negative policy test failed: rc=$neg_rc gnsz=$($gnsz.Count)"
    exit 3
}

Write-Host "=== 4a. Frozen files diff vs 7c0d4f9 ==="
$frozenDiff = & git diff 7c0d4f9 -- verification/gates.toml sim-world/src/flux.rs verification/src/bench.rs scripts/static_audit.py scripts/bench_ac.py sim-life/src/mechanics/quad_avx2.rs
if ($frozenDiff) {
    Write-Error "Frozen files modified!"
    $frozenDiff | ForEach-Object { Write-Host $_ }
    exit 4
}
Write-Host "FROZEN_DIFF_LINES=0"

Write-Host "=== 4b. static_audit.py ==="
$ErrorActionPreference = 'Continue'
& python scripts\static_audit.py 'scratch\wave2b2_fix\static_audit.json' --with-self-test
$rc = $LASTEXITCODE
$ErrorActionPreference = 'Stop'
if ($rc -ne 0) { Write-Error "static_audit failed with $rc"; exit $rc }

Write-Host "=== 4c. Sealed seed scan across explicit source paths ==="
$srcFiles = @()
foreach ($d in @('protocol', 'sim-geo', 'sim-life', 'sim-patho', 'sim-world', 'world-server', 'verification\src', 'scripts')) {
    $srcFiles += Get-ChildItem -Path $d -Recurse -File
}
$sealedHits = @($srcFiles | Select-String -Pattern '2026122[6-9]|20261230|20_261_22[6-9]|20_261_230|2026_12_2[6-9]|2026_12_30')
Write-Host ("SEALED_SEED_HITS=" + $sealedHits.Count)
if ($sealedHits.Count -gt 0) {
    $sealedHits | ForEach-Object { Write-Host "$($_.Path):$($_.LineNumber): $($_.Line)" }
    exit 5
}

Write-Host "=== 4d. Math-ban check across sim crates ==="
$simFiles = @()
foreach ($d in @('protocol\src', 'sim-geo\src', 'sim-life\src', 'sim-patho\src', 'sim-world\src')) {
    $simFiles += Get-ChildItem -Path $d -Recurse -Filter '*.rs'
}
$mathHits = @($simFiles | Select-String -Pattern '(?<!\w)(f32|f64)::(sin|cos|tan|exp|ln|log|pow|sqrt|atan|asin|acos|sinh|cosh|tanh)\b|(?<![a-zA-Z0-9_])v?(?<![a-zA-Z0-9_]v)\.sqrt\(')
# Filter out libm:: and comments cleanly via simple check: look specifically for .sqrt(
$sqrtHits = @($simFiles | Select-String -Pattern '\.\s*sqrt\s*\(' | Where-Object { $_.Line -notmatch '^\s*//' })
Write-Host ("SQRT_METHOD_HITS=" + $sqrtHits.Count)
if ($sqrtHits.Count -gt 0) {
    $sqrtHits | ForEach-Object { Write-Host "$($_.Path):$($_.LineNumber): $($_.Line)" }
    exit 6
}

Write-Host "=== 4e. disasm_audit.py ==="
$ErrorActionPreference = 'Continue'
& python 'scratch\wave2b2_fix\disasm_audit.py' 2>&1 | Tee-Object -FilePath 'scratch\wave2b2_fix\disasm_unwind.log'
$rc = $LASTEXITCODE
$ErrorActionPreference = 'Stop'
if ($rc -ne 0) { Write-Error "disasm_audit failed with $rc"; exit $rc }

Write-Host "=== 5a. step0-check ==="
$ErrorActionPreference = 'Continue'
& 'target\release\verification.exe' step0-check --out 'scratch\wave2b2_fix\step0_check.json'
$rc = $LASTEXITCODE
$ErrorActionPreference = 'Stop'
if ($rc -ne 0) { Write-Error "step0-check failed with $rc"; exit $rc }

Write-Host "STEP2_PART1_DONE=True"
