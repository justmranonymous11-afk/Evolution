param([Parameter(ValueFromRemainingArguments = $true)][string[]]$ArgsList)
$repo = Split-Path -Parent $PSScriptRoot
$py = Join-Path $repo ".venv\Scripts\python.exe"
if (-not (Test-Path $py)) { $py = "python" }
& $py (Join-Path $PSScriptRoot "heavy.py") @ArgsList
exit $LASTEXITCODE
