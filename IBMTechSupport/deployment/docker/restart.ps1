param([ValidateRange(1, 3600)][int]$Timeout = 360)
$ErrorActionPreference = 'Stop'
$Repo = (Resolve-Path (Join-Path $PSScriptRoot '..\..\..')).Path
$Python = Join-Path $Repo '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $Python -PathType Leaf)) {
    throw "Project Python venv not found: $Python"
}
$cliArgs = @((Join-Path $PSScriptRoot 'local_deploy.py'), 'restart')
$cliArgs += @('--timeout', [string]$Timeout)
& $Python @cliArgs
if ($LASTEXITCODE -ne 0) { throw "Local deployment command failed (exit $LASTEXITCODE)." }
