param([ValidateRange(1, 10000)][int]$Tail = 20, [switch]$Console)
$ErrorActionPreference = 'Stop'
$Repo = (Resolve-Path (Join-Path $PSScriptRoot '..\..\..')).Path
$Python = Join-Path $Repo '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $Python -PathType Leaf)) {
    throw "Project Python venv not found: $Python"
}
$cliArgs = @((Join-Path $PSScriptRoot 'local_deploy.py'), 'logs')
$cliArgs += @('--tail', [string]$Tail)
if ($Console) { $cliArgs += '--console' }
& $Python @cliArgs
if ($LASTEXITCODE -ne 0) { throw "Local deployment command failed (exit $LASTEXITCODE)." }
