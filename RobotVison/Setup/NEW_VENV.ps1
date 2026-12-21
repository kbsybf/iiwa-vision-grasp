param(
    [Parameter(Mandatory=$true)][ValidateSet('3.13','3.10')][string]$Version,
    [Parameter(Mandatory=$true)][string]$Destination
)
$ErrorActionPreference = 'Continue'
$root = Split-Path -Parent $PSScriptRoot
$short = $Version.Replace('.', '')
$check = "import sys, platform; raise SystemExit(not (sys.version_info[:2] == tuple(map(int, sys.argv[1].split('.'))) and platform.machine().upper() in ('AMD64','X86_64')))"
$destinationPath = Join-Path $root $Destination
$local = Join-Path $PSScriptRoot "python$short.local.txt"
$candidates = @()
if (Test-Path -LiteralPath $local) {
    $candidates += (Get-Content -LiteralPath $local -Raw).Trim()
}
if ($env:LOCALAPPDATA) {
    $candidates += Join-Path $env:LOCALAPPDATA "Programs\Python\Python$short\python.exe"
}
if ($env:ProgramFiles) {
    $candidates += Join-Path $env:ProgramFiles "Python$short\python.exe"
}
if ($env:CONDA_PREFIX) {
    $candidates += Join-Path $env:CONDA_PREFIX 'python.exe'
}
$candidates += @(Get-Command python.exe -CommandType Application -All -ErrorAction SilentlyContinue |
    Where-Object { $_.Source -notlike '*\WindowsApps\*' } | ForEach-Object { $_.Source })
foreach ($candidate in ($candidates | Where-Object { $_ } | Select-Object -Unique)) {
    if (-not (Test-Path -LiteralPath $candidate -PathType Leaf)) { continue }
    & $candidate -c $check $Version 2>$null
    if ($LASTEXITCODE -ne 0) { continue }
    Write-Host "Using Python $Version from $candidate"
    & $candidate -m venv $destinationPath
    exit $LASTEXITCODE
}
$launcher = Get-Command py.exe -CommandType Application -ErrorAction SilentlyContinue
if ($launcher) {
    & $launcher.Source "-$Version" -c $check $Version 2>$null
    if ($LASTEXITCODE -eq 0) {
        & $launcher.Source "-$Version" -m venv $destinationPath
        exit $LASTEXITCODE
    }
}
if ($Version -eq '3.13') {
    $url = 'https://www.python.org/downloads/windows/'
} else {
    $url = 'https://www.python.org/downloads/release/python-31011/'
}
Write-Host "Python $Version x64 was not found. Install this version, then relaunch:"
Write-Host $url
Write-Host "If already installed in a custom location, save its python.exe path in Setup\python$short.local.txt."
exit 2
