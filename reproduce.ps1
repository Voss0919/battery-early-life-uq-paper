[CmdletBinding()]
param(
    [string]$Python,
    [switch]$AuditRaw
)

$ErrorActionPreference = 'Stop'
$root = $PSScriptRoot
$uv = $null

function Invoke-Checked {
    param([string]$Executable, [string[]]$Arguments)
    & $Executable @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "Exit code ${LASTEXITCODE}: $Executable $($Arguments -join ' ')"
    }
}

Push-Location -LiteralPath $root
$previousPythonUtf8 = $env:PYTHONUTF8
$previousConsoleEncoding = [Console]::OutputEncoding
try {
    $env:PYTHONUTF8 = '1'
    [Console]::OutputEncoding = [Text.UTF8Encoding]::new($false)
    $missing = @()
    $nasa = Get-Content -Raw tables/nasa-ingest.json | ConvertFrom-Json
    foreach ($entry in $nasa.files) {
        if (!(Test-Path -LiteralPath $entry.relative_path -PathType Leaf)) {
            $missing += $entry.relative_path
        } elseif ((Get-FileHash -LiteralPath $entry.relative_path -Algorithm SHA256).Hash -ne $entry.expected_sha256) {
            throw "NASA SHA-256 mismatch: $($entry.relative_path)"
        }
    }

    $calce = Get-Content -Raw tables/calce-ingest.json | ConvertFrom-Json
    foreach ($entry in $calce.items) {
        if ($entry.cell -eq 'CX2_16' -and !$AuditRaw) { continue }
        if (!(Test-Path -LiteralPath $entry.extracted_path -PathType Container)) {
            $missing += $entry.extracted_path
        } elseif (!(Get-ChildItem -LiteralPath $entry.extracted_path -File -Recurse | Select-Object -First 1)) {
            $missing += $entry.extracted_path
        }
        if (Test-Path -LiteralPath $entry.archive_path -PathType Leaf) {
            if ((Get-FileHash -LiteralPath $entry.archive_path -Algorithm SHA256).Hash -ne $entry.archive_sha256) {
                throw "CALCE SHA-256 mismatch: $($entry.archive_path)"
            }
        }
    }
    if ($missing.Count) {
        throw ("Missing raw data. See tables/data-acquisition.md. Missing paths:" + [Environment]::NewLine + ($missing -join [Environment]::NewLine))
    }

    if (!$Python) {
        $Python = Join-Path $root '.venv/Scripts/python.exe'
        $uv = (Get-Command uv -ErrorAction Stop).Source
        if (!(Test-Path -LiteralPath $Python -PathType Leaf)) {
            Invoke-Checked $uv @('venv', '--python', '3.11.9', '.venv')
        }
    }
    $Python = (Get-Command $Python -ErrorAction Stop).Source
    Invoke-Checked $Python @('-c', 'import platform, struct; assert platform.python_implementation() == "CPython" and platform.python_version() == "3.11.9" and struct.calcsize("P") == 8, "Expected CPython 3.11.9 x64"')
    if ($uv) {
        Invoke-Checked $uv @('pip', 'sync', '--require-hashes', '--only-binary', ':all:', '--python', $Python, 'requirements-lock.txt')
    }

    New-Item -ItemType Directory -Force 'data/processed', 'experiments', 'reports', 'paper/figures', 'paper/tables' | Out-Null

    $steps = @(
        'scripts/clean_battery_cycles.py',
        'scripts/early_features.py',
        'simulations/pybamm/run_mechanism_sim.py',
        'src/models/run_baselines.py',
        'src/models/run_physics_informed.py',
        'src/models/run_uq_conformal.py',
        'src/models/run_ablation_round9.py'
    )
    if ($AuditRaw) { $steps = @('scripts/audit_raw_conditions.py') + $steps }
    foreach ($step in $steps) {
        Write-Host "Running $step"
        Invoke-Checked $Python @('-B', $step)
    }
    Write-Host 'Reproduction complete. Outputs: experiments/, reports/, paper/, data/processed/.'
}
finally {
    $env:PYTHONUTF8 = $previousPythonUtf8
    [Console]::OutputEncoding = $previousConsoleEncoding
    Pop-Location
}
