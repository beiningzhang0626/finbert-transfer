<#
Create the `finsent` conda environment with the pinned packages (Windows).

Run from the project folder in PowerShell:
  powershell -ExecutionPolicy Bypass -File setup_env.ps1                  # NVIDIA GPU (CUDA 12.6 wheels)
  powershell -ExecutionPolicy Bypass -File setup_env.ps1 -Torch cu130     # newer driver, CUDA 13.0 wheels
  powershell -ExecutionPolicy Bypass -File setup_env.ps1 -Torch cpu       # no NVIDIA GPU
  powershell -ExecutionPolicy Bypass -File setup_env.ps1 -Conda D:\anaconda\Scripts\conda.exe   # conda not on PATH

At the end it prints the python.exe to use for every project command.
#>
param(
    [string]$Torch = "cu126",
    [string]$Conda = "",
    [string]$EnvName = "finsent"
)
$ErrorActionPreference = "Stop"
$TorchVersion = "2.14.1"
Set-Location $PSScriptRoot

if (-not $Conda) {
    $cmd = Get-Command conda -ErrorAction SilentlyContinue
    if ($cmd) { $Conda = $cmd.Source }
    else {
        $candidates = @(
            "$env:USERPROFILE\anaconda3\Scripts\conda.exe", "$env:USERPROFILE\miniconda3\Scripts\conda.exe",
            "$env:ProgramData\anaconda3\Scripts\conda.exe", "$env:ProgramData\miniconda3\Scripts\conda.exe",
            "C:\anaconda3\Scripts\conda.exe", "D:\anaconda\Scripts\conda.exe", "D:\anaconda3\Scripts\conda.exe"
        )
        foreach ($c in $candidates) { if (Test-Path $c) { $Conda = $c; break } }
    }
}
if (-not $Conda) { throw "conda was not found. Install Miniconda, or pass -Conda <path to conda.exe>." }
Write-Output "conda: $Conda"

function Get-EnvPrefix {
    $envs = (& $Conda env list --json | Out-String | ConvertFrom-Json).envs
    return $envs | Where-Object { (Split-Path $_ -Leaf) -eq $EnvName } | Select-Object -First 1
}

$prefix = Get-EnvPrefix
if (-not $prefix) {
    & $Conda create -n $EnvName python=3.11 -y
    if ($LASTEXITCODE -ne 0) { throw "conda create failed" }
    $prefix = Get-EnvPrefix
}
$py = Join-Path $prefix "python.exe"
Write-Output "environment: $prefix"

& $py -m pip install --upgrade pip
$index = "https://download.pytorch.org/whl/$Torch"
& $py -m pip install "torch==$TorchVersion" --index-url $index
if ($LASTEXITCODE -ne 0) { throw "torch install failed (try -Torch cu126, cu130 or cpu)" }
& $py -m pip install -r requirements-lock.txt
if ($LASTEXITCODE -ne 0) { throw "package install failed" }
& $py scripts\check_env.py --no-models
if ($LASTEXITCODE -ne 0) { throw "environment check failed" }

Write-Output ""
Write-Output "Done. Use this Python for every command in this project:"
Write-Output "  $py"
