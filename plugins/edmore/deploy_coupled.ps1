# Installs the "Coupled > Dose-capped coupled scan" function into the SEM and TEM twin workbenches.
#   .\scripts\deploy_coupled.ps1            install
#   .\scripts\deploy_coupled.ps1 -Remove    take it out again
param([switch]$Remove)

$repo = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
# each running workbench says where its user plugins live; otherwise use the app's workbench folders
function Get-PluginDir($port, $name) {
    try { $d = (Invoke-RestMethod -UseBasicParsing -TimeoutSec 10 "http://127.0.0.1:$port/api/functions").user_dir } catch {}
    if (-not $d) { $d = Join-Path $env:APPDATA "Microscopy Hackathon 3\workbench\$name" }
    $d
}
$sem = Get-PluginDir 8320 'sem'
$tem = Get-PluginDir 8780 'tem'

foreach ($dest in $sem, $tem) {
    $plugin = Join-Path $dest '96_coupled_scan.py'
    $note = Join-Path $dest '_coupled_repo.txt'
    if ($Remove) {
        Remove-Item $plugin, $note -ErrorAction SilentlyContinue
        "removed from $dest"
        continue
    }
    New-Item -ItemType Directory -Force $dest | Out-Null
    Copy-Item (Join-Path $repo 'scripts\96_coupled_scan.py') $plugin -Force
    Set-Content -Encoding utf8 $note $repo
    "installed into $dest"
}
