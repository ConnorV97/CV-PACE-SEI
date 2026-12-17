# Copies the spiral / Lissajous workbench plugin into the SEM twin so it shows up in the Python workbench
# (http://127.0.0.1:8320, category "Scan"). The workbench reloads plugin files on its own.
#
#   .\deploy_to_twin.ps1            copy into the twin's own plugins folder
#   .\deploy_to_twin.ps1 -Remove    take them out again
#
# Note: the twin lives in a versioned folder under %APPDATA%\Microscopy Hackathon 3\runtime\<hash>\sem. If the app
# updates and the <hash> changes, run this script again. Alternative that survives updates: set the user
# environment variable SEM_TWIN_PLUGINS to <this folder>\plugins and restart the app (the plugin then finds
# scanpatterns.py one folder up).
param([switch]$Remove)

$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$rt = Join-Path $env:APPDATA 'Microscopy Hackathon 3\runtime'
$sem = Get-ChildItem $rt -Directory | Sort-Object LastWriteTime -Descending |
    ForEach-Object { Join-Path $_.FullName 'sem' } | Where-Object { Test-Path (Join-Path $_ 'sem_twin') } | Select-Object -First 1
if (-not $sem) { throw "twin source not found under $rt" }

# Preferred target: the workbench's own user plugin folder (outside the versioned runtime, so it survives app
# updates). Asked from the running workbench; falls back to the runtime's plugins folder.
$dest = $null
try { $dest = (Invoke-RestMethod -UseBasicParsing -TimeoutSec 10 'http://127.0.0.1:8320/api/functions').user_dir } catch {}
if (-not $dest) { $dest = Join-Path $sem 'plugins' }
$lib = Join-Path $dest '_hackathon_lib'
$plugin = Join-Path $dest '95_external_scans.py'

if ($Remove) {
    Remove-Item $plugin -ErrorAction SilentlyContinue
    Remove-Item $lib -Recurse -ErrorAction SilentlyContinue
    "removed from $dest"
    return
}
New-Item -ItemType Directory -Force $lib | Out-Null
Copy-Item (Join-Path $here 'plugins\95_external_scans.py') $plugin -Force
Copy-Item (Join-Path $here 'scanpatterns.py') (Join-Path $lib 'scanpatterns.py') -Force
"installed into $dest"
"open http://127.0.0.1:8320 and look for Scan > Spiral scan (external) / Lissajous scan (external)"
