$ErrorActionPreference = "Stop"
$ReleaseRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$env:COMMONSUPPORT_ROOT = $ReleaseRoot
$env:PYTHONPATH = "$ReleaseRoot\src" + $(if ($env:PYTHONPATH) { ";$env:PYTHONPATH" } else { "" })
python "$ReleaseRoot\run_all.py" @args
