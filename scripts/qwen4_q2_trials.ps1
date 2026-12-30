# Native Windows only. Use a fresh directory for each experiment.
param(
    [Parameter(Mandatory)][ValidatePattern('^[a-zA-Z0-9_-]+$')][string]$Run,
    [switch]$HeaderOnly,
    [ValidateSet("q2","trace","decode","q3","control","micro","q4","q5","q6","q7","q8")][string]$Task = "q2",
    [string[]]$ExtraArgs = @()
)
$ErrorActionPreference = "Stop"
$repo = (Resolve-Path "$PSScriptRoot/..").Path
$root = Split-Path $repo -Parent
if ($Task -in "q4","q5","q6","q7","q8" -and -not (Test-Path "$root/.venvs/q2-win/Scripts/python.exe")) {
    $common = git -C $repo rev-parse --path-format=absolute --git-common-dir
    if ($LASTEXITCODE -ne 0) { throw "Cannot locate Deployment" }
    $root = Split-Path (Split-Path $common -Parent) -Parent
}
$python = (Resolve-Path "$root/.venvs/q2-win/Scripts/python.exe").Path
$stage = if ($Task -in "q2","q4","q5","q6","q7","q8") { $Task } else { "q3" }
$folder = Join-Path $root "runs/$stage/$Run"
if (Test-Path $folder) { throw "Existing run: $folder" }
New-Item -ItemType Directory -Path $folder | Out-Null
function Get-Q2Sample {
    $gpu = (nvidia-smi -i 0 --query-gpu=memory.free,memory.used,temperature.gpu --format=csv,noheader,nounits) -split ', *'
    if ($LASTEXITCODE -ne 0 -or $gpu[0] -notmatch '^\d+$') { throw "No GPU data" }
    $ram = Get-CimInstance Win32_PerfFormattedData_PerfOS_Memory
    [pscustomobject]@{
        Epoch = [DateTimeOffset]::UtcNow.ToUnixTimeMilliseconds()
        FreeMiB = [int]$gpu[0]; UsedMiB = [int]$gpu[1]; TempC = [int]$gpu[2]
        RamMiB = $ram.AvailableMBytes; CommitFreeMiB = [int](($ram.CommitLimit-$ram.CommittedBytes)/1MB)
        PagesInput = $ram.PagesInputPersec
    }
}
$pre = Get-Q2Sample
$pre | Export-Csv "$folder/host.csv"
if ($pre.FreeMiB -lt 4608 -or $pre.RamMiB -lt 8192 -or $pre.CommitFreeMiB -lt 7168) {
    throw "Insufficient headroom: $pre"
}
$argv = @('-B','-u','scripts/qwen4_q2.py','--out', "../runs/q2/$Run/measure")
if ($HeaderOnly) { $argv += '--header-only' }
if ($Task -in "trace","decode") {
    if ($pre.FreeMiB -lt 5100 -or $pre.RamMiB -lt 12288 -or $pre.CommitFreeMiB -lt 8192) {
        throw "Insufficient trace headroom: $pre"
    }
    $python = (Resolve-Path "$repo/../runtime/b13735/win/q3_$Task.exe").Path
    $argv = @('../models/Qwen4-35B-A3B/GSQ-RCO-IQ3_XXS-Q8_0/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf',
        '../runs/q1/inputs', "../runs/q3/$Run/trace", 'trace', '8', '248046', '248044')
} elseif ($Task -in "q6","q7","q8") {
    $scriptPath = if ($Task -eq "q8") { "scripts/qwen4_q8_deliver.py" } else { "scripts/qwen4_$Task.py" }
    $argv = @('-B','-u',$scriptPath,'--out', "$folder/measure") + $ExtraArgs
    # Start-Process joins ArgumentList into one Windows command line.
    $argv = @($argv | ForEach-Object {
        '"' + (($_ -replace '(\\*)"', '$1$1\"') -replace '(\\+)$', '$1$1') + '"'
    })
} elseif ($Task -eq "q5") {
    $argv = @('-B','-u','scripts/qwen4_q5.py','--out', "../runs/q5/$Run/measure")
    if ($root -ne (Split-Path $repo -Parent)) { $argv[-1] = '"{0}/measure"' -f $folder }
} elseif ($Task -eq "q4") {
    $argv = @('-B','-u','scripts/qwen4_q4.py','--out', "../runs/q4/$Run/measure")
    if ($root -ne (Split-Path $repo -Parent)) { $argv[-1] = '"{0}/measure"' -f $folder }
} elseif ($Task -ne "q2") {
    $argv = @('-B','-u','scripts/qwen4_q3.py','--out', "../runs/q3/$Run/measure", '--task', $Task)
}
$proc = Start-Process -FilePath $python -ArgumentList $argv -WorkingDirectory $repo -WindowStyle Hidden -PassThru -RedirectStandardOutput "$folder/run.log" -RedirectStandardError "$folder/stderr.log"
try {
    while (-not $proc.WaitForExit(450)) {
        $sample = Get-Q2Sample
        $sample | Export-Csv "$folder/host.csv" -Append
        if ($sample.FreeMiB -lt 600 -or $sample.RamMiB -lt 1536 -or $sample.CommitFreeMiB -lt 1024) {
            throw "Host pressure: $sample"
        }
    }
    $proc.WaitForExit()
    Get-Content "$folder/run.log" -Tail 3
    if ($proc.ExitCode -ne 0) {
        Get-Content "$folder/stderr.log" -Tail 18
        exit $proc.ExitCode
    }
} finally {
    if (-not $proc.HasExited) {
        try {
            & taskkill /PID $proc.Id /T /F 2>$null | Out-Null
        } finally {
            if (-not $proc.HasExited) { $proc.Kill() }
        }
    }
    $proc.Dispose()
}
