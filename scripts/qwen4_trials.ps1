# Run from PowerShell 7. Probe the host, then launch one reference process at a time.
param(
    [Parameter(Mandatory)][string]$Run,
    [ValidateSet("vocab","A","B","C","D","trace","36")][string[]]$Modes = @("vocab","B","A","trace","36","C","D"),
    [string]$Distribution = "Ubuntu-24.04",
    [switch]$Native
)
$ErrorActionPreference = 'Stop'
if ($Run -notmatch '^[a-zA-Z0-9_-]+$') { throw 'Invalid run name' }
$repo = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$out = Join-Path $repo "../runs/q1/$Run"
New-Item -ItemType Directory -Path $out -Force | Out-Null
function Get-QwenResources {
    $gpu = (nvidia-smi -i 0 --query-gpu=memory.free,memory.used,power.draw,temperature.gpu,utilization.gpu --format=csv,noheader,nounits) -split ', *'
    if ($LASTEXITCODE -ne 0 -or $gpu[0] -notmatch '^\d+$') { throw 'GPU query failed' }
    $ram = Get-CimInstance Win32_PerfFormattedData_PerfOS_Memory
    $shared = $null
    try {
        $shared = (Get-CimInstance Win32_PerfFormattedData_GPUPerformanceCounters_GPUAdapterMemory |
                   Measure-Object -Property SharedUsage -Sum).Sum
        if ($null -ne $shared) { $shared = [int]($shared / 1MB) }
    } catch { $shared = $null }
    [pscustomobject]@{
        Epoch = [DateTimeOffset]::UtcNow.ToUnixTimeMilliseconds() / 1000
        FreeMiB = [int]$gpu[0]; UsedMiB = $gpu[1]; PowerW = $gpu[2]; TempC = $gpu[3]
        GpuPct = $gpu[4]; RamMiB = $ram.AvailableMBytes; SharedAllAdaptersMiB = $shared
        PagesInput = $ram.PagesInputPersec; CommitFreeMiB = [int](($ram.CommitLimit-$ram.CommittedBytes)/1MB)
    }
}
foreach ($mode in $Modes) {
    $hostlog = Join-Path $out "$mode-host.csv"
    if (Test-Path $hostlog) { throw "Already exists $hostlog" }
    $pre = Get-QwenResources
    $pre | Export-Csv -Path $hostlog -NoClobber
    Write-Output "$mode initial free GPU $($pre.FreeMiB) MiB, RAM $($pre.RamMiB) MiB"
    # Budget by observed host pressure. The trace reads only a single 33-token prompt.
    $minRam = if ($mode -eq 'trace') { 12288 } elseif ($mode -eq 'A') { 14848 } else { 15360 }
    $minCommit = if ($Native) { 8192 } else { 18432 }
    $minVram = if ($mode -eq '36') { 5500 } else { 5100 }
    if ($mode -ne 'vocab' -and ($pre.FreeMiB -lt $minVram -or $pre.RamMiB -lt $minRam -or
            $pre.CommitFreeMiB -lt $minCommit)) {
        Write-Warning "$mode skipped. Need free MiB RAM=$minRam GPU=$minVram commit=$minCommit"
        "Host resources below budget" | Set-Content (Join-Path $out "$mode.skipped")
        continue
    }
    $job = Start-Job -ArgumentList $repo,$mode,$Run,$Distribution,$Native.IsPresent -ScriptBlock {
        param($repo,$mode,$run,$distro,$windows)
        Set-Location -LiteralPath $repo
        if ($windows) {
            python.exe -B scripts/qwen4_run.py $mode --out "../runs/q1/$run"
        } else {
            wsl.exe -d $distro -- python3 -B scripts/qwen4_run.py $mode --out "../runs/q1/$run"
        }
        if ($LASTEXITCODE -ne 0) { throw "$mode exit $LASTEXITCODE" }
    }
    $low = 0
    while ($job.State -in @('NotStarted','Running')) {
        $reading = Get-QwenResources
        $reading | Export-Csv -Path $hostlog -Append
        if ($reading.RamMiB -lt 1024 -or $reading.CommitFreeMiB -lt 768 -or $reading.FreeMiB -lt 600) {
            $low++
            if ($low -eq 2) { New-Item -ItemType File -Path (Join-Path $out "$mode.stop") | Out-Null }
        } else { $low = 0 }
        Start-Sleep -Milliseconds 700
    }
    Receive-Job -Job $job -Wait -AutoRemoveJob -ErrorAction Continue
    if ($job.State -ne 'Completed') { throw "Check $mode logs" }
}
