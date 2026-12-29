# Build with the headers and import libraries prepared by qwen4_build_windows.ps1.
$ErrorActionPreference = "Stop"
$repo = (Resolve-Path "$PSScriptRoot/..").Path
$rt = (Resolve-Path "$repo/../runtime/b13735").Path
if (-not (Get-Command cl.exe -ErrorAction SilentlyContinue)) {
    $vs = & "$([Environment]::GetFolderPath('ProgramFilesX86'))\Microsoft Visual Studio\Installer\vswhere.exe" -all -prerelease -products * -property installationPath |
        Where-Object { Test-Path "$_\VC\Tools\MSVC" } | Select-Object -First 1
    if (-not $vs) { throw "MSVC required" }
    Import-Module "$vs\Common7\Tools\Microsoft.VisualStudio.DevShell.dll"
    Enter-VsDevShell -VsInstallPath $vs -SkipAutomaticLocation -DevCmdArguments '-arch=x64 -host_arch=x64'
}
Push-Location "$rt/win"
try {
    # Keep Q1's LLVM runtime intact. Forward only the exact imports of the pinned
    # GGML binaries to the Intel OpenMP runtime already used by PyTorch.
    $iomp = (Resolve-Path "$repo/../.venvs/q2-win/Lib/site-packages/torch/lib/libiomp5md.dll").Path
    $provided = & dumpbin.exe /nologo /exports $iomp | ForEach-Object {
        if ($_ -match '^\s*\d+\s+[0-9A-F]+\s+[0-9A-F]+\s+(\w+)') { $Matches[1] }
    }
    $imports = foreach ($file in "ggml-base.dll","ggml-cpu-zen4.dll") {
        & dumpbin.exe /nologo /imports:libomp.dll $file | ForEach-Object {
            if ($_ -match '^\s*[0-9A-F]+\s+((?:__kmpc_|omp_)\w+)\s*$') { $Matches[1] }
        }
    }
    if (!$imports) { throw "Cannot read GGML OpenMP imports" }
    $links = foreach ($symbol in ($imports | Sort-Object -Unique)) {
        if ($provided -cnotcontains $symbol) { throw "Missing Intel OpenMP symbol $symbol" }
        "$symbol=libiomp5md.$symbol"
    }
    New-Item -ItemType Directory -Force -Path q2 | Out-Null
    @("LIBRARY libomp","EXPORTS") + $links | Set-Content q2/omp.def -Encoding ascii
    & link.exe /nologo /dll /noentry /machine:x64 /def:q2/omp.def /out:q2/libomp.dll
    if ($LASTEXITCODE) { throw "Cannot build OpenMP forwarder" }
    & cl.exe /nologo /utf-8 /EHsc /std:c++17 /O2 /MD /LD "/I$rt/include" "$repo/csrc/q2_bridge.cpp" /Fe:q2_bridge.dll /link ggml.lib ggml-base.lib
    if ($LASTEXITCODE) { throw "Q2 build failed" }
    Get-FileHash ./q2_bridge.dll
} finally { Pop-Location }
