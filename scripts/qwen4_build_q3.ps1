param([switch]$Trace,[switch]$Decode,[switch]$Q5)
$ErrorActionPreference = "Stop"
$repo = (Resolve-Path "$PSScriptRoot/..").Path
$runtime = "$repo/../runtime/b13735"
if (-not (Test-Path -LiteralPath $runtime -PathType Container)) {
    $common = git -C $repo rev-parse --path-format=absolute --git-common-dir
    if ($LASTEXITCODE) { throw "Cannot locate the main repository" }
    $runtime = "$common/../../runtime/b13735"
}
$rt = (Resolve-Path -LiteralPath $runtime).Path
if (-not (Get-Command cl.exe -ErrorAction SilentlyContinue)) {
    $vs = & "$([Environment]::GetFolderPath('ProgramFilesX86'))\Microsoft Visual Studio\Installer\vswhere.exe" -all -prerelease -products * -property installationPath |
        Where-Object { Test-Path "$_\VC\Tools\MSVC" } | Select-Object -First 1
    if (-not $vs) { throw "MSVC required" }
    Import-Module "$vs\Common7\Tools\Microsoft.VisualStudio.DevShell.dll"
    Enter-VsDevShell -VsInstallPath $vs -SkipAutomaticLocation -DevCmdArguments '-arch=x64 -host_arch=x64'
}
Push-Location "$rt/win"
try {
    if ($Q5) {
        & cl.exe /nologo /utf-8 /EHsc /std:c++17 /O2 /MD /LD "/I$rt/include" "$repo/csrc/q3_bridge.cpp" /Fo:q5_bridge.obj /Fe:q5_bridge.dll /link ggml.lib ggml-base.lib
    } elseif ($Decode) {
        & cl.exe /nologo /utf-8 /EHsc /std:c++17 /O2 /MD /DQ3_TRACE /DQ3_DECODE "/I$rt/include" "$repo/scripts/qwen4_reference.cpp" /Fo:q3_decode.obj /Fe:q3_decode.exe /link llama.lib ggml.lib ggml-base.lib
    } elseif ($Trace) {
        & cl.exe /nologo /utf-8 /EHsc /std:c++17 /O2 /MD /DQ3_TRACE "/I$rt/include" "$repo/scripts/qwen4_reference.cpp" /Fo:q3_trace.obj /Fe:q3_trace.exe /link llama.lib ggml.lib ggml-base.lib
    } else {
        & cl.exe /nologo /utf-8 /EHsc /std:c++17 /O2 /MD /LD "/I$rt/include" "$repo/csrc/q3_bridge.cpp" /Fe:q3_bridge.dll /link ggml.lib ggml-base.lib
    }
    if ($LASTEXITCODE) { throw "Q3 build failed" }
} finally { Pop-Location }
