param([switch]$Trace,[switch]$Decode,[switch]$Q5,[switch]$Q6,[switch]$Q7Ref,[switch]$Q6Profile)
$ErrorActionPreference = "Stop"
if ($Q6Profile -and ($Q6 -or $Q5 -or $Q7Ref -or $Decode -or $Trace)) { throw "Select -Q6Profile alone" }
if ($Q7Ref -and ($Q6 -or $Q5 -or $Decode -or $Trace)) { throw "Select -Q7Ref alone" }
if ($Q6 -and ($Q5 -or $Decode -or $Trace)) { throw "Select -Q6 alone" }
$repo = (Resolve-Path "$PSScriptRoot/..").Path
$runtime = "$repo/../runtime/b13735"
if (-not (Test-Path -LiteralPath $runtime -PathType Container)) {
    $common = git -C $repo rev-parse --path-format=absolute --git-common-dir
    if ($LASTEXITCODE) { throw "Cannot locate the main repository" }
    $runtime = "$common/../../runtime/b13735"
}
$rt = (Resolve-Path -LiteralPath $runtime).Path
$useVcvars = $false
$vcvars = $null
if (-not (Get-Command cl.exe -ErrorAction SilentlyContinue)) {
    $vswhere = "$([Environment]::GetFolderPath('ProgramFilesX86'))\Microsoft Visual Studio\Installer\vswhere.exe"
    $vs = $null
    if (Test-Path -LiteralPath $vswhere -PathType Leaf) {
        $vs = & $vswhere -all -prerelease -products * -property installationPath |
            Where-Object { Test-Path "$_\VC\Tools\MSVC" } | Select-Object -First 1
    }
    if ($vs -and (Test-Path "$vs\Common7\Tools\Microsoft.VisualStudio.DevShell.dll")) {
        try {
            Import-Module "$vs\Common7\Tools\Microsoft.VisualStudio.DevShell.dll"
            Enter-VsDevShell -VsInstallPath $vs -SkipAutomaticLocation -DevCmdArguments '-arch=x64 -host_arch=x64'
        } catch {
            Write-Warning "DevShell failed, trying vcvars64.bat"
        }
    }
    if (-not (Get-Command cl.exe -ErrorAction SilentlyContinue)) {
        if ($vs) { $vcvars = "$vs\VC\Auxiliary\Build\vcvars64.bat" }
        if (-not $vcvars -or -not (Test-Path -LiteralPath $vcvars)) {
            $vcvars = Get-ChildItem "C:\Program Files (x86)\Microsoft Visual Studio\*\*\VC\Auxiliary\Build\vcvars64.bat",
                "C:\Program Files\Microsoft Visual Studio\*\*\VC\Auxiliary\Build\vcvars64.bat" -ErrorAction SilentlyContinue |
                Select-Object -First 1 -ExpandProperty FullName
        }
        if (-not $vcvars) { throw "MSVC required" }
        $useVcvars = $true
    }
}
Push-Location "$rt/win"
try {
    $clArgs = if ($Q7Ref) {
        @('/nologo','/utf-8','/EHsc','/std:c++17','/O2','/MD','/DQ7_REF',"/I$rt/include","$repo/scripts/qwen4_reference.cpp",'/Fo:q7_ref.obj','/Fe:q7_ref.exe','/link','llama.lib','ggml.lib','ggml-base.lib')
    } elseif ($Q6Profile) {
        @('/nologo','/utf-8','/EHsc','/std:c++17','/O2','/MD','/LD','/DQ6_PROFILE_HANDOFF',"/I$rt/include","$repo/csrc/q6_bridge.cpp",'/Fo:q6_profile_bridge.obj','/Fe:q6_profile_bridge.dll','/link','ggml.lib','ggml-base.lib')
    } elseif ($Q6) {
        @('/nologo','/utf-8','/EHsc','/std:c++17','/O2','/MD','/LD',"/I$rt/include","$repo/csrc/q6_bridge.cpp",'/Fo:q6_bridge.obj','/Fe:q6_bridge.dll','/link','ggml.lib','ggml-base.lib')
    } elseif ($Q5) {
        @('/nologo','/utf-8','/EHsc','/std:c++17','/O2','/MD','/LD',"/I$rt/include","$repo/csrc/q3_bridge.cpp",'/Fo:q5_bridge.obj','/Fe:q5_bridge.dll','/link','ggml.lib','ggml-base.lib')
    } elseif ($Decode) {
        @('/nologo','/utf-8','/EHsc','/std:c++17','/O2','/MD','/DQ3_TRACE','/DQ3_DECODE',"/I$rt/include","$repo/scripts/qwen4_reference.cpp",'/Fo:q3_decode.obj','/Fe:q3_decode.exe','/link','llama.lib','ggml.lib','ggml-base.lib')
    } elseif ($Trace) {
        @('/nologo','/utf-8','/EHsc','/std:c++17','/O2','/MD','/DQ3_TRACE',"/I$rt/include","$repo/scripts/qwen4_reference.cpp",'/Fo:q3_trace.obj','/Fe:q3_trace.exe','/link','llama.lib','ggml.lib','ggml-base.lib')
    } else {
        @('/nologo','/utf-8','/EHsc','/std:c++17','/O2','/MD','/LD',"/I$rt/include","$repo/csrc/q3_bridge.cpp",'/Fe:q3_bridge.dll','/link','ggml.lib','ggml-base.lib')
    }
    if ($useVcvars) {
        $quoted = ($clArgs | ForEach-Object { if ($_ -match '\s') { "`"$_`"" } else { $_ } }) -join ' '
        cmd.exe /d /c "call `"$vcvars`" >nul && cl.exe $quoted"
    } else {
        & cl.exe @clArgs
    }
    if ($LASTEXITCODE) { throw "Q3/Q5/Q6/Q7 build failed" }
} finally { Pop-Location }
