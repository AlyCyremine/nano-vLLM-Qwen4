# Run in PowerShell 7 on Windows, after fetching both pinned release archives and the headers.
param([switch]$CompileOnly)
$ErrorActionPreference = "Stop"
$repo = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$rt = (Resolve-Path (Join-Path $repo "../runtime/b13735")).Path
$dest = Join-Path $rt "win"
$assets = Get-Content "$rt/assets.json" -Raw | ConvertFrom-Json
$archives = @('llama-b13735-bin-win-cuda-13.5-x64.zip','cudart-llama-bin-win-cuda-13.5-x64.zip')
if ($CompileOnly) { $archives = @($archives[0]) }
foreach ($name in $archives) {
    $file = Join-Path $rt $name
    if ("sha256:$((Get-FileHash -LiteralPath $file -Algorithm SHA256).Hash)" -ne $assets.$name.digest) {
        throw "Invalid checksum $name"
    }
}
if (-not (Test-Path $dest)) { New-Item -ItemType Directory -Path $dest | Out-Null }
foreach ($name in $archives) {
    Expand-Archive -LiteralPath (Join-Path $rt $name) -DestinationPath $dest -Force
}
if (-not (Get-Command cl.exe -ErrorAction SilentlyContinue)) {
    $vs = & "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe" -all -prerelease -products * -property installationPath |
        Where-Object { Test-Path "$_\VC\Tools\MSVC" } | Select-Object -First 1
    if (-not $vs) { throw "MSVC required" }
    Import-Module "$vs\Common7\Tools\Microsoft.VisualStudio.DevShell.dll"
    Enter-VsDevShell -VsInstallPath $vs -SkipAutomaticLocation -DevCmdArguments '-arch=x64 -host_arch=x64'
}
Push-Location $dest
try {
    foreach ($name in 'llama','ggml','ggml-base') {
        $exports = & dumpbin.exe /nologo /exports "$name.dll" | ForEach-Object {
            if ($_ -match '^\s*\d+\s+[0-9A-Fa-f]+\s+[0-9A-Fa-f]+\s+((?:llama_|ggml_)\w+)') {
                $Matches[1]
            }
        }
        if (-not $exports) { throw "No exported C symbols in $name.dll" }
        @("LIBRARY $name.dll","EXPORTS") + $exports | Set-Content "$name.def" -Encoding ascii
        & lib.exe /nologo "/def:$name.def" /machine:x64 "/out:$name.lib"
        if ($LASTEXITCODE) { throw "lib.exe $name" }
    }
    & cl.exe /nologo /utf-8 /EHsc /std:c++17 /O2 /MD "/I$rt\include" "$repo\scripts\qwen4_reference.cpp" /Fe:q1_ref.exe /link llama.lib ggml.lib ggml-base.lib
    if ($LASTEXITCODE) { throw "MSVC failed" }
    if (-not $CompileOnly) {
        & .\llama-server.exe --list-devices
        if ($LASTEXITCODE) { throw "Backend unavailable" }
    }
} finally { Pop-Location }
