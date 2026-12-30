$ErrorActionPreference = 'Stop'
$source = (Resolve-Path (Join-Path $PSScriptRoot '..\csrc\q9_ops.cu')).Path
$target = 'C:\ElyAkasia\Project\Deployment\runtime\b13735\win'
$nvcc = "$env:CUDA_PATH\bin\nvcc.exe"
if (!$env:CUDA_PATH -or !(Test-Path -LiteralPath $nvcc)) {
    $nvcc = 'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8\bin\nvcc.exe'
}
if (!(Test-Path -LiteralPath $nvcc)) { throw "Missing nvcc at $nvcc" }
$vcvars = Get-ChildItem 'C:\Program Files*\Microsoft Visual Studio\*\BuildTools\VC\Auxiliary\Build\vcvars64.bat' |
    Where-Object { Test-Path (Join-Path $_.DirectoryName '..\..\Tools\MSVC\14.44.*') } |
    Select-Object -First 1 -ExpandProperty FullName
if (!$vcvars) { throw 'Missing BuildTools with MSVC 14.44' }

Push-Location -LiteralPath $target
try {
    $command = 'call "{0}" -vcvars_ver=14.44 && "{1}" -O3 -arch=sm_120 -lineinfo --shared -Xcompiler "/MD /O2 /EHsc /utf-8" -o q9_ops.dll "{2}"' -f $vcvars, $nvcc, $source
    & $env:ComSpec /d /c $command
    if ($LASTEXITCODE -ne 0) { throw "Build failed ($LASTEXITCODE)" }
    $dll = Get-FileHash -Algorithm SHA256 -LiteralPath '.\q9_ops.dll'
    Write-Output "$($dll.Path) SHA256=$($dll.Hash)"
} finally {
    Pop-Location
}
