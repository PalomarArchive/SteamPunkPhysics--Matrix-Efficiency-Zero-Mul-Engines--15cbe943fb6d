param(
    [string]$OutputDirectory = (Join-Path $PSScriptRoot 'build'),
    [switch]$RebuildPtx,
    [switch]$SkipLinux
)
$ErrorActionPreference = 'Stop'

$resolvedOutput = [System.IO.Path]::GetFullPath($OutputDirectory)
New-Item -ItemType Directory -Path $resolvedOutput -Force | Out-Null

# Clean stale host build outputs, but NEVER delete shipped precompiled t4_zero_mul_sm70.ptx unless -RebuildPtx is passed!
$staleList = @(
    't4_zero_mul_sm86.ptx',
    'zero_mul_bf16_rust.dll',
    'zero_mul_bf16_rust.lib',
    'zero_mul_bf16_rust.exp',
    'win_bridge.obj'
)
if (-not $SkipLinux) {
    $staleList += @('libzero_mul_bf16_rust.so', 'qwen_safetensors_cli', 'matrix_bench_cli')
}
if ($RebuildPtx) {
    $staleList += @('t4_zero_mul_sm70.ptx', 't4_cb_mma_sm80.ptx')
}
foreach ($stale in $staleList) {
    $stalePath = Join-Path $resolvedOutput $stale
    if (Test-Path -LiteralPath $stalePath) {
        Remove-Item -LiteralPath $stalePath -Force
    }
}

function Convert-ToWslPath([string]$WinPath) {
    $full = [System.IO.Path]::GetFullPath($WinPath)
    $drv = $full.Substring(0, 1).ToLowerInvariant()
    return '/mnt/' + $drv + ($full.Substring(2) -replace '\\', '/')
}

function Find-WslCargoArgs {
    $wslExe = Get-Command wsl.exe -ErrorAction SilentlyContinue
    if (-not $wslExe) { return $null }

    & wsl.exe -e bash -lc 'command -v cargo >/dev/null 2>&1' 2>$null
    if ($LASTEXITCODE -eq 0) {
        return , @()
    }

    $rawList = & wsl.exe --list --quiet 2>$null
    if ($LASTEXITCODE -ne 0 -or -not $rawList) { return $null }
    foreach ($line in $rawList) {
        $clean = ($line -replace "`0", '').Trim()
        if (-not $clean) { continue }
        & wsl.exe -d $clean -e bash -lc 'command -v cargo >/dev/null 2>&1' 2>$null
        if ($LASTEXITCODE -eq 0) {
            return , @('-d', $clean)
        }
    }
    return $null
}

$nativeCargo = Get-Command cargo.exe -ErrorAction SilentlyContinue
$wslArgs = Find-WslCargoArgs
$wslRoot = Convert-ToWslPath $PSScriptRoot
$wslOut  = Convert-ToWslPath $resolvedOutput
$ptxOut  = Join-Path $resolvedOutput 't4_zero_mul_sm70.ptx'
$ptxSm80Out = Join-Path $resolvedOutput 't4_cb_mma_sm80.ptx'

$linuxBuilt = $false
if (-not $SkipLinux -and ($null -ne $wslArgs)) {
    Write-Host "[1/4] Building & testing Linux libzero_mul_bf16_rust.so + safetensors CLI via WSL build.sh..."
    $ptxFlag = if ($RebuildPtx) { ' --rebuild-ptx' } else { '' }
    $wslBuildCmd = 'set -euo pipefail && bash ''' + $wslRoot + '/build.sh'' --output-dir ''' + $wslOut + '''' + $ptxFlag
    & wsl.exe @wslArgs -e bash -lc $wslBuildCmd
    if ($LASTEXITCODE -ne 0) { throw "WSL Linux build.sh failed with exit code $LASTEXITCODE" }
    $linuxBuilt = $true
} else {
    Write-Host "[1/4] Skipping Linux .so build (-SkipLinux or no WSL Rust toolchain detected)."
}

if ($RebuildPtx -or (-not (Test-Path -LiteralPath $ptxOut)) -or (-not (Test-Path -LiteralPath $ptxSm80Out))) {
    if ((-not (Test-Path -LiteralPath $ptxOut)) -or (-not (Test-Path -LiteralPath $ptxSm80Out))) {
        Write-Host "[2/4] Compiling pure-Rust nvptx64-nvidia-cuda SM 7.0+ and SM 8.0+ MMA PTX kernels..."
        if ($null -ne $wslArgs) {
            $wslPtxCmd = 'set -euo pipefail && rm -rf /tmp/rust_t4_ptx_target /tmp/rust_t4_ptx_sm80_target && cd ''' + $wslRoot + ''' && RUSTC_BOOTSTRAP=1 CARGO_TARGET_DIR=/tmp/rust_t4_ptx_target cargo rustc --manifest-path device/Cargo.toml --release --target nvptx64-nvidia-cuda -Zbuild-std=core -- --emit=asm -C target-cpu=sm_70 && set -- /tmp/rust_t4_ptx_target/nvptx64-nvidia-cuda/release/deps/zero_mul_t4_device*.s && test $# -eq 1 && test -f "$1" && cp "$1" ''' + $wslOut + '/t4_zero_mul_sm70.ptx'' && RUSTC_BOOTSTRAP=1 CARGO_TARGET_DIR=/tmp/rust_t4_ptx_sm80_target cargo rustc --manifest-path device_sm80/Cargo.toml --release --target nvptx64-nvidia-cuda -Zbuild-std=core -- --emit=asm -C target-cpu=sm_80 && set -- /tmp/rust_t4_ptx_sm80_target/nvptx64-nvidia-cuda/release/deps/zero_mul_t4_device_sm80*.s && test $# -eq 1 && test -f "$1" && cp "$1" ''' + $wslOut + '/t4_cb_mma_sm80.ptx'''
            & wsl.exe @wslArgs -e bash -lc $wslPtxCmd
            if ($LASTEXITCODE -ne 0) { throw "WSL nvptx64 PTX build failed with exit code $LASTEXITCODE" }
        } elseif ($nativeCargo) {
            $ptxTmp = Join-Path ([System.IO.Path]::GetTempPath()) 'rust_t4_ptx_win'
            $ptxSm80Tmp = Join-Path ([System.IO.Path]::GetTempPath()) 'rust_t4_ptx_sm80_win'
            if (Test-Path -LiteralPath $ptxTmp) { Remove-Item -LiteralPath $ptxTmp -Recurse -Force }
            if (Test-Path -LiteralPath $ptxSm80Tmp) { Remove-Item -LiteralPath $ptxSm80Tmp -Recurse -Force }
            Push-Location $PSScriptRoot
            try {
                $env:RUSTC_BOOTSTRAP = '1'
                $env:CARGO_TARGET_DIR = $ptxTmp
                & cargo.exe rustc --manifest-path device/Cargo.toml --release --target nvptx64-nvidia-cuda -Zbuild-std=core -- --emit=asm -C target-cpu=sm_70
                if ($LASTEXITCODE -ne 0) { throw "Native cargo nvptx64 SM 7.0 PTX build failed with exit code $LASTEXITCODE" }
                $sFiles = @(Get-ChildItem -Path (Join-Path $ptxTmp 'nvptx64-nvidia-cuda/release/deps') -Filter 'zero_mul_t4_device*.s')
                if ($sFiles.Count -ne 1) { throw "Expected 1 emitted SM 7.0 PTX .s file, found $($sFiles.Count)" }
                Copy-Item -LiteralPath $sFiles[0].FullName -Destination $ptxOut -Force

                $env:CARGO_TARGET_DIR = $ptxSm80Tmp
                & cargo.exe rustc --manifest-path device_sm80/Cargo.toml --release --target nvptx64-nvidia-cuda -Zbuild-std=core -- --emit=asm -C target-cpu=sm_80
                if ($LASTEXITCODE -ne 0) { throw "Native cargo nvptx64 SM 8.0 PTX build failed with exit code $LASTEXITCODE" }
                $s80Files = @(Get-ChildItem -Path (Join-Path $ptxSm80Tmp 'nvptx64-nvidia-cuda/release/deps') -Filter 'zero_mul_t4_device_sm80*.s')
                if ($s80Files.Count -ne 1) { throw "Expected 1 emitted SM 8.0 PTX .s file, found $($s80Files.Count)" }
                Copy-Item -LiteralPath $s80Files[0].FullName -Destination $ptxSm80Out -Force
            } finally {
                Remove-Item Env:RUSTC_BOOTSTRAP -ErrorAction SilentlyContinue
                Remove-Item Env:CARGO_TARGET_DIR -ErrorAction SilentlyContinue
                Pop-Location
            }
        } else {
            throw "PTX files are missing and no Rust nvptx64 toolchain was found."
        }
    } else {
        Write-Host "[2/4] Rebuilt t4_zero_mul_sm70.ptx and t4_cb_mma_sm80.ptx during step [1/4]."
    }
} else {
    Write-Host "[2/4] Keeping shipped precompiled build/t4_zero_mul_sm70.ptx & t4_cb_mma_sm80.ptx (pass -RebuildPtx to recompile)."
}

$rustLib = Join-Path $resolvedOutput 'zero_mul_t4_core.lib'
if ($nativeCargo) {
    Write-Host "[3/4] Building & testing Windows x86_64-pc-windows-msvc staticlib & CLIs (runtime CPUID+XCR0 AVX2 guard) via native cargo..."
    $winTmp = Join-Path ([System.IO.Path]::GetTempPath()) 'rust_t4_win_native'
    if (Test-Path -LiteralPath $winTmp) { Remove-Item -LiteralPath $winTmp -Recurse -Force }
    Push-Location $PSScriptRoot
    try {
        $env:CARGO_TARGET_DIR = $winTmp
        Remove-Item Env:RUSTFLAGS -ErrorAction SilentlyContinue
        & cargo.exe test --release
        if ($LASTEXITCODE -ne 0) { throw "Native cargo test failed with exit code $LASTEXITCODE" }
        & cargo.exe build --release --bins
        if ($LASTEXITCODE -ne 0) { throw "Native cargo bins build failed with exit code $LASTEXITCODE" }
        & cargo.exe build --release --lib --no-default-features
        if ($LASTEXITCODE -ne 0) { throw "Native cargo staticlib build failed with exit code $LASTEXITCODE" }
        Copy-Item -LiteralPath (Join-Path $winTmp 'release/zero_mul_bf16_rust.lib') -Destination $rustLib -Force
        Copy-Item -LiteralPath (Join-Path $winTmp 'release/qwen_safetensors_cli.exe') -Destination (Join-Path $resolvedOutput 'qwen_safetensors_cli.exe') -Force
        Copy-Item -LiteralPath (Join-Path $winTmp 'release/matrix_bench_cli.exe') -Destination (Join-Path $resolvedOutput 'matrix_bench_cli.exe') -Force
    } finally {
        Remove-Item Env:CARGO_TARGET_DIR -ErrorAction SilentlyContinue
        Remove-Item Env:RUSTFLAGS -ErrorAction SilentlyContinue
        Pop-Location
    }
} elseif ($null -ne $wslArgs) {
    Write-Host "[3/4] Cross-compiling pure-Rust x86_64-pc-windows-msvc staticlib (runtime CPUID+XCR0 AVX2 guard)..."
    $testPrefix = if (-not $linuxBuilt) { 'CARGO_TARGET_DIR=/tmp/rust_t4_test cargo test --release && ' } else { '' }
    $wslCmd3 = 'set -euo pipefail && rm -rf /tmp/rust_t4_win_target && cd ''' + $wslRoot + ''' && ' + $testPrefix + 'RUSTC_BOOTSTRAP=1 CARGO_TARGET_DIR=/tmp/rust_t4_win_target cargo build --release --lib --no-default-features --target x86_64-pc-windows-msvc -Zbuild-std=core && cp /tmp/rust_t4_win_target/x86_64-pc-windows-msvc/release/zero_mul_bf16_rust.lib ''' + $wslOut + '/zero_mul_t4_core.lib'''
    & wsl.exe @wslArgs -e bash -lc $wslCmd3
    if ($LASTEXITCODE -ne 0) { throw "WSL Rust Windows staticlib cross-compile failed with exit code $LASTEXITCODE" }
} elseif (Test-Path -LiteralPath $rustLib) {
    Write-Host "[3/4] Using existing prebuilt zero_mul_t4_core.lib."
} else {
    throw "Neither native Windows cargo nor WSL cargo was found to build zero_mul_t4_core.lib."
}

Write-Host "[4/4] Linking Windows zero_mul_bf16_rust.dll via MSVC cl.exe..."
$cSource = Join-Path $PSScriptRoot 'win_bridge.c'
$dllOut  = Join-Path $resolvedOutput 'zero_mul_bf16_rust.dll'
$objOut  = Join-Path $resolvedOutput 'win_bridge.obj'
$impLib  = Join-Path $resolvedOutput 'zero_mul_bf16_rust.lib'
$clFlags = '/nologo /O2 /MT /LD /Brepro /std:c11 /W4 /WX'

$clOnPath = Get-Command cl.exe -ErrorAction SilentlyContinue
if ($clOnPath) {
    $cmd = 'cl.exe ' + $clFlags + ' /Fo"' + $objOut + '" "' + $cSource + '" /link /BREPRO /OUT:"' + $dllOut + '" /IMPLIB:"' + $impLib + '" "' + $rustLib + '"'
} else {
    $vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio/Installer/vswhere.exe'
    if (-not (Test-Path -LiteralPath $vswhere)) { throw 'Installed Visual Studio locator (vswhere.exe) not found.' }
    $installation = & $vswhere -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
    if (-not $installation) { throw 'Installed MSVC x64 tools not found.' }
    $vcvars = Join-Path $installation 'VC/Auxiliary/Build/vcvars64.bat'
    $cmd = 'call "' + $vcvars + '" >nul && cl.exe ' + $clFlags + ' /Fo"' + $objOut + '" "' + $cSource + '" /link /BREPRO /OUT:"' + $dllOut + '" /IMPLIB:"' + $impLib + '" "' + $rustLib + '"'
}
& $env:ComSpec /d /s /c $cmd
if ($LASTEXITCODE -ne 0) { throw "MSVC link failed with exit code $LASTEXITCODE" }

$expectedArtifacts = @('t4_zero_mul_sm70.ptx', 't4_cb_mma_sm80.ptx', 'zero_mul_t4_core.lib', 'zero_mul_bf16_rust.dll')
if ($linuxBuilt) {
    $expectedArtifacts = @('libzero_mul_bf16_rust.so', 'qwen_safetensors_cli', 'matrix_bench_cli') + $expectedArtifacts
}
foreach ($built in $expectedArtifacts) {
    $fp = Join-Path $resolvedOutput $built
    if (-not (Test-Path -LiteralPath $fp)) {
        throw "Expected build artifact missing: $fp"
    }
    $hash = (Get-FileHash -LiteralPath $fp -Algorithm SHA256).Hash.ToLowerInvariant()
    Write-Host ("  SHA256({0}) = {1}" -f $built, $hash)
}

Write-Output $dllOut
