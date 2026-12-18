param([string]$OutputDirectory = (Join-Path $PSScriptRoot 'build'))
$ErrorActionPreference = 'Stop'

$vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio/Installer/vswhere.exe'
if (-not (Test-Path -LiteralPath $vswhere)) { throw 'Installed Visual Studio locator not found.' }
$installation = & $vswhere -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (-not $installation) { throw 'Installed MSVC x64 tools not found.' }
$vcvars = Join-Path $installation 'VC/Auxiliary/Build/vcvars64.bat'

$source = Join-Path $PSScriptRoot 'matrix_minimal.c'
$header = Join-Path $PSScriptRoot 'matrix_minimal.h'
$resolvedOutput = [System.IO.Path]::GetFullPath($OutputDirectory)
New-Item -ItemType Directory -Path $resolvedOutput -Force | Out-Null

$dll = Join-Path $resolvedOutput 'matrix_minimal.dll'
$obj = Join-Path $resolvedOutput 'matrix_minimal.obj'
$lib = Join-Path $resolvedOutput 'matrix_minimal.lib'

$bannerCmd = 'call "' + $vcvars + '" >nul && cl.exe 2>&1'
$bannerLines = & $env:ComSpec /d /s /c $bannerCmd
$clBanner = ($bannerLines | Where-Object { $_ -match 'Compiler Version' } | Select-Object -First 1)
if (-not $clBanner) { $clBanner = 'MSVC cl.exe x64' }
$clBanner = $clBanner.Trim()

$clFlags = @('/O2', '/MT', '/LD', '/std:c11', '/W4', '/WX')
$flagString = '/nologo ' + ($clFlags -join ' ')
$command = 'call "' + $vcvars + '" >nul && cl.exe ' + $flagString + ' /Fo"' + $obj + '" "' + $source + '" /link /OUT:"' + $dll + '" /IMPLIB:"' + $lib + '"'
& $env:ComSpec /d /s /c $command
$clExitCode = $LASTEXITCODE
if ($clExitCode -ne 0) { throw "MSVC build failed with exit code $clExitCode" }

$receipt = [ordered]@{
    format = 'matrix_minimal.build.v3'
    compiler_banner = $clBanner
    command_line_flags = $flagString
    flags = $clFlags
    source_sha256 = (Get-FileHash -LiteralPath $source -Algorithm SHA256).Hash.ToLowerInvariant()
    header_sha256 = (Get-FileHash -LiteralPath $header -Algorithm SHA256).Hash.ToLowerInvariant()
    binary_sha256 = (Get-FileHash -LiteralPath $dll -Algorithm SHA256).Hash.ToLowerInvariant()
    built_utc = [DateTime]::UtcNow.ToString('o')
    exit_code = $clExitCode
}
$receiptJson = $receipt | ConvertTo-Json -Depth 4
$utf8NoBom = New-Object System.Text.UTF8Encoding($false)
[System.IO.File]::WriteAllText((Join-Path $resolvedOutput 'build_receipt.json'), ($receiptJson + "`n"), $utf8NoBom)
[System.IO.File]::WriteAllText((Join-Path $PSScriptRoot 'build_receipt.json'), ($receiptJson + "`n"), $utf8NoBom)
Write-Output $dll
