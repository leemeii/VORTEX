param(
  [string]$Output = "artifacts/vortex-release.zip"
)

$ErrorActionPreference = "Stop"
$Root = Resolve-Path (Join-Path $PSScriptRoot "..")

$Includes = @(
  "README.md",
  "pyproject.toml",
  "src",
  "tests",
  "scripts",
  "docker"
)

foreach ($Relative in $Includes) {
  $Source = Join-Path $Root $Relative
  if (-not (Test-Path $Source)) {
    throw "Required release path is missing: $Relative"
  }
}

$OutputPath = Join-Path $Root $Output
$OutputParent = Split-Path -Parent $OutputPath
New-Item -ItemType Directory -Path $OutputParent -Force | Out-Null
if (Test-Path $OutputPath) {
  Remove-Item -LiteralPath $OutputPath -Force
}

tar.exe -a -cf $OutputPath -C $Root @Includes
if ($LASTEXITCODE -ne 0) {
  throw "tar.exe failed with exit code $LASTEXITCODE"
}
Write-Output "release_package=$OutputPath"
