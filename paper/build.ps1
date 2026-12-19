# Default build uses the supplied, public Word cover. A private build is isolated.
param(
  [switch]$RefreshCover,
  [string]$SubmissionDirectory
)
$ErrorActionPreference = "Stop"
$PY = if ($env:CONDA_PREFIX -and (Test-Path -LiteralPath "$env:CONDA_PREFIX\python.exe")) {
  "$env:CONDA_PREFIX\python.exe"
} else {
  "python"
}
$source = $PSScriptRoot
$build = $source
if ($SubmissionDirectory) {
  $build = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($SubmissionDirectory)
  $repo = (Split-Path -Parent $source).TrimEnd('\','/') + [IO.Path]::DirectorySeparatorChar
  if (($build.TrimEnd('\','/') + [IO.Path]::DirectorySeparatorChar).StartsWith($repo, [StringComparison]::OrdinalIgnoreCase)) {
    throw "Choose a submission directory outside the repository."
  }
  if (!(Test-Path -LiteralPath $build)) { New-Item -ItemType Directory -Path $build | Out-Null }
  if (@(Get-ChildItem -LiteralPath $build -Force).Count -gt 0) {
    throw "Choose an empty directory for a new private build."
  }
  & $PY "$source\cover\make_cover_pdf.py" --submission-dir "$build\cover"
  if ($LASTEXITCODE -ne 0) { throw "Private cover generation failed" }
  Copy-Item -LiteralPath "$source\main.tex","$source\references.bib" -Destination $build
  foreach ($dir in "figures","sections","tables") {
    New-Item -ItemType Directory -Path "$build\$dir" | Out-Null
    $ext = if ($dir -eq "figures") { "*.pdf" } else { "*.tex" }
    Get-ChildItem -LiteralPath "$source\$dir" -Filter $ext -File |
      Copy-Item -Destination "$build\$dir"
  }
} elseif ($RefreshCover -or !(Test-Path -LiteralPath "$source\cover\cover.pdf")) {
  & $PY "$source\cover\make_cover_pdf.py"
  if ($LASTEXITCODE -ne 0) { throw "Public cover generation failed" }
}

Push-Location -LiteralPath $build
try {
  foreach ($pass in 1..4) {
    if ($pass -eq 2) {
      bibtex main | Out-Null
    } else {
      xelatex -interaction=nonstopmode -halt-on-error main.tex | Out-Null
    }
    if ($LASTEXITCODE -ne 0) { throw "Build pass $pass failed. Check main.log and main.blg in $build" }
  }
  if (Select-String -Path main.log -Pattern "undefined references|undefined citations|Missing character:|Overfull \\[hv]box") {
    throw "Unresolved reference or layout problem. Check main.log."
  }
  Write-Host "Built $build\main.pdf"
} finally {
  Pop-Location
}
