# Run Experiments 1-6 and rebuild the primary figures and tables.
$ErrorActionPreference = "Stop"
$PY = if ($env:CONDA_PREFIX -and (Test-Path "$env:CONDA_PREFIX\python.exe")) {
  "$env:CONDA_PREFIX\python.exe"
} else {
  "python"
}
Write-Host "Using Python interpreter: $PY"

function Invoke-ProjectPython {
  param([string[]]$PythonArgs)
  & $PY @PythonArgs
  if ($LASTEXITCODE -ne 0) {
    throw "Python exited with code $LASTEXITCODE while running $($PythonArgs -join ' ')"
  }
}

Push-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)
try {
  Write-Host "=== [0/7] Running Unit Tests ==="
  Invoke-ProjectPython @("-m", "pytest", "tests/test_pa_samis_core.py", "-v")

  Write-Host "=== [1/7] Preparing Real KITTI Subset + Dense Depth ==="
  Invoke-ProjectPython @("data/download_kitti_subset.py")

  Write-Host "=== [2/7] Running Exp 1: Main Multi-Objective Benchmark (6 Algs x 10 Seeds) ==="
  Invoke-ProjectPython @("-m", "scripts.run_exp1_moea")

  Write-Host "=== [3/7] Running Exp 2: Unbiased Rare-Event Risk Estimation (N_ref=2500 + 4 Algs x 10 Seeds) ==="
  Invoke-ProjectPython @("-m", "scripts.run_exp2_risk")

  Write-Host "=== [4/7] Running Exp 3: Cross-Architecture Vulnerability & Sobol Sensitivity ==="
  Invoke-ProjectPython @("-m", "scripts.run_exp3_cross_arch")

  Write-Host "=== [5/7] Running Exp 4: Component Ablation Study ==="
  Invoke-ProjectPython @("-m", "scripts.run_exp4_ablation")

  Write-Host "=== [6/7] Running Exp 5: Hyperparameter Sensitivity & Dimensionality Scaling ==="
  Invoke-ProjectPython @("-m", "scripts.run_exp5_sensitivity")

  Write-Host "=== [7/7] Running Exp 6: Closed-Loop Perception Hardening (35 Held-Out Test Frames) ==="
  Invoke-ProjectPython @("-m", "scripts.run_exp6_hardening")

  Write-Host "=== [EXPORT] Generating PDF, SVG, 600-DPI PNG and LaTeX tables ==="
  Invoke-ProjectPython @("-m", "scripts.generate_figures_and_tables")
  Write-Host "Primary outputs updated. For Appendix B controls run python -m scripts.exp6_controls."
} finally {
  Pop-Location
}
