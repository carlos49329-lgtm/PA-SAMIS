# PA-SAMIS for Multi-Objective Stress Testing of Road Object Detectors

[Course paper (PDF)](paper/main.pdf) · [Method and assumptions](docs/mathematical_formulation.md) · [Numerical summary](checked_values.json)

This project asks which simulated driving conditions are worth adding to detector training when only a few hundred tests are available. PA-SAMIS stands for *Perception-Aware Surrogate-Assisted Multi-Objective Optimization and Importance Sampling*. It searches over 16 image and motion variables on three fixed KITTI frames. A visibility rule and an occlusion limit exclude cases in which the scene is too obscured to be useful. We reuse clusters of failures for two separate tasks, fitting a probability sampler and choosing examples for detector fine-tuning.

## What the experiments show

| Experiment | Scope and result |
| --- | --- |
| 1. Search | At 180 evaluations per run, mean feasible hypervolume was 3.3685 for PA-SAMIS and 3.2343 for SE-GP-MOEA. PA-SAMIS led in 9 of 10 paired runs (Holm-adjusted p = 0.0273). Several design choices differ between the two configurations. |
| 2. Probability estimation | The guided sampler found failures on 36.5% of its frozen draws. Weighting the draws gave a mean probability estimate of 1.88% under the assumed prior. The between-run SD was 0.69 percentage points, compared with 0.57 for crude Monte Carlo. The guided sampler reused the bank from 1,800 search evaluations. |
| 3. Detector comparison | Speed affects the braking model and leaves the rendered image unchanged. The sensitivity study uses 432 evaluations per detector. The probability estimates use three runs and different proposal initializations across architectures. |
| 4. Ablation | Removing the search constraints changed mean hypervolume from 3.3017 to 3.3394. The proportion of evaluations yielding a valid failure fell from 74.3% to 30.6%. Both configurations were scored using the same validity thresholds. |
| 5. Sensitivity | With 150 search evaluations, the mean hypervolume gap over SE-GP-MOEA was 0.0194, 0.0050 and 0.1880 at 6, 10 and 16 active dimensions. Each setting used five seeds. |
| 6. Fine-tuning | Guided augmentation improved localization relative to random augmentation under both stress conditions below. The clean-image interval includes zero. |

Experiments 1–5 use frames 0088, 0072 and 0004. IDs refer to the [filtered subset](data/kitti_subset/manifest.json). In Experiment 6, frames 0000–0099 supply training examples, 0100–0114 select checkpoints and 0115–0149 form the test set.

| Localization on 35 test frames | Random F1 | Guided F1 | Guided minus random, percentage points (paired 95% interval) |
| --- | ---: | ---: | ---: |
| Clean | 78.79% | 78.85% | +0.06 [−3.85, +3.96] |
| Replay | 50.19% | 55.38% | +5.20 [+0.67, +10.07] |
| Unused centers, three rounds pooled | 42.61% | 47.54% | +4.94 [+2.29, +7.85] |

The primary metric is class-agnostic micro F1 on 162 retained traffic boxes. We process predictions with confidence at least 0.20 in descending order. Each must select its highest-IoU retained box, achieve IoU of at least 0.50 and find that box unmatched. All other predictions count as false positives, including those on removed labels or DontCare regions. Appendix B checks the effect of ignoring overlaps with 48 excluded traffic boxes and separately checks FP32 inference. Primary localization used CUDA FP16.

Replay reused a training center in 25 of 35 draws. The other three rounds covered 67 of the 74 centers unused in training. Each of 10,000 paired bootstrap samples resamples whole images, keeping the three rounds together. The intervals are conditional on one checkpoint per training regime. The separate simulated failure estimates of 12.44% for guided and 17.62% for random augmentation use only test frames 0126, 0120 and 0119. These probabilities depend on the chosen prior and event thresholds. They do not measure road crash rates.

## Check the saved results on CPU

Run from the repository root with Python 3.9 or later, NumPy and SciPy. The two commands below read the saved files without training a model or downloading images.

```powershell
python check_numbers.py .
python -m scripts.verify_exp6
```

The first command recomputes selected summaries for all six experiments and checks internal consistency. Compare its JSON output with [checked_values.json](checked_values.json). The second uses the [per-frame counts](results/raw/exp6_hardening.json) and [supplementary counts](results/supplement/exp6_controls.json) to check the paired intervals and pooled standard errors. It needs only NumPy.

## Environment and paper build

```powershell
conda env create -f environment.yml
conda activate pa_samis
python -m pip install -e . --no-deps
python -m pytest tests
python -m scripts.generate_figures_and_tables --skip-gallery
powershell -ExecutionPolicy Bypass -File paper/build.ps1
```

The exporter reads the saved experiment results and archived gallery panels in `plot_inputs/`. It writes nine figures and six tables to `paper/` and `results/`. The paper build uses XeLaTeX, BibTeX and the supplied cover to produce [paper/main.pdf](paper/main.pdf). The public cover omits the student number.

To regenerate the cover from the course Word template, pass `-RefreshCover` to the build script on Windows with Microsoft Word installed. For a private copy, set `PA_SAMIS_STUDENT_ID` in the current shell and pass `-SubmissionDirectory` with an empty location outside the repository. The private PDF and its source files stay in that location.

The verification environment used Windows, Python 3.9.23, PyTorch 2.8.0+cu128, Ultralytics 8.3.222, NumPy 2.0.2, SciPy 1.13.1, scikit-learn 1.6.1, OpenCV 4.12.0.88, Matplotlib 3.9.4 and TeX Live 2026. The environment file specifies minimum versions. For GPU runs, check that the installed PyTorch build supports CUDA. The evaluation machine used an RTX 4060 Laptop GPU.

## Run the experiments on GPU

Use a separate working copy to keep the archived results intact. The following commands regenerate data and **write over experiment outputs**. They require access to the KITTI Parquet shard on Hugging Face, Depth Anything V2 and detector weights. Image and depth caches and trained checkpoints are excluded from the repository.

```powershell
powershell -ExecutionPolicy Bypass -File scripts/run_all.ps1
python -m scripts.exp6_controls
python -m scripts.verify_exp6
python check_numbers.py .
```

The pipeline reuses cached data and existing fine-tuning checkpoints under `data/cache/hardening_runs/`. For a new training run, start in a fresh copy without that cache. The augmentation code fixes the noise reference so that skipping an earlier regime does not change later training images. The controls require the cached Parquet shard and the same four checkpoints as the primary run. Compare the checkpoint hashes in the primary JSON when comparing runs. New training, package versions and GPU arithmetic can change the results. Regenerate supplementary counts after a new evaluation and update the manuscript text separately if results change.
