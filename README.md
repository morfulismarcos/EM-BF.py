[README(1).md](https://github.com/user-attachments/files/36721844/README.1.md)
# Code for *Synchronized cyclicity in a magmatic arc and back-arc over 80 Myr*

These scripts resolve overlapping zircon U–Pb age populations and test how regularly magmatic pulses recurred in seven Famatinian plutons.

| To reproduce or explore | Run | Starting point |
| --- | --- | --- |
| Synthetic validation (Fig. S20 and Supplementary Data S6) | S5 | Population means and model selections in [CV_input.csv](CV_input.csv) |
| Recurrence intervals and Monte Carlo tests (Supplementary Table S6) | S6 | Population means from Table S3, included in S6 |
| Population fitting and model selection | S1 → S2 | Observed zircon ages and four synthetic training workbooks |
| Population diagnostics and plots | S3 → S4 | Outputs of S1 and S2 |

## Quick start

S5 and S6 run independently from fitted ages. To refit grain ages, start with S1. Use a clean Python 3.12 environment and run the following commands from the repository directory.

```bash
python -m pip install -r requirements-cv.txt
python S5_CV_validation.py
python S6_Monte_Carlo_CV.py
```

Keep the CSV beside S5. Both scripts write to `results/` and replace previous outputs with the same names. See [Expected results](#expected-results) to check the run.

## Input data for S1–S4

Install the additional libraries for classification and plotting. The command also includes statsmodels for the Lilliefors test.

```bash
python -m pip install scipy scikit-learn seaborn statsmodels
```

Prepare **five workbooks per calibration** in separate directories for Datasets A and B. Use one observed workbook and four synthetic workbooks (2–5 populations).

[Example workbook](examples/age_distributions_input.xlsx) · One three-population distribution at four sample sizes. This illustrates the layout only.

Start at A1 without headers. Place each zircon age (Ma) above its absolute 2σ uncertainty (Ma). The first three analyses are shown below.

| A | B | C | D |
| --- | ---: | ---: | ---: |
| age1 (800) | 455.163 | 456.106 | 483.137 |
| 2σ | 8.312 | 10.680 | 7.224 |

Append the sample size in parentheses to each ID and preserve it across files. The study used 800, 120, 60 and 40 analyses per synthetic distribution.

## Scripts

### S1_EM_bootstrapp_.py — Fit age populations

Set the file paths, `N_CORES` and `N_BOOTSTRAP`. Run S1 once per workbook. Defaults are 2–5 Gaussian components and 500 bootstrap replicates. The EM algorithm accounts for individual age uncertainties.

**Use a separate output directory for each run.** S1 reuses all three filenames.

| Output | Contents |
| --- | --- |
| `Validation_Results_.xlsx` | Model fit, population means, proportions and bootstrap uncertainties. `PopN_SD` describes uncertainty in the estimated mean, not the spread of grain ages. |
| `BF_DIFFS_.xlsx` | Bayes factors for successive model comparisons |
| `Grain_Assignments_.xlsx` | Population assignment and confidence for each analysis |

### S2_N_selection.py — Select the number of populations

Copy each run’s `BF_DIFFS_.xlsx` into one working directory under the exact name below. Keep the trailing underscore in the observed filename.

| Source | Filename |
| --- | --- |
| Observed samples | `BF_DIFFS_Obs_.xlsx` |
| Two synthetic populations | `BF_DIFFS_N2.xlsx` |
| Three synthetic populations | `BF_DIFFS_N3.xlsx` |
| Four synthetic populations | `BF_DIFFS_N4.xlsx` |
| Five synthetic populations | `BF_DIFFS_N5.xlsx` |

Set `PATH` to this directory. Check `ESC = [2, 3, 4, 5]` and `TAMS = [800, 120, 60, 40]` against the training data. Verify that the sample IDs still include the sample sizes. Run S2 with all five files present.

`Classification_Results.xlsx` reports the selected population count, confidence and log-likelihood for observed samples. `Confusion_Matrices_.png` and `Confusion_Matrix_abs_.xlsx` show validation results by sample size.

### S3_Statist_pops.py — Check individual populations

Set the paths to the observed `Grain_Assignments_.xlsx` and `Classification_Results.xlsx`. Run S3 to generate `Statistical_Diag_.xlsx` with grain counts, MSWD and Lilliefors normality tests for each population. In this file, `N` counts analyses within a population.

### S4_gmm_plot.py — Plot a selected sample

Set the sample ID and the paths to the observed `Validation_Results_.xlsx`, `Grain_Assignments_.xlsx`, `Classification_Results.xlsx` and `Statistical_Diag_.xlsx`. Run S4 to plot the age histogram and fitted Gaussian components. Shading indicates ±2σ bootstrap uncertainty in each population mean.

### S5_CV_validation.py — Test for artificial regularity

S5 computes the coefficient of variation (CV) of successive age intervals as their sample standard deviation divided by their mean. Negative ΔCV (recovered CV minus original CV) indicates more regular spacing after fitting.

- **Test 1 (Fig. S20A).** Compare all three fits per synthetic sample with the known population ages.
- **Test 2 (Fig. S20B).** Retain the selected fit for each sample with at least three recovered populations. Two populations yield only one interval, for which the sample standard deviation is undefined.

Outputs include `CV_validation_results.xlsx` and `Supplementary_Fig_20` in PDF, SVG and PNG formats.

### S6_Monte_Carlo_CV.py — Test regularity within each pluton

S6 compares each observed CV with one million homogeneous Poisson sequences of the same population count. It draws exponential intervals using NumPy seed 42. The lower-tail *p*-value is (1 + number of simulated CVs ≤ observed CV) / 1,000,001. Results are saved in `Supplementary_Table_S6.xlsx`.

## Expected results

| Check | Expected value |
| --- | --- |
| S5, Test 1 | 600 samples × 3 fits = 1,800 comparisons |
| S5, Test 2 | 498 usable samples. The procedure selected two populations for 99 samples and returned no classification for three. |
| Median ΔCV in Test 2 | Correct count +0.0004 (404), underestimated −0.0015 (64), overestimated +0.1869 (30) |
| S6, seven plutons | CV 0.0729–0.2713 and *p* 0.00425–0.02032 |

## Reproducibility

S5 and S6 were tested with Python 3.12.16 and the [pinned dependencies](requirements-cv.txt). S5 reads original and fitted ages exported from the **CV data** sheet of Supplementary Data S6. S6 embeds the Dataset A means in `ages`.

For S1–S4, record the input files, code revision, environment, settings and random seeds. The original guide does not specify seeds for resampling or training splits.

## License

[MIT license](MIT%20License.txt)
