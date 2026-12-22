[README_S1-S4.md](https://github.com/user-attachments/files/36722733/README_S1-S4.md)
# EM-BF | Resolving zircon U–Pb age populations

Code accompanying *Synchronized cyclicity in a magmatic arc and back-arc over 80 Myr*.

EM-BF fits overlapping zircon age populations while accounting for the analytical uncertainty of each age. It uses synthetic mixtures with known population counts to estimate how many populations best describe each observed sample.

## Workflow

| Step | Script | Purpose |
| --- | --- | --- |
| 1 | [S1_EM_bootstrapp_.py](S1_EM_bootstrapp_.py) | Fit candidate mixtures and estimate uncertainties by bootstrapping |
| 2 | [S2_N_selection.py](S2_N_selection.py) | Select the population count and evaluate classification accuracy |
| 3 | [S3_Statist_pops.py](S3_Statist_pops.py) | Assess dispersion and normality within each population |
| 4 | [S4_gmm_plot.py](S4_gmm_plot.py) | Plot the selected mixture and uncertainties in population means |

Run S1 and S2 to select a model. Stop there if you only need the classification. To plot a sample, run S3 before S4.

## Requirements

Use Python 3 in a dedicated environment. Install the scientific libraries with

```bash
python -m pip install numpy pandas openpyxl scipy scikit-learn matplotlib seaborn statsmodels
```

Set the paths in each script before running it. Run the commands below from the directory containing the scripts.

## Prepare the input workbooks

For the default analysis, prepare **five Excel workbooks** in the same format. One contains the observed samples. Each of the other four contains synthetic samples generated from a known number of populations (2, 3, 4 or 5).

Start at cell A1 without a header row. Use two rows per sample. Place each zircon age directly above its absolute 2σ uncertainty, both in Ma. Include the number of analyses in parentheses after the sample ID. The example shows the first four analyses of a 40-grain sample.

| Row | A | B | C | D | E | … |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| 1 | age1 (40) | 478.3 | 455.3 | 451.5 | 493.8 | … |
| 2 | 2σ | 9.9 | 6.8 | 7.6 | 6.6 | … |

For multiple sample sizes from the same distribution, repeat the row pair with distinct IDs such as `age1 (800)`, `age1 (120)`, `age1 (60)` and `age1 (40)`. Preserve these IDs throughout the workflow.

## 1. Fit the age distributions

Set the input path, the number of parallel workers (`N_CORES`) and the number of bootstrap replicates (`N_BOOTSTRAP`, default 500). Run S1 once per workbook. Each run fits models with two through five Gaussian components using heteroscedastic expectation maximization.

```bash
python S1_EM_bootstrapp_.py
```

**Move all three output files to a separate directory after each run.** S1 reuses the same filenames and can overwrite earlier results.

| Output | Contents |
| --- | --- |
| `Validation_Results_.xlsx` | Sample-size-normalized BIC, population means, bootstrap uncertainties and proportions |
| `BF_DIFFS_.xlsx` | Bayes factors comparing successive population counts |
| `Grain_Assignments_.xlsx` | Population assignment and confidence for each analysis |

In the output, `k` denotes the number of fitted populations and `N` the number of analyses within a population. `PopN_SD` measures bootstrap uncertainty in the population mean, not the dispersion of individual ages.

## 2. Select the number of populations

Copy the five `BF_DIFFS_.xlsx` files into one working directory. Rename each copy exactly as shown, including the final underscore in `BF_DIFFS_Obs_.xlsx`.

| Source workbook | Required filename |
| --- | --- |
| Observed samples | `BF_DIFFS_Obs_.xlsx` |
| Synthetic mixtures with 2 populations | `BF_DIFFS_N2.xlsx` |
| Synthetic mixtures with 3 populations | `BF_DIFFS_N3.xlsx` |
| Synthetic mixtures with 4 populations | `BF_DIFFS_N4.xlsx` |
| Synthetic mixtures with 5 populations | `BF_DIFFS_N5.xlsx` |

Set `PATH` to this directory. The study used `ESC = [2, 3, 4, 5]` for population counts and `TAMS = [800, 120, 60, 40]` for sample sizes. Check that the sizes in parentheses in the `Sample` column match `TAMS`.

```bash
python S2_N_selection.py
```

S2 compares each observed sample’s Bayes factors with those of the synthetic mixtures. Classification and validation run together, so all five files must be present.

- `Classification_Results.xlsx` reports the selected population count, confidence and log-likelihood for each observed sample.
- `Confusion_Matrices_.png` shows classification performance by sample size.
- `Confusion_Matrix_abs_.xlsx` gives the corresponding counts.

## 3. Check population statistics (optional)

Set the paths to `Grain_Assignments_.xlsx` from the **observed** S1 run and `Classification_Results.xlsx` from S2.

```bash
python S3_Statist_pops.py
```

`Statistical_Diag_.xlsx` reports the sample ID, population label, grain count, MSWD and Lilliefors *p*-value. An MSWD near 1 indicates scatter consistent with analytical uncertainties. The `Normal?` field reads `Yes` when the test does not reject normality at the 0.05 level.

## 4. Plot a selected sample (optional)

Enter the sample ID exactly as recorded in S1. Set the paths to the following files from the same analysis.

- S1, observed samples — `Validation_Results_.xlsx` and `Grain_Assignments_.xlsx`
- S2 — `Classification_Results.xlsx`
- S3 — `Statistical_Diag_.xlsx`

```bash
python S4_gmm_plot.py
```

The plot overlays the fitted Gaussian components on a histogram of zircon ages. Gray bands show ±2σ bootstrap uncertainty around each population mean.

## Reproducibility

Archive the original workbooks, script revision, configuration settings and outputs together. Record the Python and package versions with `python --version` and `python -m pip freeze > environment.txt`. The original guide does not specify random seeds for bootstrap resampling or training splits, so repeated runs may differ numerically.
