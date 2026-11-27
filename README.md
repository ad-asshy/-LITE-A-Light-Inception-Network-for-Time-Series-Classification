# Reproducing and extending LITE (Light Inception with boosTing tEchniques)

We rerun the code of

> Ismail-Fawaz, Devanne, Berretti, Weber, Forestier. *Look into the LITE in deep learning for time series classification.* International Journal of Data Science and Analytics 20 (2025) 4029-4049. [doi:10.1007/s41060-024-00708-5](https://doi.org/10.1007/s41060-024-00708-5)

(authors' code: <https://github.com/MSD-IRIMAS/LITE>), compare our numbers with the ones the authors publish, and test three extensions: **channel mixing for the multivariate model (LITEMV) on datasets with many channels** (Improvement A), **a larger receptive field for long series** (Improvement B) and **early stopping** (Improvement C).

**Report:** `paper/main.tex` (IEEE format). **TODO:** add the PDF link here.

> **Status (update before submitting).** UCR: 124 of 128 datasets compared, LITE and LITETime (final merge). UEA: 23 of 30 datasets at the full protocol. Channel mixing: 4 of 6 planned datasets finished (Table 5).

## Contents

```
README.md                 this file
requirements.txt          package versions (see "Environment")
notebooks/                Kaggle notebooks, one per experiment (see "How to reproduce")
scripts/                  merge_ucr.py, compare_uea.py, compare_without.py (run on your own computer)
data/uea_table3_paper.csv Table 3 of the paper (UEA accuracies, all competitors), copied by hand and checked against the paper's averages
results/                  result files of our runs (CSV)
paper/                    main.tex, refs.bib
```

## Environment

All runs were made in **Kaggle notebooks** (Python 3.13, TensorFlow 2.20.0, Keras 3.13.2, two Tesla T4 GPUs). Training needs a GPU; a laptop CPU works only for the smallest datasets.

1. Create a Kaggle notebook, set **Accelerator: GPU T4 x2** and **Internet: On**.
2. Import one of the notebooks from `notebooks/` (File, Import Notebook). Section 0 of each notebook clones the authors' repository, installs `aeon` and `codecarbon`, and patches the authors' `main.py` (see "Problems in the released code").
3. For the scripts in `scripts/`: `pip install pandas scipy openpyxl` and run them with `python3`.

`requirements.txt` lists the versions we know. Versions of `aeon`, `codecarbon` and the plotting packages were not recorded. **TODO:** pin them (command in `requirements.txt`).

## Data

Nothing has to be downloaded by hand. The authors' loader (`aeon.datasets.load_classification`) downloads the UCR and UEA datasets the first time they are used. Each dataset has its official train/test split; there is no validation set.

| Archive | Datasets in the paper | Channels | Used for |
|---|---|---|---|
| UCR | 128 | 1 | reproduction of LITE, receptive field (B), early stopping (C) |
| UEA | 30 | 2 to 1,345 | reproduction of LITEMV, channel mixing |

## How to reproduce each result

Protocol everywhere, as in the paper: **5 runs per dataset, 1,500 epochs, batch size 64**, checkpoint with the lowest training loss, ensemble = average of the 5 runs' probabilities. Every notebook has a settings cell (section 1) and a live progress display. Runs are resumable.

| # | Result | Notebook and setting | Output | Report/README table |
|---|---|---|---|---|
| R1 | 9,814 parameters | cell below, in any notebook after section 0 | printed number | claims table of the paper |
| R2 | UCR reproduction | `lite_ucr_reproduction_first64.ipynb` (datasets 1–64, `N_RUNS = 5`); `scripts/run_shard.py` (datasets 65–128, `--runs 1`, `PASS = 1…5`) | `ucr_comparison_with_authors.csv` | Tables 1–2 |
| R3 | UEA reproduction | `lite_uea_reproduction.ipynb`, `MIX = 0` | `UEA_Reproduction.csv' | Table 3 |

**Result files and the settings that produced them** (`results/`; keep the file names, the scripts find the files by name):

| File | Notebook | Settings in section 1 | Content |
|---|---|---|---|
| `UEA_Reproduction.csv` | `lite_uea_part0.ipynb` | `MIX = 0`, 5 runs, 1,500 epochs, work split in three parts | 16 datasets, five-model ensembles |
| `uea_partrest_orig_results.csv` | `lite_uea_part0.ipynb` | `MIX = 0`, **`RUNS = 1`**, `| 7 datasets, single runs (too slow for five), marked `runs = 1` |
| `UEA_improvement_4.csv` | `lite_uea_improvement_mix16.ipynb` | `MIX = 16`, 5 runs, 1,500 epochs | DuckDuckGeese, FingerMovements, MotorImagery, NATOPS |
| `ucr_reproduction_first64.csv` | `lite_ucr_reproduction_first64.ipynb` | `N_RUNS = 5`, 1,500 epochs | UCR datasets 1–64: LITE mean ± std and LITETime |
| `ucr_comparison_with_authors.csv` | merge of both halves | — | 124 UCR datasets: ours against the authors' per-dataset values, LITE and LITETime |
| `pass1.csv` … `pass5.csv` | `run_shard.py` | 1,500 epochs, 1 run per pass, `PASS = 1…5` | UCR datasets 65–128, one file per pass |
| `litetime_second_half.csv` | `litetime_second_half.ipynb` | LITETime from the 5 pass models | UCR datasets 65–128 (ItalyPowerDemand and Lightning2: 4 models) |
| `ucr_improvement_receptive_field_base.csv` | `lite_ucr_improvement_B_receptive_field.ipynb` | `BASE`, dilations (2, 4), 5 runs, 1,500 epochs | 20 UCR datasets |
| `ucr_improvement_receptive_field_d16.csv` | `lite_ucr_improvement_B_receptive_field.ipynb` | `D16`, dilations (4, 16), 5 runs, 1,500 epochs | 20 UCR datasets |
| `ucr_improvement_receptive_field_l4.csv` | `lite_ucr_improvement_B_receptive_field.ipynb` | `L4`, dilations (2, 4, 8), 5 runs, 1,500 epochs | 20 UCR datasets |
| `results_A_base.csv` | `run_arms.py` | Arm A: original LITE, 1,500 epochs, 1 run | 10 UCR datasets: accuracy, time, energy |
| `results_B_split.csv` | `run_arms.py` | Arm B: 80/20 split, no stopping, 1 run | 10 UCR datasets: accuracy, time, energy |
| `results_C_es.csv` | `run_arms.py` | Arm C: patience 100, tolerance 0.001, 1 run | 10 UCR datasets: accuracy, time, energy, stop epoch |
| `results_D_es_p300.csv` | `run_arms.py` | Arm D: patience 300, tolerance 0.001, 1 run | 10 UCR datasets: accuracy, time, energy, stop epoch |
| `results_c_es_rep/`, `results_d_es_p300_rep/` | `run_arms.py` | Arms C and D, 5 repeats | Symbols and ShapeletSim |


## Results: ours against the paper
"FILL THIS AS PER THE RESULTS"
### Table 1. UCR, the first four datasets (accuracy as a fraction; ours = mean ± std of 5 runs, LITETime = 5-model ensemble)

| Dataset | Test size | LITE ours | LITE authors | LITETime ours | LITETime authors |
|---|---|---|---|---|---|
| Coffee | 28 | 1.0000 ± 0 | 1.0000 | 1.0000 | 1.0000 |
| ItalyPowerDemand | 1029 | 0.9691 ± 0.0018 | 0.9685 | 0.9660 | 0.9670 |
| GunPoint | 150 | 1.0000 ± 0 | 0.9973 | 1.0000 | 1.0000 |
| ECG200 | 100 | 0.8960 ± 0.0102 | 0.8960 | 0.9000 | 0.9200 |

The five runs differ from each other (non-zero std), so the exact agreement of the LITE mean on ECG200 is, we think, coincidence.

### Table 2. UCR, all 124 compared datasets (final merge)

| Same 124 datasets | Ours | Authors | Difference | Wins / ties / losses | Wilcoxon p |
|---|---|---|---|---|---|
| LITE | 0.8303 | 0.8290 | +0.0013 | 59 / 12 / 53 | 0.38 |
| LITETime | 0.8461 | 0.8447 | +0.0014 | 47 / 30 / 47 | 0.37 |

89 of the 124 datasets are within 1 point of the authors. The largest differences are GesturePebbleZ2 (+4.4), Adiac (+2.6), DodgerLoopWeekend (+1.4), AllGestureWiimoteX (−2.6) and SemgHandMovementCh2 (−3.7). The paper's averages (0.8304 for LITE and 0.8462 for LITETime) are over all 128 datasets, so we compare with the authors' per-dataset values on the same 124.

### Table 3. UEA, LITEMV reproduction: ensemble accuracy in %, 16 datasets (5 runs, 1,500 epochs)

| Dataset | Ours: ensemble | Ours: single run, mean ± std | Paper (LITEMVTime) | Difference |
|---|---|---|---|---|
| StandWalkJump | 33.33 | 32.00 ± 2.67 | 66.67 | -33.34 |
| AtrialFibrillation | 6.67 | 6.67 ± 0.00 | 13.33 | -6.66 |
| NATOPS | 87.22 | 87.00 ± 0.97 | 90.00 | -2.78 |
| Libras | 88.33 | 86.00 ± 1.84 | 89.44 | -1.11 |
| PenDigits | 98.37 | 98.00 ± 0.33 | 98.86 | -0.49 |
| BasicMotions | 100.00 | 100.00 ± 0.00 | 100.00 | 0 |
| Epilepsy | 99.28 | 99.42 ± 0.29 | 99.28 | 0 |
| Cricket | 98.61 | 98.61 ± 0.00 | 98.61 | 0 |
| ArticularyWordRecognition | 98.67 | 99.00 ± 0.30 | 97.33 | +1.34 |
| HandMovementDirection | 37.84 | 34.05 ± 3.01 | 35.14 | +2.70 |
| SelfRegulationSCP1 | 79.52 | 78.29 ± 1.07 | 73.04 | +6.48 |
| FingerMovements | 63.00 | 61.00 ± 3.52 | 56.00 | +7.00 |
| UWaveGestureLibrary | 92.19 | 90.69 ± 1.16 | 84.68 | +7.51 |
| ERing | 93.70 | 92.74 ± 0.90 | 84.44 | +9.26 |
| RacketSports | 87.50 | 85.53 ± 1.72 | 73.68 | +13.82 |
| Handwriting | 66.12 | 57.74 ± 1.46 | 40.00 | +26.12 |

On these 16 datasets our mean is 76.90 against 75.03 in the paper (difference +1.87; wins/ties/losses 8 / 3 / 5; Wilcoxon p = 0.244). The average agrees, but several datasets differ from the paper by much more than our run-to-run spread (Handwriting, RacketSports, ERing, UWaveGestureLibrary: higher; StandWalkJump: lower, with only 15 test samples, one sample = 6.7 points). **TODO:** compare with the authors' own `results_multivariate.csv` 


## Problems in the released code (and what we changed)

The notebooks patch the authors' `main.py` when they run; the original file is not edited in this repository.

- `main.py` imports `distutils`, which Python 3.13 no longer has: replaced by a small local `strtobool`.
- The model constructor defaults to `n_epochs=2` and `main.py` never sets it, so the published command trains for **2 epochs**, not 1,500: we added an `--epochs` argument (default 1,500). On Coffee, 50 epochs gave 0.536 accuracy (chance) and 1,500 gave 1.0.
- The README of the authors says to edit a `folder_path` variable that does not exist; data are downloaded by `aeon`.
- `use_multiplexing` is stored by the model class but never passed to the layer builder, so the multiplexing ablation cannot be rerun with the release (from reading the code). **TODO:** confirm with parameter counts.
- The test set is evaluated after every epoch for plotting only (selection uses the training loss), which inflates the measured time and energy. Our parallel workers make timings unclean as well: **do not use our times or CO2 for efficiency claims.** CodeCarbon also placed our server in the Netherlands.
- No random seed is set, and GPU training is not bit-wise repeatable (the same seed gave test RMSE 0.1046 and 0.1124 in two runs): agreement with the paper must be judged against run-to-run spread.
- The authors' loader fails on datasets with unequal series lengths with current `aeon` (CharacterTrajectories: "inhomogeneous shape"; SpokenArabicDigits: "'list' object has no attribute 'shape'").
- DodgerLoopDay, DodgerLoopGame and DodgerLoopWeekend contain missing values. Current `aeon` drops the incomplete series, so our test sets are smaller than the authors' (77, 127 and 126 against 80, 138 and 138). An earlier partial run gave near-constant predictions on them. In the final runs our accuracies are close to the authors' (LITE 0.525, 0.772, 0.983 against 0.540, 0.803, 0.968), but they are not on exactly the same test samples.

## Datasets which were not reproduced
| Group | Datasets | Reason |
|---|---|---|
| UEA, left out | DuckDuckGeese (original model only), InsectWingbeat, PEMS-SF | original model about a day per run; about 25,000 training samples; download failed |
| UEA, loader fails | CharacterTrajectories, SpokenArabicDigits, JapaneseVowels (probably) | unequal series lengths |
| UCR, loader fails | MelbournePedestrian | missing values |
| UCR, loader fails | PLAID, PickupGestureWiimoteZ, ShakeGestureWiimoteZ | unequal series lengths |

## Limitations

Every number rests on the official train/test split of its dataset, so differences smaller than the run-to-run spread are not findings. Our setup (GPU, library versions) differs from the authors', so the rerun of the original model is the fair baseline for the effect of any change. The UCR run was divided between two people on separate Kaggle accounts: datasets 1–64 ran 5 runs per dataset in one notebook; datasets 65–128 ran as five single-run passes, and LITETime for them was rebuilt from the saved models (ItalyPowerDemand and Lightning2 have only 4). The files were merged by dataset name. Improvement B covers 20 UCR datasets and Improvement C only 10 with a single run per arm, so both are indications, not general results.

## Credits and notes

- The model and the data loaders are the authors'; see their repository for its license. Datasets: UCR and UEA archives, downloaded through `aeon`.
