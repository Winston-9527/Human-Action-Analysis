# Human Action Analysis

Subject-independent human activity recognition on smartphone inertial sensors (UCI HAR).

This repository studies how well six daily activities (walking, walking upstairs, walking downstairs, sitting, standing, lying) can be recognized from the accelerometer and gyroscope of a waist-worn smartphone, and what the models actually rely on. It covers feature analysis (time vs. frequency domain, accelerometer vs. gyroscope), feature selection and dimensionality reduction, nine hand-crafted-feature classifiers, two deep models on raw signals, ablations, error analysis, and a comparison of data-splitting protocols. Every model is evaluated on subjects that never appear in training.

## Installation

Python 3.10+ is recommended.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Deep models use MPS, CUDA or CPU, in that order of preference.

## Data

The UCI HAR dataset is downloaded from the UCI repository (the samples and 561 features are identical to the Kaggle "Human Activity Recognition with Smartphones" release; the raw inertial signals are included as well).

```bash
bash scripts/download_data.sh      # extracts to data/UCI HAR Dataset
```

## Usage

Run all experiments (E1–E7) and rebuild the tables, figures and report:

```bash
bash run_all.sh
```

Or run one stage from `src/`:

```bash
cd src
python e4_models.py        # grid search of the nine classical models
python e5_eval.py          # test results, bootstrap CIs, McNemar tests
python paper_figures.py    # figures used in the write-up
```

Tables are written to `results/`, figures to `figures/`, the summary page to `docs/RESULTS.html`.

## Evaluation protocol

- **Main result**: the standard split of 21 training and 9 test subjects, with no subject shared between the two.
- **Model selection**: hyper-parameters, feature counts and training epochs are chosen only by 5-fold cross-validation grouped by subject on the training set. The folds are fixed in `results/folds.json`. The test set is used once for reporting.
- **Uncertainty**: percentile bootstrap that resamples subjects (B = 1000), paired bootstrap for model differences, exact McNemar test as a reference.
- **Extra protocols**: leave-one-subject-out over all 30 subjects, and random / time-block / subject-wise splits to quantify how much random splitting inflates accuracy.

## Results

Test set (9 unseen subjects). Deep models are retrained on all 21 training subjects with a fixed number of epochs and five seeds.

| Model | Input | Accuracy | Macro-F1 |
|---|---|---|---|
| LDA (5-d) + kNN | 561 features | 0.965 | 0.965 |
| Linear SVM | 561 features | 0.960 | 0.961 |
| RBF-SVM | 561 features | 0.961 | 0.961 |
| Logistic regression | 561 features | 0.955 | 0.955 |
| LightGBM | 561 features | 0.949 | 0.949 |
| MLP | 561 features | 0.947 | 0.947 |
| Random forest | 561 features | 0.926 | 0.924 |
| kNN | 561 features | 0.882 | 0.878 |
| Decision tree | 561 features | 0.860 | 0.855 |
| 1D-CNN | raw signals | 0.944 | 0.944 ± 0.003 |
| CNN-LSTM | raw signals | 0.939 | 0.939 ± 0.005 |

Main findings:

- Simple linear models on hand-crafted features are the best; the three leading models are statistically indistinguishable on 9 test subjects.
- Dynamic activities are separated mainly by the accelerometer, static postures mainly by gravity-direction features; the gyroscope adds a small but stable gain.
- Sitting vs. standing is the dominant error (about three quarters of the errors of the best model), concentrated in a few subjects.
- Random splitting over-estimates accuracy by 2–6 points because of overlapping windows and same-subject leakage.

Full tables and figures are in `results/`, `figures/` and `docs/RESULTS.html`; the experiment design is in `docs/EXPERIMENT_PLAN.md`. Code comments and figure labels are in Chinese.

## Repository layout

```
src/                 experiments E1–E7 and shared modules
  har_data.py          data loading and feature grouping
  protocols.py         splits, metrics, subject bootstrap, McNemar
  models.py            classical models and search spaces
  deep.py              1D-CNN, CNN-LSTM and the training loop
  e1_eda.py ... e7_protocol.py
  paper_figures.py     figures used in the write-up
  make_report.py       builds docs/RESULTS.html
supplementary/       follow-up runs (gravity-channel CV, ablation CIs, 21-subject deep retraining, split study) with outputs
scripts/             data download
results/  figures/   generated tables and plots
docs/                experiment plan and summary page
```

## Dataset reference

D. Anguita, A. Ghio, L. Oneto, X. Parra, J. L. Reyes-Ortiz. A public domain dataset for human activity recognition using smartphones. ESANN 2013.

## License

MIT, see [LICENSE](LICENSE).
