# Fashion-MNIST Anomaly Detection — Convolutional Autoencoders

**Computational Intelligence | Project 2**

**Students:** 40231435 · 40131436

This project investigates unsupervised image anomaly detection using a convolutional autoencoder trained on normal clothing (trousers) only. Two bottleneck sizes (32 and 8) are compared under the same training conditions. The primary model detects unfamiliar clothing using reconstruction mean squared error (MSE), with a decision threshold fixed before the test set is evaluated.

The repository contains the implementation, verified Fashion-MNIST data, trained checkpoints, the complete **student Windows CPU experiment**, reproducibility logs, tests, and the English experimental report ([PDF](Report_EN.pdf), [editable Word](Report_EN.docx)). The saved Windows models, 10,000 predictions, seven figures and numerical results are the submission reference. Earlier Linux audit logs are isolated under `logs/reference_linux/`.

## Contents

- [Quick start](#quick-start)
- [Execution modes](#execution-modes)
- [Dataset and experimental design](#dataset-and-experimental-design)
- [Results and interpretation](#results-and-interpretation)
- [Question-by-question evidence](#question-by-question-evidence)
- [Repository layout](#repository-layout)
- [Verification and troubleshooting](#verification-and-troubleshooting)
- [Reproducibility and limitations](#reproducibility-and-limitations)
- [References and attribution](#references-and-attribution)

## Quick start

### Requirements

- Python 3.12 recommended (independent validation environment: Python 3.12.16; exact Windows Python version was not captured).
- PyTorch, NumPy, Matplotlib, scikit-learn and KaggleHub.
- CPU execution; a GPU is not required.
- Internet access for dependency installation and dataset recovery when required.

Download/extract the submitted archive, or clone the repository using its actual GitHub URL. Open the directory containing `main.py` and `requirements.txt` (the `CI_project` directory in the submitted ZIP).

### Windows / VS Code (PowerShell)

Open **Terminal → New Terminal** in VS Code, with PowerShell selected.

```powershell
py --version
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m tests.verify_preserved_run
.\.venv\Scripts\python.exe -m tests.validate
.\.venv\Scripts\python.exe -m tests.verify_outputs
```

These three checks work without regenerating the supplied Windows figures or training the models. The exact-byte preservation check applies to the untouched Windows submission; run it **before** regenerating outputs, retraining or recovering missing files. To demonstrate regeneration run `python main.py` in a separate extracted copy. The program uses project-relative paths, and the Windows commands invoke the virtual environment directly, so activation is unnecessary.

### Linux or macOS (shell)

```bash
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m tests.verify_preserved_run
.venv/bin/python -m tests.validate
.venv/bin/python -m tests.verify_outputs
```

## Execution modes

| Purpose | Command (using the environment's Python) |
|---|---|
| Verify cached experiment and regenerate all question outputs | `python main.py` |
| Train both models, calibrate, test, and regenerate all outputs | `python main.py --train` |
| Verify local dataset only; never download | `python -m src.data_setup --verify-only` |
| Recover missing/corrupt data if needed | `python -m src.data_setup` |
| Check unchanged reference artifact hashes | `python -m tests.verify_preserved_run` |
| Check numerical consistency of experiment | `python -m tests.validate` |
| Check required question outputs | `python -m tests.verify_outputs` |
| Run all four dataset setup/recovery unit tests | `python -m unittest -v tests.test_data_setup` |

In Windows PowerShell, replace `python` with `.\.venv\Scripts\python.exe` if the environment is not activated.

**Default run (use a separate extracted copy):** uses saved checkpoints and test results; verifies the model on validation/calibration data, verifies the cached reconstructions and decisions, and regenerates the Q1–Q4 evidence. It does not retrain or repeat the main model's full-test inference.

**Full fresh experiment:** use a separate extracted or cloned copy.

```powershell
.\.venv\Scripts\python.exe main.py --train
```

This trains both models (50 epochs each), selects both minimum-validation-MSE checkpoints, freezes the threshold, evaluates the 10,000 test images once using the primary model, and regenerates all question outputs. Checkpoints and result files in the working copy are overwritten. The bundled report describes the actual Windows run, rather than any future run on another machine.

The final successful execution message is:

```text
PASS: Q1 shapes and comparison MSEs; Q2 history; Q3 examples and sensitivity; Q4 matrix, class counts, error cases and all seven PNGs.
All required question outputs generated from the cached test run.
```

### Individual question commands

Run these on a separate extracted Windows reference copy, or after a successful fresh run.

```powershell
.\.venv\Scripts\python.exe -m src.question1
.\.venv\Scripts\python.exe -m src.question2
.\.venv\Scripts\python.exe -m src.question3
.\.venv\Scripts\python.exe -m src.question4
.\.venv\Scripts\python.exe -m src.diagnostics
.\.venv\Scripts\python.exe -m tests.verify_outputs
```

Q4 supplementary metrics and the class-rate plot are generated by `src.diagnostics`. The architecture alone can be displayed with `python -m src.architecture`. Question modules expect the required cached results/checkpoints to exist.

### Manual training demonstration

The recommended training command is `python main.py --train`, which manages the stage order, cache invalidation and logs. For an instructor requesting individual training steps, the equivalent core operations are:

```text
python -m src.data_setup
python -m src.fit 32
python -m src.fit 8
python -m src.evaluation
python -m src.test
```

**Do not run the manual sequence against the reference delivery.** Use a disposable copy with the previous test cache removed or moved aside before any model training. The standalone test module intentionally refuses to overwrite an existing `outputs/Test_Results/testResults.npz`. Both the model and calibration must belong to the current run; use the orchestrator instead of mixing new models with old results.

## Dataset and experimental design

| Property | Value |
|---|---|
| Dataset | Fashion-MNIST, 28 × 28 grayscale images |
| Original training / test sizes | 60,000 / 10,000 |
| Normal class | Trouser (label 1) |
| Anomaly class | All nine other classes |
| Normal training subset | 4,200 trousers |
| Validation subset | 900 trousers |
| Calibration subset | 900 trousers |
| Test set | 10,000 images (1,000 normal; 9,000 anomalies) |
| Input scale | [0, 1] |
| Random seed | 42 |
| Bottleneck sizes | 32 (primary), 8 (comparison) |
| Optimizer | Adam |
| Learning rate | 0.001 |
| Mini-batch size | 64 |
| Epochs | 50 for each model |
| Checkpoint criterion | Minimum validation MSE |
| Decision threshold | 95th percentile of calibration MSE |

The three development splits are disjoint and contain only trousers. The test labels are not used for training, checkpoint selection or threshold calibration.

### Data acquisition and integrity

Data setup first checks all four original IDX payloads against fixed raw SHA-256 fingerprints. If verified local data is present, it is reused without downloading or importing KaggleHub. Missing or corrupted files are recovered from matching local raw IDX data when available; otherwise the code requests the version-pinned Kaggle dataset:

`zalando-research/fashionmnist/versions/4`

Recovered files must match the expected raw bytes and row order before installation. CSV-only or reordered data is not accepted as a replacement for the reference IDX files.

The supplied data was already verified, so no live Kaggle download was made during the Windows run or final validation. Local and simulated KaggleHub recovery were tested; live remote recovery remains unverified. The original acquisition provenance is not independently established.

### Method

1. Train a convolutional autoencoder to reconstruct normal images.
2. Retain the checkpoint with the lowest validation reconstruction error.
3. Compute the 95th percentile of reconstruction MSE on held-out normal calibration images.
4. Freeze the model hash and threshold before accessing the test set.
5. Flag an image as anomalous when its reconstruction MSE is strictly greater than the threshold.

MSE measures the mean squared difference across the image's 784 pixels. The threshold is a decision rule, not an estimated probability of anomaly. The 8-unit comparison model is used specifically for the two Q1.3 examples; the primary 32-unit model produces the full test predictions.

## Results and interpretation

All numbers below come from the bundled student Windows CPU experiment (PyTorch 2.16.0+cpu). The two saved checkpoints and all outputs are unchanged from the supplied Windows Results archive.

### Model comparison

| Model | Trainable parameters | Best epoch | Best validation MSE |
|---|---:|---:|---:|
| Bottleneck 32 (primary) | 111,521 | 50 | 0.0033639388 |
| Bottleneck 8 | 36,233 | 49 | 0.0062527700 |

The larger bottleneck retains more reconstruction information under the tested conditions. A smaller MSE is evidence of better reconstruction, not proof that anomaly classification must improve.

![Q1 bottleneck reconstruction comparison](outputs/Q1_Architecture/modelComparison.png)

![Q2 learning curves](outputs/Q2_Learning/learning_curve.png)

### Test performance

Frozen threshold: **0.00868385485373437**.

| Metric | Reference value |
|---|---:|
| Accuracy | 96.29% |
| Precision (anomaly) | 99.20% |
| Recall (anomaly) | 96.66% |
| Specificity | 93.00% |
| F1-score | 97.91% |
| Balanced accuracy | 94.83% |
| ROC AUC | 0.988477 |
| Average precision | 0.998388 |

| Actual / Predicted | Normal | Anomaly |
|---|---:|---:|
| Normal | 930 (TN) | 70 (FP) |
| Anomaly | 301 (FN) | 8,699 (TP) |

![Q4 confusion matrix](outputs/Q4_Evaluation/4_1.png)

![Q4 flagging rates by class](outputs/Q4_Evaluation/class_rates.png)

Dresses account for 219 of 301 false negatives (72.8%); only two of 1,000 bags are incorrectly accepted. The new extreme false-negative example is Dress #698 (MSE 0.003123334), compared with striped Trouser #4392 (MSE 0.082108088), the false-positive example. Smooth, vertically elongated dresses may resemble features learned from trousers. Conversely, unusual striped trousers can be poorly reconstructed despite being normal. These interpretations are supported by the image examples, not causal proofs. The 90% anomaly prevalence also means accuracy must be interpreted alongside specificity and balanced accuracy.

## Question-by-question evidence

| Question | Purpose | Files |
|---|---|---|
| Q1.1–1.3 | Model structure, tensor shapes, bottleneck comparison | [Architecture CSV](outputs/Q1_Architecture/architecture.csv), [comparison figure](outputs/Q1_Architecture/modelComparison.png), [MSE comparison](outputs/Q1_Architecture/bottleneck_comparison.csv) |
| Q2.1–2.2 | Learning curves, best epoch and late-epoch analysis | [Curve](outputs/Q2_Learning/learning_curve.png), [loss history](outputs/Q2_Learning/loss_history.csv), [run info](outputs/Q2_Learning/run_info.json) |
| Q3.1–3.3 | Reconstruction examples, error maps, score distributions and threshold sensitivity | [Reconstruction](outputs/Q3_Reconstruction/3_1.png), [distribution](outputs/Q3_Reconstruction/3_2.png), [sensitivity](outputs/Q3_Reconstruction/threshold_sensitivity.csv) |
| Q4.1–4.3 | Confusion matrix, class rates and misclassified cases | [Matrix](outputs/Q4_Evaluation/4_1.png), [class rates](outputs/Q4_Evaluation/4_2.csv), [error examples](outputs/Q4_Evaluation/4_3.png), [metrics](outputs/Q4_Evaluation/metrics.json) |

![Q3 error distributions](outputs/Q3_Reconstruction/3_2.png)

![Q4 false-positive and false-negative examples](outputs/Q4_Evaluation/4_3.png)

Read the [English report](Report_EN.pdf) for the full question answers and scientific discussion.

## Repository layout

```text
CI_project/
├── main.py
├── requirements.txt
├── README.md
├── Report_EN.pdf
├── Report_EN.docx
├── QUALITY_CHECK.md
├── src/
│   ├── paths.py
│   ├── data_setup.py
│   ├── preprocessing.py
│   ├── model.py
│   ├── fit.py
│   ├── training.py
│   ├── reconstruction.py
│   ├── evaluation.py
│   ├── test.py
│   ├── architecture.py
│   ├── comparison.py
│   ├── question1.py
│   ├── question2.py
│   ├── question3.py
│   ├── question4.py
│   └── diagnostics.py
├── data/
├── models/
│   ├── model32.pth
│   └── model8.pth
├── outputs/
│   ├── Q1_Architecture/
│   ├── Q2_Learning/
│   ├── Q3_Reconstruction/
│   ├── Q4_Evaluation/
│   ├── Training/
│   ├── Calibration/
│   └── Test_Results/
├── logs/
└── tests/
```

All locations are anchored to the project through `src/paths.py`. The test NPZ contains all original images, reconstructions, labels, scores, threshold and decisions. A companion CSV contains per-image predictions; these are not substitutes for the actual inference during fresh training.

## Verification and troubleshooting

```powershell
.\.venv\Scripts\python.exe -m src.data_setup --verify-only
.\.venv\Scripts\python.exe -m tests.validate
.\.venv\Scripts\python.exe -m tests.verify_outputs
.\.venv\Scripts\python.exe -m unittest -v tests.test_data_setup
```

| Symptom | Action |
|---|---|
| `py` is not found | Install Python 3.12 and make the launcher available; reopen VS Code. |
| Missing module | Install requirements using the same virtual-environment Python as the run command. |
| Dataset missing/corrupt | Run `python -m src.data_setup`; recovery requires verified local raw data or access to Kaggle. |
| Test results already exist | Use `python main.py` for the existing run or `python main.py --train` in a separate copy for fresh results. |
| Exact hash verification fails after regeneration | Use numeric validation for the regenerated run; exact hashes are intended for the untouched reference delivery. |
| Blank plot windows | No interactive windows are expected; plots are saved under `outputs/`. |

See [quality checks](QUALITY_CHECK.md), [Windows environment](logs/WINDOWS_ENVIRONMENT.txt), [student console transcript](logs/windows_console.txt), and [final validation](logs/final_validation.log). The active [submission hash manifest](tests/reference_results.sha256) records the current Windows package. The historical Linux logs are not evidence of the Windows run.

## Reproducibility and limitations

The student executed both training stages and the full test workflow on Windows. The Windows transcript shows identical epoch losses in two training sequences at the displayed precision, followed by passing validation and question-output checks. The actual Windows model, output and plot files are preserved byte-for-byte in this submission. Independent verification of the saved data, checkpoints, calibration, 10,000 cached decisions and Q1–Q4 artifacts passed without repeating the primary full-test forward pass. The older Linux reference (96.37% accuracy) differs slightly from the Windows reference (96.29%); this is a cross-run comparison, not proof of identical cross-platform training.

Cross-platform/library-version variations may change numerical results; the supplied experiment is the reference. Calibration false flags were 45/900 (5.0%), but test false flags were 70/1,000 (7.0%). A percentile threshold is not a guarantee of identical rates on new samples. The overlapping class reconstruction-score distributions rule out perfect separation by this scalar threshold in the reported test data. No test-label-based threshold tuning is performed; Q3 sensitivity analysis is descriptive only.

## References and attribution

- [Fashion-MNIST — Zalando Research](https://github.com/zalandoresearch/fashion-mnist)
- [Fashion-MNIST on Kaggle](https://www.kaggle.com/datasets/zalando-research/fashionmnist)
- [KaggleHub](https://github.com/Kaggle/kagglehub)
- [PyTorch](https://pytorch.org/)

Fashion-MNIST's bundled attribution and license are provided in [data/LICENSE](data/LICENSE). No new license is asserted for the student implementation.
