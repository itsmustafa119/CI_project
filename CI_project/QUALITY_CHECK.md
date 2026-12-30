# Specification compliance and quality checks

This file records technical checks of the submitted run. It is not an official grading sheet.

| Requirement | Evidence | Status |
|---|---|---|
| Fashion-MNIST 60,000 train / 10,000 test, 28x28 grayscale; normalized | src/preprocessing.py; four raw IDX SHA-256 checks; tests/validate.py | PASS |
| KaggleHub conditional data retrieval (with local-cache bypass) | src/data_setup.py, tests/test_data_setup.py, logs/dataset_setup.log, logs/windows_console.txt | PASS (local and simulated recovery; live download not exercised) |
| Preserve student Windows models and results | tests/reference_results.sha256; source-archive comparison; tests/verify_preserved_run.py | PASS (all uploaded artifacts preserved byte-for-byte, historical logs relocated) |
| Use only 6,000 training trousers; disjoint 4,200 / 900 / 900; fixed seed | data/split_indices.npz, training logs, tests/validate.py | PASS |
| Two separate PyTorch models differing only in bottleneck | src/model.py, src/fit.py, outputs/Training/run32.json, run8.json | PASS |
| Same training subset and optimization / minibatch order | src/fit.py, outputs/Training/run*.json | PASS |
| Save checkpoint at minimum validation loss | outputs/Training/history*.npz, logs/train*.log, logs/validation.log | PASS |
| Freeze 95th-percentile calibration threshold before test | src/evaluation.py, logs/calibration.log, outputs/Calibration/threshold_errors.npy, frozen_model.json | PASS |
| One full test inference by primary model; cache label, reconstruction, MSE, decision | src/test.py, logs/test.log, outputs/Test_Results/testResults.npz, test_predictions.csv | PASS |
| Q1.1: print and tabulate every layer including convolution settings | outputs/Q1_Architecture/architecture.csv, architecture.txt, Report p. 2 | PASS |
| Q1.2: spatial downsampling/upsampling and filter/channel relationship | Report p. 2 | PASS |
| Q1.3: same test trouser and bag; both reconstructions and errors | outputs/Q1_Architecture/modelComparison.png, bottleneck_comparison.csv, Report p. 3 | PASS |
| Q2.1-2.2: curves, settings, best epoch, numeric late-epoch analysis | outputs/Q2_Learning, Report p. 4 | PASS |
| Q3.1: 3 trousers + 3 bags; originals, reconstructions, squared-error maps | outputs/Q3_Reconstruction/3_1.png, Report p. 5 | PASS |
| Q3.2: paired distributions and original threshold | outputs/Q3_Reconstruction/3_2.png, Report p. 6 | PASS |
| Q3.3: discuss cutoff sensitivity without changing threshold | outputs/Q3_Reconstruction/threshold_sensitivity.csv, Report p. 6 | PASS |
| Q4.1: binary confusion matrix of all 10,000 samples | outputs/Q4_Evaluation/4_1.png, confusion_matrix.csv, Report p. 7 | PASS |
| Q4.2: percentage flagged per class; greatest false acceptance vs bag | outputs/Q4_Evaluation/4_2.csv, class_rates.png, Report p. 8 | PASS |
| Q4.3: false positive and false negative with maps, MSE, possible reasons | outputs/Q4_Evaluation/4_3.png, error_cases.csv, Report p. 9 | PASS |
| Executable CPU implementation, English PDF, student numbers, ZIP naming | README, requirements, logs/WINDOWS_ENVIRONMENT.txt, Report_EN.pdf, Report_EN.docx | PASS |

## Audit results — student Windows experiment

- Both models trained on Windows CPU (PyTorch 2.16.0+cpu). The 32-unit best epoch is 50, validation MSE 0.003363938816; the 8-unit best epoch is 49, validation MSE 0.006252769985. Both Windows training sequences show matching epoch losses at printed precision.
- Frozen threshold: 0.00868385485373437. Exactly 45 of 900 calibration images exceed it. The stored primary-checkpoint SHA-256 matches the frozen calibration manifest.
- The 10,000 saved test results give the matrix [[930,70],[301,8699]] (actual rows, predicted columns), Accuracy 96.29%, Precision 99.20%, Recall 96.66%, F1 97.91%, and Balanced Accuracy 94.83%.
- Dress has the worst anomaly false-acceptance rate (219/1000, 21.9%); Bag has 2/1000 (0.2%). The extreme false positive is Trouser #4392, MSE 0.082108088; the extreme false negative is Dress #698, MSE 0.003123334.
- The submitted English report is 11 pages in PDF and DOCX form. Its seven embedded result PNGs are byte-identical to the seven Windows output figures. Numerical tables and analyses Q1–Q4 were updated using the saved Windows artifacts.
- The four bundled raw IDX fingerprints and gzip MD5 values are verified. The code uses matching local data without re-downloading. Recovery logic was tested with simulated KaggleHub data; a live Kaggle download was not performed and the original acquisition origin is not independently established. This is the sole provenance qualification against the Kaggle acquisition requirement.
- No training or new full-test inference was performed for final packaging. The existing Windows checkpoints, calibration arrays, full test arrays, per-image predictions, and question outputs are preserved unchanged.
- The student’s Windows transcript records successful training, calibration, one full-test inference in the fresh experiment, and passing numerical and output checks. It also records expected failures: a guarded repeated test attempt and old Linux manifest mismatch after regeneration. The active manifest is now built from the actual delivered Windows files, not the older run.
- The earlier Linux logs and old manifest are retained in logs/reference_linux/ for historical context only. They are not evidence that the new Windows run is byte-identical to Linux.
- Final executable checks: see logs/final_validation.log. The untouched submitted files can be checked using python -m tests.verify_preserved_run. The default main.py may regenerate outputs; use a separate copy to preserve exact files.

## Scientific limitations

- Reconstruction MSE is not a semantic classifier probability. Smooth dress-like shapes can receive low error; unusual striped trousers can receive high error. Perfect separation is not possible for the overlapping trouser and bag scores in this run.
- The 95th-percentile calibration rule does not imply a 5% test false-positive rate; the observed test normal rate is 7.0%.
- The comparison model is used only for the illustrative two-image Q1.3 comparison; no claim of superior test-wide classification is made.
- The project specification allocates substantial marks to each student's own understanding and analysis. The technical checklist is not an official mark.
