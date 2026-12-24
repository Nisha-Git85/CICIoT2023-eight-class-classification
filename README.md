# CICIoT2023 Eight-Class Classification

This repository contains the code and results for *When Accuracy Is Not Enough: Evaluating Rare-Attack Detection on CICIoT2023*, by Nisha Gautam and Abdulhamit Subasi. The study grew out of a CINF 528 course project. It compares 16 classifiers on a fixed eight-class benchmark and examines how often three of those models detect or miss Brute Force and Web Attack records.

## Dataset and evaluation

We used the [cleaned CICIoT2023 Parquet release on Kaggle](https://www.kaggle.com/datasets/stevemekam/cic-iot-attack-dataset-2023-clean-parquet-version), derived from the [official CICIoT2023 dataset](https://www.unb.ca/cic/datasets/iotdataset-2023.html). The dataset is not included here. Obtain `train.parquet` and `test.parquet` separately and check them against `configs/source_hashes.json`. The feature order is recorded in `configs/data_protocol.json`.

The task uses 39 numerical features and eight classes, encoded in this order: BENIGN, BRUTE FORCE, DDOS, DOS, MIRAI, RECON, SPOOFING, and WEB ATTACK.

| Partition | Records | Share |
|---|---:|---:|
| Training | 21,646,064 | 64% |
| Validation | 5,411,516 | 16% |
| Test | 6,764,395 | 20% |

The supplied test file was held out. The supplied training file was split 80/20 into training and validation using class stratification. The original membership manifest is authoritative. The preparation script also supports recreating the recorded split with DuckDB 2.0.0 and seed 42.

## Main results

Random Forest led the 16-model comparison in test accuracy (84.99%), macro-F1 (0.6985), and Cohen’s kappa (0.6806). The 1D-CNN had the highest macro one-versus-rest ROC-AUC (0.9765).

The workshop analysis compares Random Forest, XGBoost, and 1D-CNN on the two rare attack classes using the same held-out test records:

| Model | Brute Force AP | Brute Force recall | Web Attack AP | Web Attack recall |
|---|---:|---:|---:|---:|
| Random Forest | **0.3690** | 21.69% | **0.2840** | **14.75%** |
| XGBoost | 0.3604 | **23.44%** | 0.2413 | 12.70% |
| 1D-CNN | 0.3452 | 19.65% | 0.1938 | 9.61% |

AP is one-versus-rest average precision calculated from saved continuous test scores. Recall is based on the original multiclass predictions. Random Forest ranked highest by AP for both attacks, but XGBoost detected 44 more Brute Force records at the cost of 38 additional false positives under the original decision rule.

The overlap audit found that **3,001,412 of 6,764,395 test records (44.37%)** matched at least one record in the final training partition across all 39 input features. Labels were excluded from matching. The study did not estimate how much this overlap affected performance, and the split does not establish generalization to independent traffic captures.

## Repository layout

- `src/`: Model implementations, data preparation, training, and evaluation scripts.
- `configs/`: Data protocol, source hashes, recorded environment, and model settings.
- `results/`: Saved benchmark metrics and figures.
- `workshop analysis/`: Added analysis for rare-attack average precision and exact feature overlap.
- `docs/`: Experiment notes, implementation details, and source provenance.

## Running the code

The experiments were run on Windows using Python 3.13. From the repository root:

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python src/data_preparation.py --dataset-dir datasets --work-dir runs
.venv\Scripts\python src/run_model.py --model Random_Forest --work-dir runs
.venv\Scripts\python src/evaluate_models.py --work-dir runs
```

Place the matching Parquet files in `datasets/` before preparing the data. If you have the original membership manifest, pass it using `--manifest`. Replace `Random_Forest` with another model identifier supported by `src/run_model.py` to run a different baseline. CDIL-CNN was added separately using an adaptation of [Cheng et al.’s demonstration implementation](https://github.com/LeiCheng-no/CDIL-CNN); the original 15-model runner does not train it.

Full training runs can take hours and require substantial disk space. KNN used 10,000 stratified training references, and Bagging used 250,000 bootstrap draws per tree across 30 trees. Training budgets therefore differ by model. The packaged workflow has not been validated in a fresh end-to-end run.

The workshop AP analysis uses saved labels and continuous prediction scores; confusion matrices alone are not sufficient to reproduce it. Datasets, large score arrays, and checkpoints are not distributed in this repository.

## Citation and license

Dataset citation: Neto, E. C. P., Dadkhah, S., Ferreira, R., Zohourian, A., Lu, R., and Ghorbani, A. A. (2023). *CICIoT2023: A Real-Time Dataset and Benchmark for Large-Scale Attacks in IoT Environment*. Sensors, 23(13), 5941. https://doi.org/10.3390/s23135941

See `LICENSE` for the project code. The dataset, dependencies, and any third-party code retain their own terms.
