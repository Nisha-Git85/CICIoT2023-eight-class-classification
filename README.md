# CICIoT2023 eight-class classification

This CINF 528 project compares 15 classifiers on a cleaned Parquet version of CICIoT2023. The objective is to compare overall and per-class performance under fixed training, validation and test membership, while documenting the computational compromises needed on a 16 GB computer.

Author: [Author name]  
Course: CINF 528, [Institution], [Semester]  
Instructor: [Instructor name]

## Dataset

The official dataset and download information are available from the [Canadian Institute for Cybersecurity](https://www.unb.ca/cic/datasets/iotdataset-2023.html). This experiment used a cleaned Kaggle Parquet derivative. Its precise Kaggle URL and version were not recorded. The official download alone does not establish that it is the same derivative.

The dataset is excluded from this repository. Obtain the matching `train.parquet` and `test.parquet` separately. `configs/source_hashes.json` identifies the exact files used. A saved pandas index is excluded from the model inputs. Preview was excluded. There are 39 numerical features, listed in `configs/data_protocol.json`.

The class order is BENIGN, BRUTE FORCE, DDOS, DOS, MIRAI, RECON, SPOOFING, WEB ATTACK, encoded 0–7.

| Partition | Records | Share of evaluated dataset |
|---|---:|---:|
| Training | 21,646,064 | 64% |
| Validation | 5,411,516 | 16% |
| Test | 6,764,395 | 20% |

The original training file was divided 80/20 using stratification. The original test file was held out. The split uses DuckDB hash-ranked row ordinals within each class, seed 42, and largest-remainder allocation. The original membership manifest is authoritative. Preparation accepts that manifest or recreates the recorded algorithm with DuckDB 2.0.0. The newly packaged preparation path has been statically checked but has not been executed on the full dataset.

## Models

Logistic Regression, Decision Tree, Random Forest, AdaBoost, XGBoost, Gaussian Naive Bayes, SGD Classifier with log loss, Ridge Classifier, Linear SVM with hinge loss, KNN, Bagging, MLP/ANN, 1D-CNN, LSTM and Bi-LSTM.

Gaussian Naive Bayes and Ridge use the original custom NumPy implementations. Bagging is a manually assembled ensemble of decision trees. The final Linear SVM uses `SGDClassifier(loss="hinge")`. Configurations and verification qualifications are in `configs/model_hyperparameters.json`.

## Installation

Use Python 3.13, as in the original environment. From this repository folder on Windows:

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

The pinned versions were recorded in the project's pilot environment. A separate environment lock was not captured for every subsequent full run. Availability of these versions on a fresh package index has not been tested during repository preparation. The original memory helper uses Windows APIs. See the experiment notes before attempting another operating system.

## Prepare the data

Place the matching cleaned files in `datasets/`, which is ignored by Git. The arguments below also accept another dataset directory.

```powershell
.venv\Scripts\python src/data_preparation.py --dataset-dir datasets --work-dir runs
```

To reuse an externally supplied original membership manifest:

```powershell
.venv\Scripts\python src/data_preparation.py --dataset-dir datasets --work-dir runs --manifest datasets/train_validation_manifest.parquet
```

Choose one preparation command. The script checks dataset hashes and refuses to overwrite an existing manifest. It writes memory-mapped arrays and fits the scaler using training data. Generated data and model files stay under `runs/`.

## Train and evaluate

Each command trains one model and then evaluates all training, validation and test rows. Run these sequentially. Full runs can take hours and require substantial disk space. Inspect available RAM before each command. The packaged command does not reproduce the original external process memory monitor, so stop a run if system memory becomes scarce. Checkpoint coverage differs across models.

```powershell
$models = @('Logistic_Regression','Decision_Tree','Random_Forest','AdaBoost','XGBoost','Gaussian_Naive_Bayes','SGD_Classifier','Ridge_Classifier','Linear_SVM_hinge','KNN','Bagging','MLP','1D-CNN','LSTM','Bi_LSTM')
foreach ($model in $models) {
    .venv\Scripts\python src/run_model.py --model $model --work-dir runs
    if ($LASTEXITCODE -ne 0) { break }
}
.venv\Scripts\python src/evaluate_models.py --work-dir runs
```

For a single model, use `--model Random_Forest`, for example. The summarizer reads completed metrics without training. Training modules call the shared evaluator automatically. Existing completed outputs are skipped. Resuming an extension run requires the same script and input-array metadata as its checkpoint. Serialized checkpoints must come from a trusted local run.

## Main results

| Model | Test accuracy | Macro F1 | Cohen's kappa | Macro ROC-AUC |
|---|---:|---:|---:|---:|
| Random Forest | 84.99% | 0.6985 | 0.6806 | 0.9755 |
| 1D-CNN | 84.57% | 0.6751 | 0.6700 | 0.9765 |
| XGBoost | 84.35% | 0.6859 | 0.6632 | 0.9762 |

Random Forest performed best overall on test accuracy, macro F1 and kappa. The 1D-CNN had the highest macro ROC-AUC. Complete results are in `results/model_comparison.csv`. The per-model metric files include confusion matrices and class reports. `roc_curves.png` contains the saved Random Forest per-class curves.

## Computational qualifications and limitations

- KNN used 10,000 proportionally stratified training references and the full evaluation partitions. Its code benchmarks 4,096 queries before evaluation and stops if projected total evaluation exceeds 24 hours.
- Bagging used 250,000 bootstrap draws per tree across 30 trees. Training scopes differ between models.
- Random Forest was assembled and evaluated with trees stored on disk to reduce memory requirements.
- LSTM and Bi-LSTM treated the 39 features within each record as a sequence. Chronological traffic behavior was not evaluated.
- Each classifier has one seeded experimental run, with interrupted attempts resumed where supported. Repeated-run uncertainty is unavailable. Numerical equivalence across environments is not established.
- Existing feature overlaps and conflicting labels limit interpretation of the benchmark results. Preserving the file boundary does not establish feature-level independence.
- CNN fit duration is unavailable. Bagging's reported fit duration excludes earlier saved trees. Some fit timers include validation and checkpoint overhead.
- Exact cleaned-dataset provenance and complete historical software locks remain unresolved. The repository preserves source logic and saved evidence, but a fresh end-to-end execution has not been validated.

## Repository layout

`src/` contains the retained model implementations, shared evaluation and command-line entry points. `configs/` contains feature order, file hashes, hyperparameters and recorded versions. `results/` contains aggregate metrics and selected figures. `docs/` records methods, source provenance and the packaging review. Runtime data are written under the ignored `runs/` directory.

## Citation and license

Cite the source dataset paper: Neto, E. C. P., Dadkhah, S., Ferreira, R., Zohourian, A., Lu, R., and Ghorbani, A. A. (2023). *CICIoT2023: A Real-Time Dataset and Benchmark for Large-Scale Attacks in IoT Environment*. Sensors, 23(13), 5941. https://doi.org/10.3390/s23135941

For this course project, replace the author and course placeholders before publication and cite the eventual repository URL and commit. The MIT license applies to the project code. The dataset and dependencies retain their own licenses.
