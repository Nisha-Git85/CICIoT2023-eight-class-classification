# Local repository review

Prepared 2026-11-19. No training, prediction, dataset preparation or metric recomputation was executed. CLI help commands and static Python parsing were used for validation. Git initialization, commits and publication await owner approval.

## Copied evidence

- results/model_comparison.csv is copied from extension_15_models/comparison_15.csv.
- results/figures/random_forest_confusion_matrix.png and roc_curves.png are copied from the final Random Forest figures. The ROC figure covers its eight classes.
- results/metrics contains the 15 completed models' aggregate metrics, confusion matrices, class reports and available timing. Fields are selected from each final result.json; row-level predictions and model objects are excluded.
- configs/data_protocol.json retains the original feature order and split description. source_hashes.json retains dataset sizes and hashes while removing machine paths.
- configs/recorded_environment.json retains the archived pilot package versions. model_hyperparameters.json combines final configurations, the audit summary and explicit extension settings.

## Adapted code

- full_common.py retains preparation and evaluation, with private dependency lookup and unused pilot-directory creation removed.
- full_classical.py retains Logistic Regression, Decision Tree and AdaBoost. Removed branches correspond to the abandoned LinearSVC/LightGBM and superseded RF runner.
- full_xgboost.py retains the external-memory training implementation.
- full_neural.py imports MLP/CNN from the local models module.
- models.py extracts the original MLP/CNN definitions and excludes pilot-only TAN and GCN.
- additional_models.py retains Gaussian, Ridge and log-loss SGD while removing the preliminary pilot execution.
- rf_disk_run.py retains deterministic per-tree generation and disk evaluation. A fresh run starts at zero trees, removing dependence on the private 35-tree checkpoint.
- extension_run.py retains all five extension workers and their recovery logic. Environment-based work paths replace the original directory assumptions. Its old automatic queue and plotting/consolidation functions are omitted in favor of explicit commands.

## New files

README.md, LICENSE, .gitignore, requirements.txt, src/data_preparation.py, src/run_model.py, src/evaluate_models.py, docs/experiment_notes.md, docs/source_provenance.md, this review, and results/figures/experimental_workflow.png.

## Excluded material

Original Parquet files, membership manifests, row-level CSV datasets, memory-mapped arrays, fitted models, checkpoints, cached predictions, temporary files, logs, local environments, bundled dependencies, notebooks from unrelated work, pilot outputs, duplicate recovery runners, personal workbooks and local IDE settings.

## Validation and remaining issues

All retained Python files parse. All three public CLI help commands exit successfully. Import inspection finds NumPy, SciPy, scikit-learn, PyTorch, XGBoost, joblib and DuckDB. pandas is required by DuckDB's DataFrame export. requirements.txt uses archived versions for those dependencies. No project-level conflicting license was found; dependency licenses were excluded with the dependency directories. The MIT author placeholder must be filled before publication.

The folder contains no dataset records, serialized models or row-level predictions. A text scan found no personal user paths, names from the local filesystem, private-key headers or common credential-token patterns. Only result-level aggregate data and PNG figures are included. This scan is evidence of the checks performed, rather than a guarantee against every possible secret format.

No fresh package installation or full-run validation was performed. Original dataset hash matching is enforced. The exact Kaggle derivative URL/version remains missing. Exact membership reproduction requires the original external manifest or the recorded DuckDB hashing behavior. Future source changes can invalidate the extension checkpoint's script hash. Historical full-run environments are only partially documented. The original process monitor is not part of the public CLI; users must monitor available memory. Some original internal modules execute their training body at module scope and should be launched only through run_model.py.

Exact user commands and dataset configuration are in README.md. Results are published evidence; fresh runtime outputs go to the ignored runs directory. The table includes known timing limitations and differing training scopes. The four neural-model outputs represent feature-based tabular classification. No claim of temporal intrusion detection or identical training scope is made.
