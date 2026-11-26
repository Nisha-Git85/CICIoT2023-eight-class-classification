# Source provenance

Retained source modules were adapted for configurable paths. Source locations below are relative to the original benchmark directory.

- full_classification_run/src/full_classical.py -> src/full_classical.py; original text SHA-256 5555aae53e3e876ee9f1d95316b0cf37441493625736bcbae2c83a439ec9c8ae
- full_classification_run/src/full_xgboost.py -> src/full_xgboost.py; original text SHA-256 f1407b36eaa0cc3adac20c529694f544d2b94245f45348ddaf3f021beae2be81
- full_classification_run/src/full_neural.py -> src/full_neural.py; original text SHA-256 1452ce08229e290020ed2edcc6bee28b914da29d66961a95c0696fc249208e34
- full_classification_run/src/rf_disk_run.py -> src/rf_disk_run.py; original text SHA-256 9d6bc51000406872f971cfe018d53a412335035c93f483992bd19ea11026f5a4

Additional derived modules: full_common.py from full_classification_run/src/full_common.py; models.py extracts only MLP/CNN classes from classification_run/src/pilot_models.py; additional_models.py omits pilot execution; extension_run.py omits the old queue and consolidation.

Random Forest starts at tree zero if no disk-tree state exists. This replaces dependence on an excluded 35-tree checkpoint while preserving the original seeded tree generation. The preparation CLI reuses the original split algorithm. The public CLI and summaries are packaging additions.
