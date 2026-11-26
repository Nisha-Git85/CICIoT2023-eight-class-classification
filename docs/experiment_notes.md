# Experiment notes

## Partitions and inputs

All models use the fixed 21,646,064 training, 5,411,516 validation and 6,764,395 test records for evaluation. Training scope differs for KNN and Bagging. The original training file is stratified 80/20; this gives an overall 64/16/20 split. The eight labels are mapped in the order listed in the README. The 39 feature columns are explicit in data_protocol.json. Preview and the saved pandas index are excluded.

The recorded preparation uses finite float32 features without imputation. StandardScaler is fitted incrementally on the complete training partition. Logistic Regression, SGD, Ridge, Gaussian NB, Linear SVM, KNN and all neural models use scaled arrays. Decision Tree, Random Forest, AdaBoost, XGBoost and Bagging use raw arrays. No class weights or class-balancing resampling were applied.

## Selection and reproducibility

Seed 42 is used where stochastic computation applies. Gaussian and Ridge are deterministic sufficient-statistic calculations. Ridge selects alpha from 0.1, 1 and 10 by validation macro F1; 10 was selected. SGD log loss selects validation loss with patience 3. Hinge SGD selects validation macro F1 with patience 3. Both allow 20 passes. XGBoost allows 300 rounds with validation-loss patience 20; all 300 were retained.

MLP and CNN allow 30 epochs, batch size 2,048 and validation-loss patience 5. Both completed 30 and selected epoch 27. The MLP has one dropout after its first hidden activation. LSTM and Bi-LSTM allow 15 epochs, batch size 512 and patience 3. LSTM completed 10 and selected 7; Bi-LSTM completed 14 and selected 11. Their sequence shape is (batch,39,1), with features ordered within each independent row.

KNN uses k=5, uniform voting and exact Euclidean brute-force search over 10,000 references. Allocation is proportional by class with largest-remainder rounding and sampling without replacement. Bagging averages probabilities from 30 depth-16 trees with minimum leaf size 5, each trained on 250,000 draws with replacement from the training pool. These sampling decisions limit direct equal-training-scope comparisons.

## Evaluation

Shared evaluation accumulates an 8 by 8 confusion matrix in batches of 65,536. Accuracy, macro precision, macro recall, macro F1, weighted F1 and Cohen's kappa are calculated from this matrix. Class support is the true-label row total. Test ROC-AUC is exact binary one-vs-rest AUC averaged over eight classes, with a support-weighted variant also saved. Ridge and hinge SGD provide decision scores; other models provide probabilities. No test-based hyperparameter selection is implemented.

Training entry points evaluate all three partitions after selecting the saved model. The public evaluate_models.py command consolidates these completed metrics. Published results are copied from the completed experiment and are never used as outputs for a fresh training run.

## Evidence limitations

Feature overlaps and conflicting labels were observed across partitions. No affected rows were removed. The benchmark therefore cannot be interpreted as a clean unseen-feature generalization estimate. One run per classifier provides no repeated-seed uncertainty. The original cleaned Kaggle version URL is missing. Source hashes identify the exact two files, and split recreation depends on the recorded DuckDB version.

The pilot environment records package versions. A separate environment lock for every full run was not retained. The audit also identified unresolved version-dependent XGBoost defaults and missing MLP/CNN optimizer-state provenance. The configuration JSON preserves these qualifications. Runtime comparisons are limited by missing CNN duration, partial Bagging timing and differing timer scopes.
