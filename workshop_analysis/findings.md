# Rare-attack detection on the held-out test set

| model | attack_class | true_test_records | true_positives | false_positives | false_negatives | precision | recall | f1 | never_predicts_class |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Random_Forest | BRUTE FORCE | 2504 | 543 | 30 | 1961 | 0.9476 | 0.2169 | 0.3529 | False |
| Random_Forest | WEB ATTACK | 4143 | 611 | 82 | 3532 | 0.8817 | 0.1475 | 0.2527 | False |
| 1D-CNN | BRUTE FORCE | 2504 | 492 | 26 | 2012 | 0.9498 | 0.1965 | 0.3256 | False |
| 1D-CNN | WEB ATTACK | 4143 | 398 | 48 | 3745 | 0.8924 | 0.0961 | 0.1735 | False |
| XGBoost | BRUTE FORCE | 2504 | 587 | 68 | 1917 | 0.8962 | 0.2344 | 0.3716 | False |
| XGBoost | WEB ATTACK | 4143 | 526 | 130 | 3617 | 0.8018 | 0.1270 | 0.2192 | False |

## Overall context

| model | test_accuracy | macro_f1 |
| --- | --- | --- |
| Random_Forest | 0.8499 | 0.6985 |
| 1D-CNN | 0.8457 | 0.6751 |
| XGBoost | 0.8435 | 0.6859 |

Exact integer counts were recomputed from saved predictions aligned with test_y.npy, not inferred from rounded metrics. Decimal metrics are rounded only in this Markdown table. FP means any other true class predicted as the named attack, not only benign false alarms.

BRUTE FORCE: XGBoost catches the most: 587 of 2504. Compared with Random Forest, the difference is +44 true detections and +38 false positives.

WEB ATTACK: Random_Forest catches the most: 611 of 4143. Compared with Random Forest, the difference is +0 true detections and +0 false positives.

## Comparability

All three have 6,764,395 predictions. Score argmax agreement is recorded in verification.json; float32 rounding can create ties. Confusion matrices recomputed against the same test_y.npy match every saved test count. test_row_id.npy is exactly 0 through 6,764,394. The shared preparation/evaluator orders original test rows by file_row_number; RF disk aggregation, CNN recovery and XGBoost call that evaluator. Classes are BENIGN, BRUTE FORCE, DDOS, DOS, MIRAI, RECON, SPOOFING, WEB ATTACK. These checks support comparability within the saved experiment. Prediction files do not embed independent per-model row IDs; alignment is supported by source-code provenance and exact recomputation, not an independent per-model row-ID manifest.

## Threshold follow-up availability — no tuning performed

Shared labels: C:\Users\neesa\OneDrive\Desktop\class project_cinf528\benchmark\full_classification_run\data\validation_y.npy and C:\Users\neesa\OneDrive\Desktop\class project_cinf528\benchmark\full_classification_run\data\test_y.npy. Corresponding row identities: validation_row_id.npy and test_row_id.npy in the same data folder.

RF validation scores: C:\Users\neesa\OneDrive\Desktop\class project_cinf528\benchmark\full_classification_run\models\checkpoints\Random_Forest_trees\validation_mean.npy (shape 5,411,516 x 8); all argmax predictions and its recomputed validation matrix match. RF test scores: C:\Users\neesa\OneDrive\Desktop\class project_cinf528\benchmark\full_classification_run\results\Random_Forest\test_scores.npy. RF threshold follow-up is feasible from saved scores without retraining.

CNN test scores: C:\Users\neesa\OneDrive\Desktop\class project_cinf528\benchmark\full_classification_run\results\1D-CNN\test_scores.npy. XGBoost test scores: C:\Users\neesa\OneDrive\Desktop\class project_cinf528\benchmark\full_classification_run\results\XGBoost\test_scores.npy. Their validation_predictions.npy contain hard labels only; aligned validation per-class scores were not found in full_classification_run. The shared evaluator saves scores only for test. Therefore a three-model validation-based threshold study cannot proceed from the current saved outputs alone. It would require new validation inference from saved models (not done here), not necessarily retraining. Stopped after this comparison; no thresholds selected or tested.

## Interpretation for the workshop paper

The highest-accuracy model does not uniformly maximize rare-attack detection. XGBoost catches 587 Brute Force records versus Random Forest's 543: 44 additional true detections, with 68 versus 30 false positives (38 additional). Relative to 1D-CNN, XGBoost catches 95 more Brute Force records with 42 more false positives. Random Forest catches the most Web Attacks: 611, versus 526 for XGBoost and 398 for 1D-CNN. Relative to XGBoost, Random Forest catches 85 more Web Attacks with 48 fewer false positives; relative to 1D-CNN, it catches 213 more with 34 additional false positives. No model has zero predictions for either target class.

All three struggle: Brute Force recall is only 19.65–23.44%; Web Attack recall is only 9.61–14.75%. The results support a paper on the mismatch between overall accuracy and class-specific rare-attack detection, including the Brute Force detection/false-positive trade-off. They do not establish a universal trade-off: Random Forest is better than XGBoost on both Web Attack detection count and false-positive count. No statistical significance is claimed, and conclusions apply only to this held-out test set.

Score caveat: exactly one Random Forest test record has a saved float32-score argmax differing from its saved predicted label; the saved predicted class ties for the maximum score on that record. RF's disk evaluator originally accumulates scores in float64 before the shared evaluator saves float32 scores. This is consistent with a precision-induced tie, rather than evidence of broad misalignment. All counts in the tables use the authoritative saved predicted labels, which reproduce the saved confusion matrix exactly. CNN and XGBoost have zero score-argmax discrepancies. Threshold studies must document score precision and tie handling.

Only the new workshop_analysis directory was written. No model execution, inference, threshold tuning, partition changes, paper/notebook edits or separate DoS/DDoS audit files were used.
