# DUX Confusion Detection Research Project

## 1. Project Objective

Investigate the detection of potential confusion signals using mouse and keyboard behavioural data from the DUX dataset.

The research focuses on extracting behavioural and temporal features from user-computer interactions and evaluating machine learning and deep learning approaches for identifying windows associated with manually annotated confusion labels.

The longer-term applied objective is to investigate how behavioural signals could support the development of an explainable and adaptive human-computer interaction and learning-support system.

**Important:** Model predictions represent potential confusion signals, not confirmed psychological states or diagnoses.

---

## 2. Project Folder Structure

- `01_Raw_Data`: Original datasets.
- `02_Processed_Data`: Processed datasets and extracted features.
- `03_Notebooks`: Research notebooks and experiments.
- `04_Models`: Saved experimental models.
- `05_Results`: Experimental results and evaluation outputs.
- `06_Reports`: HTML reports and visual reports.
- `07_Documentation`: Research documentation.
- `08_Emotion_Labels_Audit`: Emotion label analysis and audit.
- `08_Advanced_XGBoost_Research`: Advanced XGBoost experiments, evaluation outputs, visualisations, and final saved models.
- `09_Archive`: Older experiments and scripts.

### Important

Original files are preserved in the project root and raw-data directory.

The organisation process copies files; it does not delete the original datasets.

---

## 3. Raw Dataset and Data Quality Audit

An exact duplicate-record audit was conducted on the original DUX datasets.

- **v0:** 146,119 rows; no exact duplicate records detected.
- **v1:** 590,738 original rows; 5 exact duplicate records removed, leaving 590,733 rows.
- The five duplicate groups consisted of identical MouseMovement records.
- Four duplicate groups had `emotion_manual_Confusion = 0`.
- One duplicate group in Session 14 had `emotion_manual_Confusion = 33`.

Only exact duplicates across all columns were removed. The original raw files were preserved.

After deduplication, the combined dataset contained 736,852 rows, including 42,384 rows with a positive `emotion_manual_Confusion` value.

### 3.1 Confusion Label Distribution

After removing exact duplicates:

| Dataset | Sessions | Total Rows | Positive Confusion | Zero | Positive Rate |
|---|---:|---:|---:|---:|---:|
| v0 | 10 | 146,119 | 4,202 | 141,917 | 2.8757% |
| v1 | 36 | 590,733 | 38,182 | 552,551 | 6.4635% |
| **Total** | **46** | **736,852** | **42,384** | **694,468** | **5.7521%** |

**Important observation:** The positive Confusion rate differs between v0 and v1. This difference requires further investigation and should not be attributed to a specific cause without additional evidence.

### 3.2 Session Identification

Session numbers must be interpreted together with their dataset version.

For example, `v0__7` and `v1__7` are treated as separate session identifiers unless their identity is independently established.

### 3.3 Audit Status

- Raw datasets preserved.
- Exact duplicates identified and documented.
- Session-level Confusion audit generated.
- Window-level operational label assignment implemented for the experimental pipeline.
- Original annotation semantics and temporal aggregation protocol still require verification.

---

## 4. Behavioural Data Processing and Feature Engineering

The experimental pipeline combines the deduplicated v0 and v1 datasets.

The event-level data are converted into fixed-duration behavioural windows.

### 4.1 Window Construction

- Window duration: 5 seconds.
- Total behavioural windows: 7,957.
- Total sessions: 46.
- Dataset versions are retained in session identifiers.
- Multiple behavioural events are aggregated within each window.

### 4.2 Feature Engineering

The advanced experimental pipeline uses **77 behavioural features**.

The feature groups include:

- Mouse movement and movement speed.
- Mouse direction changes and movement variability.
- Mouse position statistics.
- Mouse pauses and activity patterns.
- Click and selection activity.
- Keyboard press and release activity.
- Keyboard timing and interval features.
- Temporal lag and rolling-window features.
- Behavioural activity gaps and interaction patterns.

Target-related and emotion-related columns are excluded from the model input features.

The purpose of feature engineering is to represent behavioural interaction patterns and their temporal changes without directly using the confusion target as an input.

---

## 5. Operational Confusion Target Definitions

Because the original meaning of all numeric values in `emotion_manual_Confusion` has not yet been independently confirmed, two operational target definitions were evaluated.

The maximum numeric manual confusion annotation within each five-second window was used to construct the experimental window-level target.

### Target A: Any Positive

A window is labelled positive when:

`raw_target_max > 0`

### Target B: Moderate or Higher (33)

A window is labelled positive when:

`raw_target_max >= 33`

### Target Distribution

| Target Definition | Total Windows | Positive Windows | Prevalence |
|---|---:|---:|---:|
| Any Positive | 7,957 | 570 | 7.164% |
| Moderate or Higher (33) | 7,957 | 568 | 7.138% |

The two definitions produce similar positive-window prevalence in this dataset.

These definitions are experimental operationalisations. They should not be interpreted as confirmed psychological intensity categories until the original annotation protocol is verified.

---

## 6. Advanced XGBoost Research Pipeline

An advanced XGBoost pipeline was developed to investigate confusion-signal detection using the 77 engineered behavioural features.

The pipeline incorporates:

- XGBoost classification.
- Optuna-based hyperparameter optimisation.
- Nested session-grouped cross-validation.
- Five outer evaluation folds.
- Three inner folds for hyperparameter optimisation and training-only threshold selection.
- Median imputation within the model pipeline.
- Class-imbalance-aware evaluation.
- Out-of-fold prediction generation.
- Threshold optimisation using inner training predictions.
- Final model refitting and model persistence.
- Evaluation visualisations and feature-importance analysis.
- SHAP-based explainability when the required library and analysis execute successfully.

### 6.1 Validation Strategy

`StratifiedGroupKFold` was used to separate sessions between training and validation folds.

The outer evaluation folds contain separate training and validation sessions. Hyperparameter optimisation is performed within the training portion of each outer fold.

The threshold used for each outer-fold F1 evaluation is selected using inner training predictions rather than the corresponding outer validation labels.

This approach aims to reduce session-level data leakage and provide a more rigorous estimate of generalisation to unseen sessions within the available dataset.

---

## 7. Advanced XGBoost Experimental Results

The pipeline completed successfully with a total runtime of approximately 49.77 minutes.

Both target definitions were evaluated using the same 77-feature representation and nested session-grouped evaluation strategy.

### 7.1 Target A: Any Positive

| Evaluation Metric | Result |
|---|---:|
| Total Windows | 7,957 |
| Positive Windows | 570 |
| Prevalence | 7.164% |
| Features | 77 |
| Nested OOF PR-AUC | 0.2300 |
| Nested OOF ROC-AUC | 0.8010 |
| OOF F1 | 0.3286 |
| OOF Precision | 0.2423 |
| OOF Recall | 0.5105 |
| OOF Balanced Accuracy | 0.6937 |
| OOF Brier Score | 0.0609 |
| Selected OOF F1 Threshold | 0.1174 |

### 7.2 Target B: Moderate or Higher (33)

| Evaluation Metric | Result |
|---|---:|
| Total Windows | 7,957 |
| Positive Windows | 568 |
| Prevalence | 7.138% |
| Features | 77 |
| Nested OOF PR-AUC | 0.2430 |
| Nested OOF ROC-AUC | 0.8194 |
| OOF F1 | 0.3495 |
| OOF Precision | 0.2807 |
| OOF Recall | 0.4630 |
| OOF Balanced Accuracy | 0.6859 |
| OOF Brier Score | 0.0594 |
| Selected OOF F1 Threshold | 0.1600 |

### 7.3 Comparison of Target Definitions

The Moderate or Higher (33) definition achieved higher nested OOF PR-AUC, ROC-AUC and F1 in this experiment.

The Any Positive definition achieved higher recall.

The observed differences are relatively modest and should be interpreted in the context of the similar prevalence of the two operational target definitions.

The results do not establish that one target definition is scientifically more valid than the other. That decision requires verification of the original annotation protocol.

### 7.4 Experimental Interpretation

The results indicate that behavioural features extracted from mouse and keyboard interactions contain potentially useful information for identifying windows associated with manual confusion annotations.

For the Moderate or Higher (33) definition, the model achieved:

- PR-AUC of 0.2430.
- ROC-AUC of 0.8194.
- F1-score of 0.3495.

The positive-window prevalence was approximately 7.14%, providing a PR-AUC baseline of approximately 0.0714.

The results therefore indicate ranking performance above the prevalence baseline, although precision, recall and session-level variability remain important limitations.

These findings should be treated as exploratory internal validation results rather than evidence of performance on an independent external population.

---

## 8. Saved Models and Research Outputs

The final XGBoost models were successfully saved.

### Output Directory

`08_Advanced_XGBoost_Research`

### Saved Model A

`any_positive/FINAL_XGBOOST_MODEL.joblib`

### Saved Model B

`moderate_or_higher_33/FINAL_XGBOOST_MODEL.joblib`

Each saved model package contains:

- The fitted preprocessing and XGBoost pipeline.
- The model feature-column list.
- The operational target definition.
- The selected threshold.
- The selected hyperparameters.
- The training session identifiers.
- The five-second window duration.

The output directory also contains evaluation metrics, fold-level parameter records, out-of-fold predictions and generated visualisations, subject to successful completion of the respective analysis steps.

---

## 9. Current Research Limitations

The following limitations remain:

1. The original annotation protocol and the meaning of the numeric confusion values require verification.
2. The two target definitions have similar positive prevalence, so their comparison does not establish a substantial change in label distribution.
3. The dataset contains 46 sessions, and generalisation to entirely new participants or external datasets has not yet been established.
4. Precision remains relatively low, meaning that a considerable proportion of positive predictions are false positives.
5. Session-level performance variability requires further investigation.
6. Feature importance and SHAP contributions describe model associations and do not establish causal relationships.
7. The final fitted models require inference-pipeline testing on new data, including confirmation of feature ordering, preprocessing and temporal feature availability.
8. A real-time or adaptive learning-support system has not yet been implemented or validated.

---

## 10. Next Research Development Stage

The next stage will investigate the development of an applied prototype provisionally named:

**DUX-Aware: Intelligent Human Interaction & Learning Support System**

The proposed system will explore the integration of behavioural analysis, confusion-signal prediction, explainable AI and adaptive learning support.

Planned development components include:

1. **Model Integration:** Integrate the saved XGBoost model and its complete preprocessing pipeline.
2. **Behavioural Data Processing:** Process incoming interaction events into compatible five-second feature windows.
3. **Prediction Interface:** Display potential confusion signals, prediction scores and decision thresholds.
4. **Explainable AI:** Present feature contributions and model explanations.
5. **Interactive Dashboard:** Develop a Streamlit-based research prototype.
6. **Adaptive Learning Support:** Explore optional educational assistance, such as simplified explanations, additional examples and learning hints.
7. **Prototype Validation:** Test the system with appropriate consent and evaluate its usefulness and limitations.

The prototype will initially be a research demonstration. Real-time monitoring and the effectiveness of adaptive interventions will require separate implementation and validation.

---

## 11. Current Project Status

- [x] Original dataset preservation.
- [x] Exact duplicate-record audit.
- [x] Session identification and separation.
- [x] Initial confusion-label distribution analysis.
- [x] Five-second window construction.
- [x] 77-feature behavioural representation.
- [x] Two operational confusion-target definitions.
- [x] Advanced XGBoost hyperparameter optimisation.
- [x] Nested session-grouped cross-validation.
- [x] Out-of-fold evaluation.
- [x] Final XGBoost model training and saving for both target definitions.
- [ ] Verify original confusion annotation semantics.
- [ ] Review all generated evaluation plots and explainability outputs.
- [ ] Conduct detailed session-level analysis.
- [ ] Test saved model inference on new compatible data.
- [ ] Develop the DUX-Aware Streamlit prototype.
- [ ] Evaluate adaptive learning-support interventions.
- [ ] Conduct further validation with appropriate participant consent.

**Current Stage:** Advanced experimental modelling completed; applied prototype development and further research validation are the next stages.
