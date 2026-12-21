## 🚀 DUX Research Pipeline – From Behaviour to AI

An end-to-end research workflow for detecting potential confusion signals from mouse and keyboard behavioural data.

### 🧠 The Research Journey

```text
┌──────────────────────────┐
│       DUX DATA           │
│    v0 + v1 Datasets      │
│     736,852 Records      │
└────────────┬─────────────┘
             ▼
┌──────────────────────────┐
│   DATA QUALITY AUDIT     │
│ Deduplication & Cleaning │
│     46 Sessions          │
└────────────┬─────────────┘
             ▼
┌──────────────────────────┐
│    BEHAVIOURAL WINDOWS   │
│       5-Second Windows   │
│       7,957 Windows      │
└────────────┬─────────────┘
             ▼
┌──────────────────────────┐
│    FEATURE ENGINEERING   │
│     77 Behavioural       │
│         Features         │
└────────────┬─────────────┘
             ▼
┌──────────────────────────┐
│     AI MODEL TRAINING    │
│       XGBoost            │
│ Random Forest / CatBoost │
│ ExtraTrees / CNN / GRU   │
└────────────┬─────────────┘
             ▼
┌──────────────────────────┐
│   MODEL EVALUATION       │
│ Nested Grouped CV        │
│ PR-AUC / ROC-AUC / F1    │
│ Explainable AI / SHAP    │
└──────────────────────────┘
```

### 📊 Key Research Results

| Metric | Any Positive | Moderate or Higher (33) |
|---|---:|---:|
| Windows | 7,957 | 7,957 |
| Positive Windows | 570 | 568 |
| Features | 77 | 77 |
| PR-AUC | 0.2300 | **0.2430** |
| ROC-AUC | 0.8010 | **0.8194** |
| F1-Score | 0.3286 | **0.3495** |
| Recall | **0.5105** | 0.4630 |

### ⚡ Advanced Research Architecture

The advanced XGBoost pipeline includes:

- Optuna-based hyperparameter optimisation.
- Nested session-grouped cross-validation.
- Five outer evaluation folds.
- Three inner folds.
- Session-aware validation to reduce data leakage.
- Training-only threshold selection.
- Out-of-fold predictions.
- SHAP-based model explainability.

### 🔬 Research Highlights

- 736,852 records analysed after duplicate removal.
- 46 sessions retained with version-aware identification.
- 7,957 behavioural windows constructed.
- 77 engineered behavioural features.
- Two operational confusion-target definitions evaluated.
- Multiple machine learning and deep learning models investigated.
- Advanced XGBoost experiments completed.

### 🌌 Future Vision – DUX-Aware

The next research stage explores **DUX-Aware: Intelligent Human Interaction & Learning Support System**.

The proposed direction includes:

1. Integrating the trained XGBoost pipeline.
2. Processing incoming behavioural events.
3. Detecting potential confusion signals.
4. Explaining predictions using Explainable AI.
5. Developing an interactive Streamlit dashboard.
6. Exploring adaptive learning support.

*Note: These are exploratory research findings. Model predictions indicate potential confusion-related signals, not confirmed psychological states or diagnoses.*

---

**Research Status:** Advanced experimental modelling completed. Applied prototype development and further validation are the next stages.
