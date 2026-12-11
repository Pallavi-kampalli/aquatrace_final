# AQUATRACE Model & Baseline Comparison (Synthetic Prototype)

> All comparisons below reflect **100% SYNTHETIC** benchmark evaluations on the untouched chronological test window (`2025-11-01` to `2025-12-31`).

## 1. Model A — Isolation Forest vs. Median/MAD Baseline
- **Isolation Forest:** ROC-AUC=`0.9421`, PR-AUC=`0.8218`, F1=`0.6982`, FPR=`0.0333`.
- **Median/MAD Baseline:** ROC-AUC=`0.9454`, PR-AUC=`0.7716`, F1=`0.6296`, FPR=`0.0497`.
- **Takeaway:** Per-well Median/MAD normalization removes static inter-well scale differences; Isolation Forest captures multi-feature joint deviations (e.g., rapid drawdown coupled with duration/current) better than an isotropic L2 MAD score.

## 2. Model B — HistGradientBoosting vs. RandomForest vs. Baselines & Auth-Status Ablation
- **Dummy Majority:** Accuracy=`0.3586`, Macro-F1=`0.0660`.
- **Logistic Regression:** Accuracy=`0.6552`, Macro-F1=`0.6646`.
- **RandomForestClassifier:** Accuracy=`0.7448`, Macro-F1=`0.7318`.
- **Calibrated HistGradientBoosting (Primary, No Auth Status):** Accuracy=`0.8034`, Macro-F1=`0.7994`.
- **Authorization Status Ablation:** Adding `extraction_authorization_status` shifts Macro-F1 from `0.7994` to `0.8904`. Because unverified/unauthorized extraction does not declare itself in real telemetry, the primary saved model excludes `extraction_authorization_status`.

## 3. Model C — Quantile GBR vs. RandomForest vs. Physics Exponential Baseline
- **Physics Exponential Baseline:** MAE=`25.293 min`, RMSE=`40.558 min`, R2=`0.7677`.
- **RandomForestRegressor:** MAE=`26.886 min`, RMSE=`40.143 min`, R2=`0.7725`.
- **GBR Quantile Median (q50):** MAE=`25.158 min`, RMSE=`39.861 min`, R2=`0.7756`.
- **Takeaway:** GBR Quantile regression additionally supplies calibrated `[q10, q90]` uncertainty intervals alongside competitive median point accuracy.

## 4. Model D — Statistical Trend/Peer Analyzer vs. GradientBoostingClassifier
- **Statistical Analyzer (Theil-Sen + Mann-Kendall + LOO Peers + Rainfall):** Accuracy=`0.8921`, Macro-F1=`0.4444`.
- **GradientBoostingClassifier Comparison:** Accuracy=`0.8751`, Macro-F1=`0.4616`.
- **Takeaway:** The non-parametric statistical analyzer enforces explicit data-sufficiency rules and peer-comparison interpretability without relying on synthetic label memorization.