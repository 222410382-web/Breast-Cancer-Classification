# Breast Cancer Classification — CS465 Machine Learning Project

A reproducible benchmarking study for binary breast cancer classification using classical machine learning models on the Wisconsin Diagnostic Breast Cancer (WDBC) dataset.

**Course:** CS465 Machine Learning | Section 1190  
**Instructor:** Dr. Sahar Zishan  
**Students:** Asayil Al Luhib (222410382) · Fajer Alkhamash (221410091)  
**Institution:** Prince Sultan University , Al-Riyadh Saudi Arabia

---

## Problem Statement

Given 30 numerical features extracted from fine needle aspirate (FNA) images of breast masses, classify each tumor as **malignant** or **benign**. The pipeline emphasizes reproducibility, consistent evaluation, and clinical interpretability (minimizing false negatives).


---

## Dataset

| Attribute | Value |
|---|---|
| Name | Wisconsin Diagnostic Breast Cancer (WDBC) |
| Source | Kaggle — [uciml/breast-cancer-wisconsin-data](https://www.kaggle.com/datasets/uciml/breast-cancer-wisconsin-data) |
| Original Source | UCI Machine Learning Repository (ID: 17) |
| Instances | 569 |
| Features | 30 real-valued (mean, SE, worst for 10 nuclear properties) |
| Target | Binary: Malignant (1) / Benign (0) |
| Missing Values | None |
| Class Distribution | 357 Benign (62.7%) · 212 Malignant (37.3%) |

---

## Models

| Model | Purpose |
|---|---|
| Majority-Class Baseline | Naive floor reference |
| Logistic Regression | Linear baseline, interpretable coefficients |
| SVM with RBF Kernel | Margin-based, widely used in literature |
| Random Forest | Ensemble, provides feature importance |

---

## Results

### 10-Fold Cross-Validation (Training Set)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Majority-Class Baseline | 0.626 | 0.000 | 0.000 | 0.000 | 0.500 |
| Logistic Regression | 0.976 | 0.978 | 0.959 | 0.967 | 0.995 |
| SVM (RBF) | 0.971 | 0.978 | 0.947 | 0.960 | 0.994 |
| Random Forest | 0.963 | 0.964 | 0.935 | 0.948 | 0.990 |

### Test Set (Held-Out 20%)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Majority-Class Baseline | 0.632 | 0.000 | 0.000 | 0.000 | 0.500 |
| Logistic Regression | 0.965 | 0.975 | 0.929 | 0.951 | 0.996 |
| SVM (RBF) | 0.974 | 1.000 | 0.929 | 0.963 | 0.995 |
| Random Forest | 0.974 | 1.000 | 0.929 | 0.963 | 0.993 |
| **SVM (RBF) Tuned** | **0.982** | **1.000** | **0.952** | **0.976** | **0.996** |
| RF Tuned | 0.974 | 1.000 | 0.929 | 0.963 | 0.993 |

Best model: **Tuned SVM** — C=10, gamma=0.01

---

## Repository Structure

```
├── CS465_ML_Pipeline.ipynb   # Full ML pipeline notebook
├── outputs/
│   ├── fig_class_distribution.png
│   ├── fig_boxplots_mean_features.png
│   ├── fig_correlation_heatmap.png
│   ├── fig_feature_correlation_with_target.png
│   ├── fig_histograms_top_features.png
│   ├── fig_model_comparison.png
│   ├── fig_confusion_matrices.png
│   ├── fig_roc_curves.png
│   ├── fig_feature_importance_rf.png
│   ├── fig_lr_coefficients.png
│   └── results_table.csv
└── README.md
```

---

## How to Run

The notebook is designed to run on **Google Colab** with no manual file downloads.

1. Open `CS465_ML_Pipeline.ipynb` in Google Colab
2. Run all cells from top to bottom
3. The dataset is downloaded automatically from Kaggle:

```python
import kagglehub
path = kagglehub.dataset_download("uciml/breast-cancer-wisconsin-data")
```

4. All figures and results are saved to the `outputs/` folder
5. The last cell downloads everything as `CS465_outputs.zip`

---

## Pipeline Overview

```
Dataset (Kaggle)
      |
      v
Preprocessing
  - Drop ID column
  - Encode labels (B=0, M=1)
  - Stratified 80/20 split
  - StandardScaler (fit on train only)
      |
      v
EDA
  - Class distribution
  - Box plots per class
  - Correlation heatmap
  - Feature-target correlations
  - Histograms of top features
      |
      v
Model Training
  - Majority-Class Baseline
  - Logistic Regression
  - SVM (RBF kernel)
  - Random Forest
      |
      v
Evaluation
  - Stratified 10-fold CV
  - Held-out test set (20%)
  - Metrics: Accuracy, Precision, Recall, F1, ROC-AUC
      |
      v
Hyperparameter Tuning
  - GridSearchCV for SVM and Random Forest
      |
      v
Analysis
  - ROC curves
  - Confusion matrices
  - Feature importance (RF)
  - LR coefficients
  - False negative analysis
```

---

## Evaluation Protocol

| Setting | Value |
|---|---|
| Train/Test Split | 80% / 20%, stratified |
| Cross-Validation | Stratified 10-fold |
| Tuning Strategy | GridSearchCV with CV ROC-AUC |
| Random Seed | 42 (fixed across all components) |
| Scaler | StandardScaler (fitted on training set only) |

---

## Key Findings

- All learned models substantially outperform the majority-class baseline
- Logistic Regression achieves 97.6% CV accuracy, consistent with the dataset's known linear separability
- Tuned SVM achieves the best test accuracy (98.25%) and recall (95.24%)
- All three learned models miss 3 out of 42 malignant cases (7.1% false negative rate)
- Top discriminative features: `area_worst`, `concave_points_worst`, `radius_worst`

---

## Dependencies

All dependencies are available by default in Google Colab. To run locally:

```
pip install kagglehub scikit-learn pandas numpy matplotlib seaborn
```

| Package | Version Tested |
|---|---|
| Python | 3.10+ |
| scikit-learn | 1.3+ |
| pandas | 2.0+ |
| numpy | 1.24+ |
| matplotlib | 3.7+ |
| seaborn | 0.12+ |
| kagglehub | latest |

---

## References

1. M. S. A. Reshan et al., "Enhancing breast cancer detection and classification using advanced multi-model features and ensemble machine learning techniques," *Life*, vol. 13, no. 10, 2023.
2. E. Strelcenia and S. Prakoonwit, "Effective feature engineering and classification of breast cancer diagnosis: A comparative study," *BioMedInformatics*, vol. 3, no. 3, 2023.
3. W. H. Wolberg, W. N. Street, and O. L. Mangasarian, "Breast cancer Wisconsin (diagnostic) dataset," UCI ML Repository, 1995.
4. A. Bilal et al., "Breast cancer diagnosis using SVM optimized by quantum inspired grey wolf optimization," *Scientific Reports*, vol. 14, 2024.
5. A. T. Garba and H. S. Hamza, "Interpretable machine learning approach for breast cancer classification," *Human-Centric Intelligent Systems*, vol. 5, 2025.
