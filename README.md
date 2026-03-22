# MSCS 634 - Lab 2: KNN and Radius Neighbors Classification

## Purpose

This lab explores the performance of **K-Nearest Neighbors (KNN)** and **Radius Neighbors (RNN)** classifiers using the **Wine Dataset** from scikit-learn. The Wine Dataset contains 178 samples across 3 wine classes with 13 chemical property features. The goal is to analyze how different parameter values (k for KNN, radius for RNN) affect classification accuracy and to compare the two models.

## Key Insights

### KNN Accuracy Trends
- KNN was tested with k values of **1, 5, 11, 15, and 21**.
- Lower k values (e.g., k=1) can overfit the training data by classifying based on just the nearest point, making the model sensitive to noise.
- Moderate k values tend to yield the best accuracy by balancing bias and variance.
- Very high k values may lead to underfitting as the decision boundary becomes overly smooth.

### RNN Accuracy Trends
- RNN was tested with radius values of **350, 400, 450, 500, 550, and 600**.
- RNN uses a fixed-radius neighborhood, meaning all training points within the given radius contribute to the prediction.
- Smaller radii can leave some test points with no neighbors, requiring outlier handling.
- Larger radii include more neighbors but may dilute class-specific signals, similar to large k in KNN.

### Model Comparison
- **KNN** generally provides more consistent results since it always considers exactly k neighbors.
- **RNN** is more sensitive to data density and feature scales — if data is not uniformly distributed, performance can vary significantly.
- KNN is preferred for general-purpose classification tasks; RNN is useful when domain knowledge suggests a meaningful distance threshold.

## Challenges and Decisions

1. **Feature Scaling:** The Wine Dataset features have vastly different scales (e.g., proline ranges up to ~1700 while hue ranges 0.5–1.7). StandardScaler was applied for KNN to ensure fair distance calculations. For RNN, unscaled data was used since the provided radius values (350–600) are designed for the original feature magnitudes.

2. **RNN Outlier Handling:** The `RadiusNeighborsClassifier` can fail when no training points fall within the radius of a test point. The `outlier_label='most_frequent'` parameter was used to assign the most frequent class to such outlier points.

3. **Stratified Splitting:** The dataset was split using stratified sampling to ensure proportional class representation in both training and testing sets.

## Implementation Screenshots

### Step 1: Load and Prepare the Dataset
![Dataset Overview](screenshots/01_dataset_overview.png)
![Summary Statistics](screenshots/02_summary_statistics.png)
![Train/Test Split](screenshots/03_train_test_split.png)

### Step 2: KNN Classification Results
![KNN Results](screenshots/04_knn_results.png)
![KNN Classification Report](screenshots/05_knn_classification_report.png)

### Step 3: RNN Classification Results
![RNN Results](screenshots/06_rnn_results.png)
![RNN Classification Report](screenshots/07_rnn_classification_report.png)

### Step 4: Visualizations and Comparison
![Accuracy Trends](screenshots/08_accuracy_trends.png)
![Model Comparison](screenshots/09_model_comparison.png)
![Final Summary](screenshots/10_final_summary.png)

## Files

- `MSCS_634_Lab_2.ipynb` — Jupyter Notebook with complete code, analysis, and visualizations
- `README.md` — This file
- `screenshots/` — Implementation screenshots for all steps

## How to Run

```bash
pip install numpy pandas matplotlib scikit-learn
jupyter notebook MSCS_634_Lab_2.ipynb
```
