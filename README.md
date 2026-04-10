# Chronic Kidney Disease Prediction Using Unsupervised Learning

This project builds and serves a Chronic Kidney Disease (CKD) prediction system based on the UCI CKD dataset. It includes:

- a training pipeline in `model.py`
- a Streamlit dashboard in `app.py`
- saved model artifacts and reports inside `results/`

The implementation follows the idea of an unsupervised CKD framework using clustering and anomaly detection models, then maps those outputs to CKD and non-CKD labels for evaluation and prediction.

## Project Overview

The project is designed to:

- load and clean CKD patient data from CSV
- handle missing values and encode categorical variables
- standardize data for model training
- reduce input features through multi-method feature selection
- train multiple unsupervised models
- compare model performance against known CKD labels
- save trained artifacts for later reuse
- provide a web dashboard for single-patient and batch prediction

## Main Files

- `model.py`: training pipeline for preprocessing, feature selection, unsupervised learning, evaluation, and artifact export
- `app.py`: Streamlit application for loading saved models and running predictions
- `kidney_disease.csv`: CKD dataset used for training
- `results/`: exported model folders containing trained models, preprocessing objects, JSON metrics, and text reports

## Workflow

### 1. Data Loading and Cleaning

The training script:

- loads the CKD CSV dataset
- detects the target column automatically
- removes invalid or noisy target values
- normalizes labels into binary classes:
  - `1` = CKD
  - `0` = non-CKD
- removes the `id` column from training features
- replaces placeholder missing values such as `?`, blank strings, and malformed text

### 2. Data Preparation

The pipeline then:

- encodes categorical clinical fields using `LabelEncoder`
- converts all usable columns to numeric form
- imputes missing values using class-aware mean-based filling
- stores the imputer and scaler for reuse during inference

### 3. Feature Selection

The project combines multiple feature-selection strategies:

- Pearson correlation
- ANOVA F-test
- RFE
- Logistic Regression importance
- Random Forest importance
- SHAP importance when available

Features are combined using a vote-based approach. In the latest saved run in this repository, the final selected features were:

- `sg`
- `al`
- `su`
- `bgr`
- `bu`
- `sc`
- `sod`
- `hemo`
- `pcv`
- `rc`

### 4. Unsupervised Models

The following models are applied:

- K-Means clustering
- DBSCAN
- Isolation Forest
- Autoencoder with TensorFlow/Keras

Because these are unsupervised models, their raw cluster or anomaly outputs are mapped back to CKD and non-CKD labels using majority class matching against the dataset labels.

### 5. Evaluation and Saving

After training, the project:

- evaluates each method using accuracy against the known labels
- selects the best-performing method
- saves models and preprocessing artifacts
- exports a JSON summary and detailed text report

Each run creates a timestamped folder inside `results/`, for example:

```text
results/ckd_results_20260120_114840/
```

Typical exported files include:

- `kmeans_model.pkl`
- `dbscan_model.pkl`
- `isolation_forest_model.pkl`
- `autoencoder_model.h5`
- `preprocessing.pkl`
- `results.json`
- `detailed_report.txt`

## Latest Saved Results In This Repo

From the latest saved report currently present under `results/ckd_results_20260120_114840/`:

- Dataset size: 400 samples
- Number of clinical features: 24
- Selected features: 10
- Best model: `KMeans`

Recorded accuracies:

- K-Means: `96.50%`
- DBSCAN: `89.00%`
- Isolation Forest: `65.50%`
- Autoencoder: `62.50%`

These values come from the saved artifacts in this repository and may change if you retrain the models.

## Streamlit Dashboard Features

The web app in `app.py` loads the most recent trained folder from `results/` and provides:

- single-patient CKD prediction
- batch prediction from uploaded CSV
- model-by-model output comparison
- ensemble-style final prediction
- confidence display
- CKD stage estimation
- confusion matrix for batch files containing actual labels
- export of prediction results as CSV

## Expected Input Data

The application expects the 24 CKD features below for prediction:

```text
age, bp, sg, al, su, rbc, pc, pcc, ba, bgr,
bu, sc, sod, pot, hemo, pcv, wc, rc, htn,
dm, cad, appet, pe, ane
```

Optional columns:

- `id`: patient identifier
- `classification`: actual label such as `ckd` or `notckd` for evaluation in batch mode

Categorical values expected by the app include:

- `rbc`, `pc`: `normal`, `abnormal`
- `pcc`, `ba`: `notpresent`, `present`
- `htn`, `dm`, `cad`, `pe`, `ane`: `no`, `yes`
- `appet`: `good`, `poor`

## Installation

This repository does not currently include a `requirements.txt`, so install the core dependencies manually.

Recommended packages:

```bash
pip install numpy pandas scikit-learn streamlit plotly joblib
pip install tensorflow shap
```

Notes:

- `tensorflow` is optional for the autoencoder model
- `shap` is optional for SHAP-based feature selection
- if TensorFlow is unavailable, the app will still run, but autoencoder support is disabled

## How To Run

### Train the models

Run:

```bash
python model.py
```

This will:

- load `kidney_disease.csv`
- train the models
- evaluate them
- save artifacts into the `results/` directory

Important: `model.py` currently contains hard-coded Windows paths in its `__main__` block. If those paths do not match your machine, update them before running.

Recommended values for this repository are:

```python
dataset_path = r".\kidney_disease.csv"
output_dir = r".\results"
```

### Launch the dashboard

Run:

```bash
streamlit run app.py
```

Then open the local URL shown by Streamlit in your browser.

## Example Usage

### Single prediction

1. Start the Streamlit app.
2. Open the `Single Prediction` section.
3. Enter the patient clinical measurements.
4. Submit the form to view CKD risk, model agreement, and recommendations.

### Batch prediction

1. Prepare a CSV file with the required 24 features.
2. Optionally include `id` and `classification`.
3. Upload the file in the batch analysis section.
4. Run prediction and review the summary, confusion matrix, and downloadable output.

## Folder Structure

```text
ckd_ml/
|-- app.py
|-- model.py
|-- kidney_disease.csv
|-- README.md
|-- results/
|   `-- ckd_results_*/
`-- venv/
```

## Important Notes

- This is a machine learning support tool, not a medical diagnosis system.
- Predictions should always be reviewed by a qualified healthcare professional.
- Model quality depends on the dataset, preprocessing choices, and saved artifacts.
- The repository currently includes a local `venv/` folder, which is usually not committed in production projects.

## Future Improvements

- add a `requirements.txt` or `pyproject.toml`
- remove hard-coded local file paths from `model.py`
- add reproducible training configuration
- add tests for preprocessing and inference
- store model metadata more consistently
- improve clinical validation and calibration

## Disclaimer

This project is for academic, research, and demonstration purposes only. It should not be used as a substitute for medical judgment, diagnosis, or treatment planning.
