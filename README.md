# Breast Cancer Classification Using Artificial Neural Networks and Taguchi Optimization
## Dashboard Demonstration

## Dashboard Demonstration

Watch the video below to discover the interactive dashboard
and its main features.

[▶ Watch the Dashboard Demo](demo/dashboard_demo.mp4)
## Project Overview

This project focuses on developing an Artificial Neural Network (ANN) model to classify breast tumors as **benign or malignant** using the Wisconsin Diagnostic Breast Cancer (WDBC) dataset.

The main objective is to improve classification performance and model robustness by combining Artificial Neural Networks with the **Taguchi Method** for hyperparameter optimization.

The project also integrates Grid Search, 10-Fold Cross-Validation, and Explainable Artificial Intelligence (XAI) techniques to evaluate and interpret the model's predictions.

## Objectives

- Explore and preprocess the WDBC dataset.
- Develop an ANN model for binary breast cancer classification.
- Optimize ANN hyperparameters using the Taguchi-inspired approach and Signal-to-Noise Ratio (SNR).
- Compare optimization results with Grid Search.
- Evaluate model performance using multiple classification metrics.
- Apply SHAP to explain model predictions.
- Develop an interactive dashboard using Streamlit.

## Dataset

**Wisconsin Diagnostic Breast Cancer (WDBC)**

- 569 observations.
- 30 numerical features.
- 2 target classes:
  - **Benign (B):** 0
  - **Malignant (M):** 1

The dataset contains measurements computed from digitized images of fine needle aspirate (FNA) samples of breast masses.

## Methodology

The project follows these main stages:

1. **Business Understanding:** Define the classification problem and project objectives.
2. **Data Understanding:** Explore the dataset, its features, distributions, and class balance.
3. **Data Preparation:** Handle preprocessing and feature scaling.
4. **Model Development:** Build an Artificial Neural Network for binary classification.
5. **Taguchi Optimization:** Evaluate configurations using Signal-to-Noise Ratio to identify robust hyperparameter settings.
6. **Grid Search:** Perform an additional hyperparameter search for comparison.
7. **Model Evaluation:** Assess performance using accuracy, precision, recall, F1-score, confusion matrix, and cross-validation.
8. **Explainable AI:** Use SHAP to identify the features that influence model predictions.

## Technologies Used

- Python
- NumPy and Pandas
- Scikit-learn
- TensorFlow / Keras
- PyTorch
- Matplotlib and Seaborn
- Plotly
- SHAP
- Streamlit
- Jupyter Notebook

## Project Structure

```text
Breast-Cancer-ANN-Taguchi/
│
├── IANN_STEPS.ipynb
│
├── app.py
│
├── artifacts/
│   ├── dataset_features.csv
│   ├── feature_stats.csv
│   ├── grid_metadata.json
│   ├── grid_model.keras
│   ├── grid_scaler.joblib
│   ├── taguchi_metadata.json
│   ├── taguchi_model.pt
│   ├── taguchi_scaler.joblib
│   ├── shap_background.csv
│   │
│   └── results/
│       ├── taguchi_all_runs.csv
│       ├── taguchi_snr_summary.csv
│       ├── 10_fold_cross_validation_results.csv
│       ├── final_test_metrics.csv
│       ├── grid_search_summary.csv
│       └── final_grid_test_metrics.csv
│
├── requirements.txt
│
└── README.md
```

*Note: The structure above represents the expected organization. File names may be adjusted according to the final repository.*

## Installation

### 1. Clone the repository

```bash
git clone <YOUR_REPOSITORY_URL>
cd Breast-Cancer-ANN-Taguchi
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate it:

**Windows**
```bash
venv\Scripts\activate
```

**Linux / macOS**
```bash
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

## Running the Project

### Jupyter Notebook

Launch Jupyter Notebook:

```bash
jupyter notebook
```

Open `IANN_STEPS.ipynb` and execute the notebook cells to reproduce the data preparation, model training, optimization, and evaluation experiments.

### Streamlit Dashboard

Run the interactive dashboard:

```bash
streamlit run app.py
```

The dashboard provides access to:

- Project overview and key results.
- Dataset exploration and visualization.
- Taguchi optimization analysis.
- Grid Search results.
- Model evaluation and comparison.
- SHAP-based explanations.
- Interactive tumor classification.

Make sure the required model files and result CSV files are available in the `artifacts/` directory before launching the dashboard.

## Evaluation

The models are evaluated using several complementary metrics:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix
- 10-Fold Cross-Validation
- Signal-to-Noise Ratio (SNR)

These metrics help assess both classification performance and model robustness.

## Explainable AI (XAI)

SHAP (SHapley Additive exPlanations) is used to interpret the ANN predictions.

It helps identify the most influential features and provides insights into how individual input characteristics contribute to the classification result.

## Academic Context

**Institution:** ESPRIT – École Supérieure Privée d'Ingénierie et de Technologies, Tunisia

**Academic Year:** 2026–2027

**Supervisor:** Dr. Sarra Zouari

**Project Team:**
- Boulima Zeyneb
- Emna Garbaa
- Norchene Nairi
- Mallah Chaima
- Mohamed Dhia Mechergui
- Bedoui Moataz
- Bahe Hamdi

## Reference Paper

Rahman, M. A., et al. (2021). *Artificial Neural Network with Taguchi Method for Robust Classification Model to Improve Classification Accuracy of Breast Cancer.*

[Read the reference paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC7924699/)

## Disclaimer

This project is developed for academic and research purposes. The proposed model is an experimental decision-support approach and is **not intended to replace professional medical diagnosis or clinical judgment**.

---

**Developed with Python, Artificial Intelligence, and Machine Learning.**