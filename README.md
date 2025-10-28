# MLOps Project Team 39

<a target="_blank" href="https://cookiecutter-data-science.drivendata.org/">
    <img src="https://img.shields.io/badge/CCDS-Project%20template-328F97?logo=cookiecutter" />
</a>

Complete MLOps pipeline for student performance prediction using Random Forest classification with DVC, MLflow, and S3 integration.

## 🚀 Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Run the complete pipeline
dvc repro

# View MLflow experiments
mlflow ui
```

## 📊 Project Results

- **Model**: Random Forest Classifier
- **Training Accuracy**: 62.78%
- **F1-Macro Score**: 59.24%
- **Best CV F1-Macro**: 53.60%
- **Data**: Student performance dataset with 4 classes (Average, Excellent, Good, Very Good)

## 🛠 MLOps Infrastructure

### Data Version Control (DVC)
- **Remote Storage**: S3 bucket `mlops-team39-2025`
- **Pipeline Stages**: preprocess → split_data → train_rf
- **Data Versioning**: All datasets and models tracked

### Experiment Tracking (MLflow)
- **Metrics**: Accuracy, Precision, Recall, F1-scores per class
- **Parameters**: Hyperparameter grid search results
- **Artifacts**: Models, confusion matrices, CV results

### Pipeline Automation
- **Hyperparameter Tuning**: GridSearchCV with 3x3x3x3 parameter combinations
- **Cross-Validation**: 5-fold CV with accuracy scoring
- **OOP Architecture**: Abstract base classes for extensibility

## 🔄 DVC Pipeline

The project uses a 3-stage DVC pipeline:

```yaml
stages:
  preprocess:
    cmd: python -m mlops_project_team39.features
    deps: [data/raw/student_data.csv]
    outs: [data/interim/preprocessed_data.csv]
    
  split_data:
    cmd: python -m mlops_project_team39.dataset
    deps: [data/interim/preprocessed_data.csv]
    outs: [data/processed/X_train.csv, data/processed/X_test.csv, 
           data/processed/y_train.csv, data/processed/y_test.csv]
    
  train_rf:
    cmd: python -m mlops_project_team39.modeling.train
    deps: [data/processed/X_train.csv, data/processed/y_train.csv]
    outs: [data/processed/rf/]
```

## 🔄 Reproducibility Status

**✅ Fully Reproducible:**
- Model training (random_state=42 in RandomForest)
- Cross-validation (random_state=42 in RepeatedStratifiedKFold)  
- Train/test splits (random_state=42 with stratification)
- DVC pipeline execution order
- **Package versions pinned in requirements.txt**

Results are guaranteed to be identical across all environments.

### Pipeline Commands
```bash
# Run specific stage
dvc repro preprocess
dvc repro split_data  
dvc repro train_rf

# Run entire pipeline
dvc repro

# Push to remote storage
dvc push

# Pull from remote storage
dvc pull
```

## 🧪 Model Training & Evaluation

### Hyperparameter Grid Search
- **max_depth**: [None, 5, 10]
- **max_features**: ['sqrt', 'log2', None]  
- **min_samples_split**: [2, 5, 10]
- **n_estimators**: [50, 100, 200]

### Data Quality Fixes Applied
- Standardized target variable case (e.g., 'Vg' → 'Very Good')
- Removed extra spaces from categorical values
- Fixed cross-validation scoring for multi-class classification

### Generated Artifacts
- `data/processed/rf/rf_confusion_matrix.png` - Model performance visualization
- `data/processed/rf/rf_cv_results.csv` - Cross-validation detailed results
- MLflow experiments with comprehensive metrics logging

## 📁 Key Files

- `mlops_project_team39/features.py` - Data preprocessing with OOP design
- `mlops_project_team39/dataset.py` - Train/test splitting
- `mlops_project_team39/modeling/train.py` - Model training with hyperparameter tuning
- `dvc.yaml` - Pipeline definition
- `config.py` - S3 and MLflow configuration

## Project Organization

```
├── LICENSE            <- Open-source license if one is chosen
├── Makefile           <- Makefile with convenience commands like `make data` or `make train`
├── README.md          <- The top-level README for developers using this project.
├── data
│   ├── external       <- Data from third party sources.
│   ├── interim        <- Intermediate data that has been transformed.
│   ├── processed      <- The final, canonical data sets for modeling.
│   └── raw            <- The original, immutable data dump.
│
├── docs               <- A default mkdocs project; see www.mkdocs.org for details
│
├── models             <- Trained and serialized models, model predictions, or model summaries
│
├── notebooks          <- Jupyter notebooks. Naming convention is a number (for ordering),
│                         the creator's initials, and a short `-` delimited description, e.g.
│                         `1.0-jqp-initial-data-exploration`.
│
├── pyproject.toml     <- Project configuration file with package metadata for 
│                         mlops_project_team39 and configuration for tools like black
│
├── references         <- Data dictionaries, manuals, and all other explanatory materials.
│
├── reports            <- Generated analysis as HTML, PDF, LaTeX, etc.
│   └── figures        <- Generated graphics and figures to be used in reporting
│
├── requirements.txt   <- The requirements file for reproducing the analysis environment, e.g.
│                         generated with `pip freeze > requirements.txt`
│
├── setup.cfg          <- Configuration file for flake8
│
└── mlops_project_team39   <- Source code for use in this project.
    │
    ├── __init__.py             <- Makes mlops_project_team39 a Python module
    │
    ├── config.py               <- Store useful variables and configuration
    │
    ├── dataset.py              <- Scripts to download or generate data
    │
    ├── features.py             <- Code to create features for modeling
    │
    ├── modeling                
    │   ├── __init__.py 
    │   ├── predict.py          <- Code to run model inference with trained models          
    │   └── train.py            <- Code to train models
    │
    └── plots.py                <- Code to create visualizations
```

--------

