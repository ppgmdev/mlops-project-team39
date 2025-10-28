import pandas as pd
import mlflow
import mlflow.sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, OrdinalEncoder, PowerTransformer
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import GridSearchCV, RepeatedStratifiedKFold
from sklearn.metrics import make_scorer, f1_score, accuracy_score, precision_score, recall_score, confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns
import os

def build_pipeline(numerical_cols, nominal_cols, ordinal_cols):
    time_pipe = Pipeline([
        ('imputer_mediana', SimpleImputer(strategy='median')),
        ('yeo_johnson', PowerTransformer(method='yeo-johnson')),
        ('scaler', StandardScaler())
    ])
    mixed_type_col_pipe = Pipeline([
        ('scaler', StandardScaler())
    ])
    numericas_pipe = ColumnTransformer([
        ('time', time_pipe, ['time']),
        ('mixed_type_col_pipe', mixed_type_col_pipe, ['mixed_type_col'])
    ])
    nominales_pipe = Pipeline([
        ('imputer_moda', SimpleImputer(strategy='most_frequent')),
        ('OneHotE_nom', OneHotEncoder(handle_unknown='ignore'))
    ])
    ordinales_pipe = Pipeline([
        ('imputer_moda', SimpleImputer(strategy='most_frequent')),
        ('ordinal_encoder', OrdinalEncoder())
    ])
    columnasTransformer = ColumnTransformer([
        ('numericas', numericas_pipe, numerical_cols),
        ('nominales', nominales_pipe, nominal_cols),
        ('ordinales', ordinales_pipe, ordinal_cols)
    ])
    full_pipeline = Pipeline([
        ('columnasTransformer', columnasTransformer),
        ('knn_imputer', KNNImputer(n_neighbors=5))
    ])
    return full_pipeline

def train_rf(X_train_path, y_train_path, output_dir):
    X_train = pd.read_csv(X_train_path)
    y_train = pd.read_csv(y_train_path).squeeze()
    
    numerical_cols = ["time", "mixed_type_col"]
    nominal_cols = ["Gender", "Caste", "coaching", "Class_ten_education", "twelve_education", "medium", "Father_occupation", "Mother_occupation"]
    ordinal_cols = ["Class_ X_Percentage", "Class_XII_Percentage"]
    
    pipeline = Pipeline([
        ('preprocessing', build_pipeline(numerical_cols, nominal_cols, ordinal_cols)),
        ('model', RandomForestClassifier(random_state=42))
    ])
    
    param_grid = {
        'model__n_estimators': [50, 100, 200],
        'model__max_depth': [None, 5, 10],
        'model__min_samples_split': [2, 5, 10],
        'model__max_features': ['sqrt', 'log2', None]
    }
    
    rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=42)
    
    grid_search = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        scoring='accuracy',  # Use accuracy for multi-class
        cv=rskf,
        n_jobs=-1,
        verbose=2
    )
    
    grid_search.fit(X_train, y_train)
    
    os.makedirs(output_dir, exist_ok=True)
    results = pd.DataFrame(grid_search.cv_results_)
    results.to_csv(os.path.join(output_dir, "rf_cv_results.csv"), index=False)

    # Additional metrics
    y_pred = grid_search.best_estimator_.predict(X_train)
    acc = accuracy_score(y_train, y_pred)
    prec = precision_score(y_train, y_pred, average='macro', zero_division=0)
    rec = recall_score(y_train, y_pred, average='macro', zero_division=0)
    f1 = f1_score(y_train, y_pred, average='macro')
    cm = confusion_matrix(y_train, y_pred)
    report = classification_report(y_train, y_pred, output_dict=True)

    # Save confusion matrix plot
    plt.figure(figsize=(8,6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title('Confusion Matrix (Train)')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    cm_path = os.path.join(output_dir, "rf_confusion_matrix.png")
    plt.savefig(cm_path)
    plt.close()

    # MLflow logging
    mlflow.set_tracking_uri("file:mlruns")
    mlflow.set_experiment("Default")
    with mlflow.start_run(run_name="RandomForest") as run:
        mlflow.log_artifact(X_train_path, artifact_path="dataset")
        mlflow.log_artifact(y_train_path, artifact_path="dataset")
        mlflow.log_params(grid_search.best_params_)
        mlflow.log_metric("best_f1_macro", grid_search.best_score_)
        mlflow.log_metric("train_accuracy", acc)
        mlflow.log_metric("train_precision", prec)
        mlflow.log_metric("train_recall", rec)
        mlflow.log_metric("train_f1_macro", f1)
        
        for label, metrics in report.items():
            if isinstance(metrics, dict):
                for m, v in metrics.items():
                    mlflow.log_metric(f"train_{label}_{m}", v)
        
        mlflow.sklearn.log_model(grid_search.best_estimator_, "RandomForest_model")
        mlflow.log_artifact(os.path.join(output_dir, "rf_cv_results.csv"))
        mlflow.log_artifact(cm_path)
        mlflow.set_tag("model_type", "RandomForest")
        mlflow.set_tag("data_version", "v1")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--X_train", type=str, required=True)
    parser.add_argument("--y_train", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    args = parser.parse_args()
    train_rf(args.X_train, args.y_train, args.output_dir)
