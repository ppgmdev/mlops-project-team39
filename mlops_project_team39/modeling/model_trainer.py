"""
Object-Oriented Model Training Implementation
"""
import pandas as pd
import mlflow
import mlflow.sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, OrdinalEncoder, PowerTransformer
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import GridSearchCV, RepeatedStratifiedKFold
from sklearn.metrics import make_scorer, f1_score, accuracy_score, precision_score, recall_score
from abc import ABC, abstractmethod
import joblib
import os


class BasePreprocessor(ABC):
    """Abstract base class for data preprocessing"""
    
    @abstractmethod
    def fit_transform(self, X):
        pass
    
    @abstractmethod
    def transform(self, X):
        pass


class StudentDataPreprocessor(BasePreprocessor):
    """Concrete preprocessor for student performance data"""
    
    def __init__(self, numerical_cols, nominal_cols, ordinal_cols):
        self.numerical_cols = numerical_cols
        self.nominal_cols = nominal_cols
        self.ordinal_cols = ordinal_cols
        self.pipeline = None
        self._build_pipeline()
    
    def _build_pipeline(self):
        """Build preprocessing pipeline"""
        time_pipe = Pipeline([
            ('imputer', SimpleImputer(strategy='median')),
            ('transformer', PowerTransformer(method='yeo-johnson')),
            ('scaler', StandardScaler())
        ])
        
        nominal_pipe = Pipeline([
            ('imputer', SimpleImputer(strategy='most_frequent')),
            ('encoder', OneHotEncoder(drop='first', handle_unknown='ignore'))
        ])
        
        ordinal_pipe = Pipeline([
            ('imputer', SimpleImputer(strategy='most_frequent')),
            ('encoder', OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1))
        ])
        
        self.pipeline = ColumnTransformer([
            ('numerical', time_pipe, self.numerical_cols),
            ('nominal', nominal_pipe, self.nominal_cols),
            ('ordinal', ordinal_pipe, self.ordinal_cols)
        ])
    
    def fit_transform(self, X):
        return self.pipeline.fit_transform(X)
    
    def transform(self, X):
        return self.pipeline.transform(X)


class BaseModelTrainer(ABC):
    """Abstract base class for model training"""
    
    @abstractmethod
    def train(self, X, y):
        pass
    
    @abstractmethod
    def predict(self, X):
        pass
    
    @abstractmethod
    def evaluate(self, X, y):
        pass


class RandomForestTrainer(BaseModelTrainer):
    """Random Forest model trainer with hyperparameter optimization"""
    
    def __init__(self, preprocessor, param_grid=None, cv_folds=5, cv_repeats=3, random_state=42):
        self.preprocessor = preprocessor
        self.param_grid = param_grid or self._default_param_grid()
        self.cv_folds = cv_folds
        self.cv_repeats = cv_repeats
        self.random_state = random_state
        self.model = None
        self.grid_search = None
        
    def _default_param_grid(self):
        """Default hyperparameter grid"""
        return {
            'model__n_estimators': [50, 100, 200],
            'model__max_depth': [None, 5, 10],
            'model__min_samples_split': [2, 5, 10],
            'model__max_features': ['sqrt', 'log2', None]
        }
    
    def _build_pipeline(self):
        """Build complete ML pipeline"""
        return Pipeline([
            ('preprocessing', self.preprocessor.pipeline),
            ('model', RandomForestClassifier(random_state=self.random_state))
        ])
    
    def train(self, X, y):
        """Train model with hyperparameter optimization"""
        pipeline = self._build_pipeline()
        
        # Cross-validation strategy
        cv_strategy = RepeatedStratifiedKFold(
            n_splits=self.cv_folds, 
            n_repeats=self.cv_repeats, 
            random_state=self.random_state
        )
        
        # Grid search
        self.grid_search = GridSearchCV(
            estimator=pipeline,
            param_grid=self.param_grid,
            scoring=make_scorer(f1_score, average='macro'),
            cv=cv_strategy,
            n_jobs=-1,
            verbose=1
        )
        
        self.grid_search.fit(X, y)
        self.model = self.grid_search.best_estimator_
        
        return self
    
    def predict(self, X):
        """Make predictions"""
        if self.model is None:
            raise ValueError("Model not trained yet. Call train() first.")
        return self.model.predict(X)
    
    def evaluate(self, X, y):
        """Evaluate model performance"""
        y_pred = self.predict(X)
        
        metrics = {
            'accuracy': accuracy_score(y, y_pred),
            'precision': precision_score(y, y_pred, average='macro', zero_division=0),
            'recall': recall_score(y, y_pred, average='macro', zero_division=0),
            'f1_macro': f1_score(y, y_pred, average='macro')
        }
        
        return metrics
    
    def save_model(self, filepath):
        """Save trained model"""
        if self.model is None:
            raise ValueError("Model not trained yet. Call train() first.")
        joblib.dump(self.model, filepath)
    
    def load_model(self, filepath):
        """Load trained model"""
        self.model = joblib.load(filepath)


class ExperimentTracker:
    """MLflow experiment tracking wrapper"""
    
    def __init__(self, experiment_name="student_performance"):
        self.experiment_name = experiment_name
        mlflow.set_experiment(experiment_name)
    
    def log_training_run(self, trainer, X_train, y_train, run_name=None):
        """Log complete training run to MLflow"""
        with mlflow.start_run(run_name=run_name):
            # Log parameters
            if trainer.grid_search:
                mlflow.log_params(trainer.grid_search.best_params_)
            
            # Log metrics
            metrics = trainer.evaluate(X_train, y_train)
            for metric_name, value in metrics.items():
                mlflow.log_metric(f"train_{metric_name}", value)
            
            # Log model
            mlflow.sklearn.log_model(trainer.model, "model")
            
            return mlflow.active_run().info.run_id


class MLPipeline:
    """Complete ML pipeline orchestrator"""
    
    def __init__(self, numerical_cols, nominal_cols, ordinal_cols):
        self.preprocessor = StudentDataPreprocessor(numerical_cols, nominal_cols, ordinal_cols)
        self.trainer = RandomForestTrainer(self.preprocessor)
        self.tracker = ExperimentTracker()
    
    def run_experiment(self, X_train, y_train, experiment_name="rf_experiment"):
        """Run complete ML experiment"""
        # Train model
        self.trainer.train(X_train, y_train)
        
        # Track experiment
        run_id = self.tracker.log_training_run(
            self.trainer, X_train, y_train, run_name=experiment_name
        )
        
        # Evaluate
        metrics = self.trainer.evaluate(X_train, y_train)
        
        return {
            'run_id': run_id,
            'metrics': metrics,
            'best_params': self.trainer.grid_search.best_params_
        }
