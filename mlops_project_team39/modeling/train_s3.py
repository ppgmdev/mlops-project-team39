"""
Training script with S3 integration
"""
import os
import mlflow
from ..config import MLFLOW_ARTIFACT_URI
from .train_rf import main as train_main

def main():
    # Set MLflow to use S3 for artifacts
    os.environ['MLFLOW_S3_ENDPOINT_URL'] = ''  # Use default AWS S3
    mlflow.set_tracking_uri("file:./mlruns")  # Local tracking, S3 artifacts
    
    # Configure artifact storage to S3
    experiment = mlflow.set_experiment("student_performance_s3")
    
    with mlflow.start_run():
        # Set artifact URI to S3
        mlflow.set_tag("artifact_location", MLFLOW_ARTIFACT_URI)
        
        # Run training
        train_main()

if __name__ == "__main__":
    main()
