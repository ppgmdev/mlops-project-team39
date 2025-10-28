"""
OOP-based training script
"""
import pandas as pd
import argparse
from .model_trainer import MLPipeline

def main():
    parser = argparse.ArgumentParser(description='Train model using OOP approach')
    parser.add_argument('--X_train', required=True, help='Path to training features')
    parser.add_argument('--y_train', required=True, help='Path to training targets')
    parser.add_argument('--output_dir', required=True, help='Output directory')
    
    args = parser.parse_args()
    
    # Load data
    X_train = pd.read_csv(args.X_train)
    y_train = pd.read_csv(args.y_train)['Performance']
    
    # Define column types
    numerical_cols = ["time", "mixed_type_col"]
    nominal_cols = ["Gender", "Caste", "coaching", "Class_ten_education", 
                   "twelve_education", "medium", "Father_occupation", "Mother_occupation"]
    ordinal_cols = ["Class_ X_Percentage", "Class_XII_Percentage"]
    
    # Create and run ML pipeline
    pipeline = MLPipeline(numerical_cols, nominal_cols, ordinal_cols)
    results = pipeline.run_experiment(X_train, y_train, "oop_rf_experiment")
    
    print(f"Experiment completed!")
    print(f"Run ID: {results['run_id']}")
    print(f"Metrics: {results['metrics']}")
    print(f"Best params: {results['best_params']}")

if __name__ == "__main__":
    main()
