import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
import argparse
import os

def split_data(categorical_path, numerical_path, output_dir):
    # Load data
    df_categorical = pd.read_csv(categorical_path)
    df_numerical = pd.read_csv(numerical_path)
    
    # Prepare features and target
    X_categorical = df_categorical.drop('Performance', axis=1)
    X_numerical = df_numerical
    y = df_categorical['Performance']
    
    # Combine features
    X = pd.concat([X_categorical, X_numerical], axis=1)
    
    # Split data
    X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=0.25, random_state=42, stratify=y_temp)
    
    # Save splits
    os.makedirs(output_dir, exist_ok=True)
    X_train.to_csv(f"{output_dir}/X_train.csv", index=False)
    X_val.to_csv(f"{output_dir}/X_val.csv", index=False)
    X_test.to_csv(f"{output_dir}/X_test.csv", index=False)
    y_train.to_csv(f"{output_dir}/y_train.csv", index=False)
    y_val.to_csv(f"{output_dir}/y_val.csv", index=False)
    y_test.to_csv(f"{output_dir}/y_test.csv", index=False)
    
    print(f"Data splits saved to: {output_dir}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--categorical", required=True)
    parser.add_argument("--numerical", required=True)
    parser.add_argument("--output_dir", required=True)
    args = parser.parse_args()
    
    split_data(args.categorical, args.numerical, args.output_dir)
