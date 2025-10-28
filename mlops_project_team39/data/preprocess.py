import pandas as pd
import numpy as np
import os
import argparse

def preprocess(input_path, output_numerical, output_categorical):
    # Load dataset
    df = pd.read_csv(input_path)
    # Remove rows where target is NaN
    df = df[df['Performance'].notna()]

    # Clean target variable - remove spaces and standardize case
    df['Performance'] = df['Performance'].str.strip().str.title()
    
    # Map inconsistent values to standard ones
    performance_mapping = {
        'Vg': 'Very Good',
        'Good': 'Good', 
        'Average': 'Average',
        'Excellent': 'Excellent'
    }
    df['Performance'] = df['Performance'].map(performance_mapping).fillna(df['Performance'])

    # Define columns
    categorical_cols = ["Performance", "Gender", "Caste", "coaching", "Class_ten_education", "twelve_education", "medium", "Class_ X_Percentage", "Class_XII_Percentage", "Father_occupation", "Mother_occupation"]
    numerical_cols = ["time", "mixed_type_col"]

    # Split
    df_categorical = df[categorical_cols].copy()
    df_numerical = df[numerical_cols].copy()

    # Clean categorical: lowercase, strip, nan
    for col in df_categorical.columns:
        if col != "Performance":
            df_categorical[col] = df_categorical[col].astype(str).str.lower().str.strip()
            df_categorical[col] = df_categorical[col].replace('nan', np.nan)

    # Clean numerical
    # Handle mixed_type_col
    df_numerical['mixed_type_col'] = df_numerical['mixed_type_col'].replace(['unknown', 'bad'], np.nan)
    df_numerical['mixed_type_col'] = pd.to_numeric(df_numerical['mixed_type_col'], errors='coerce')
    
    # Map 'time' to numbers
    time_map = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7}
    df_numerical['time'] = df_numerical['time'].astype(str).str.lower().str.strip().map(time_map)
    df_numerical['time'] = pd.to_numeric(df_numerical['time'], errors='coerce')
    
    # Outlier removal for 'time' (IQR method)
    q1 = df_numerical['time'].quantile(0.25)
    q3 = df_numerical['time'].quantile(0.75)
    iqr = q3 - q1
    lower_bound = q1 - 1.5 * iqr
    upper_bound = q3 + 1.5 * iqr
    df_numerical['time'] = df_numerical['time'].where(
        (df_numerical['time'] >= lower_bound) & (df_numerical['time'] <= upper_bound)
    )

    # Save
    os.makedirs(os.path.dirname(output_numerical), exist_ok=True)
    os.makedirs(os.path.dirname(output_categorical), exist_ok=True)
    
    df_numerical.to_csv(output_numerical, index=False)
    df_categorical.to_csv(output_categorical, index=False)
    
    print(f"Numerical data saved to: {output_numerical}")
    print(f"Categorical data saved to: {output_categorical}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output_numerical", required=True)
    parser.add_argument("--output_categorical", required=True)
    args = parser.parse_args()
    
    preprocess(args.input, args.output_numerical, args.output_categorical)
