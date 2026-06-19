import pandas as pd
import numpy as np
from scipy import stats
import matplotlib.pyplot as plt
import seaborn as sns

def create_sample_data():
    np.random.seed(42)
    data = {
        'Age': [25, 30, 22, 28, 35, 27, 40, 19, 33, 29, 45, 24, 31, 26, 38, 21, 34, 29, 32, 27],
        'Salary': [50000, 60000, 45000, 55000, 70000, 48000, 80000, 35000, 65000, 52000, 90000, 42000, 58000, 47000, 75000, 38000, 62000, 51000, 67000, 49000],
        'Experience': [2, 5, 1, 4, 8, 3, 12, 0, 6, 4, 15, 2, 7, 3, 10, 1, 8, 4, 9, 3],
        'Education_Score': [7, 8, 6, 9, 7, 8, 9, 5, 8, 7, 9, 6, 8, 7, 8, 6, 9, 7, 8, 7],
        'City': ['Lahore', 'Karachi', 'Islamabad', 'Lahore', 'Karachi', 'Islamabad', 'Lahore', 'Karachi', 'Islamabad', 'Lahore', 'Karachi', 'Islamabad', 'Lahore', 'Karachi', 'Islamabad', 'Lahore', 'Karachi', 'Islamabad', 'Lahore', 'Karachi']
    }
    df = pd.DataFrame(data)
    
    df.loc[2, 'Age'] = np.nan
    df.loc[5, 'Salary'] = np.nan
    df.loc[7, 'Experience'] = np.nan
    df.loc[10, 'Education_Score'] = np.nan
    df.loc[14, 'Salary'] = np.nan
    df.loc[17, 'Age'] = np.nan
    
    df.loc[18, 'Salary'] = 250000
    df.loc[19, 'Salary'] = 280000
    
    return df

def handle_missing_values(df):
    print("\n" + "=" * 60)
    print("1. HANDLING MISSING VALUES".center(60))
    print("=" * 60)
    
    print("\nMissing Values Before:")
    print(df.isnull().sum())
    
    df['Age'] = df['Age'].fillna(df['Age'].mean())
    df['Salary'] = df['Salary'].fillna(df['Salary'].median())
    df['Experience'] = df['Experience'].fillna(df['Experience'].median())
    df['Education_Score'] = df['Education_Score'].fillna(df['Education_Score'].mean())
    
    print("\nMissing Values After:")
    print(df.isnull().sum())
    
    return df

def handle_outliers(df):
    print("\n" + "=" * 60)
    print("2. HANDLING OUTLIERS".center(60))
    print("=" * 60)
    
    Q1 = df['Salary'].quantile(0.25)
    Q3 = df['Salary'].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    
    print(f"\nIQR Method for Salary:")
    print(f"Q1: {Q1}, Q3: {Q3}, IQR: {IQR}")
    print(f"Lower Bound: {lower_bound}, Upper Bound: {upper_bound}")
    
    outliers = df[(df['Salary'] < lower_bound) | (df['Salary'] > upper_bound)]
    print(f"\nOutliers Found: {len(outliers)}")
    if len(outliers) > 0:
        print(outliers[['Salary']])
        df['Salary'] = np.where(df['Salary'] > upper_bound, upper_bound, df['Salary'])
        df['Salary'] = np.where(df['Salary'] < lower_bound, lower_bound, df['Salary'])
        print("\nOutliers capped using IQR method")
    
    return df

def engineer_features(df):
    print("\n" + "=" * 60)
    print("3. FEATURE ENGINEERING".center(60))
    print("=" * 60)
    
    df['Age_Salary_Ratio'] = df['Salary'] / df['Age']
    print("\n✅ Feature 1: Age_Salary_Ratio created")
    
    df['Experience_Per_Age'] = df['Experience'] / df['Age']
    print("✅ Feature 2: Experience_Per_Age created")
    
    df['Salary_Squared'] = df['Salary'] ** 2
    print("✅ Feature 3: Salary_Squared created")
    
    df['Education_Score_Normalized'] = df['Education_Score'] / 10
    print("✅ Feature 4: Education_Score_Normalized created")
    
    df['Experience_Education'] = df['Experience'] * df['Education_Score']
    print("✅ Feature 5: Experience_Education created")
    
    return df

def analysis_summary(df):
    print("\n" + "=" * 60)
    print("4. ANALYSIS SUMMARY".center(60))
    print("=" * 60)
    
    print("\nFinal Data Shape:", df.shape)
    print("\nFirst 5 Rows:")
    print(df.head())
    
    print("\nData Types:")
    print(df.dtypes)
    
    print("\nStatistical Summary:")
    print(df.describe())
    
    print("\nMissing Values Check:")
    print(df.isnull().sum())

def main():
    print("\n" + "=" * 60)
    print("ADVANCED EDA & FEATURE ENGINEERING".center(60))
    print("=" * 60)
    
    df = create_sample_data()
    
    print("\nOriginal Data Shape:", df.shape)
    
    df = handle_missing_values(df)
    df = handle_outliers(df)
    df = engineer_features(df)
    analysis_summary(df)
    
    df.to_csv('cleaned_data.csv', index=False)
    print("\n✅ Cleaned data saved as 'cleaned_data.csv'")
    
    print("\n" + "=" * 60)
    print("EDA & FEATURE ENGINEERING COMPLETE".center(60))
    print("=" * 60)

if __name__ == "__main__":
    main()