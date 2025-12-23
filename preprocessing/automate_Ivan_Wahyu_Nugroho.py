import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from typing import Tuple, Dict


def remove_outliers(df: pd.DataFrame, columns: list) -> pd.DataFrame:
    """
    Remove outliers from specified numerical columns using IQR method.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Input DataFrame
    columns : list
        List of numerical column names to check for outliers
    
    Returns:
    --------
    pd.DataFrame
        DataFrame with outliers removed
    """
    df_clean = df.copy()
    mask = pd.Series([True] * len(df_clean), index=df_clean.index)
    
    for col in columns:
        q25 = df_clean[col].quantile(0.25)
        q75 = df_clean[col].quantile(0.75)
        IQR = q75 - q25
        
        lower_bound = q25 - 1.5 * IQR
        upper_bound = q75 + 1.5 * IQR
        
        mask &= (df_clean[col] >= lower_bound) & (df_clean[col] <= upper_bound)
    
    return df_clean[mask]


def automatic_preprocessing(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, LabelEncoder], Dict[str, StandardScaler]]:
    df = df.copy()
    
    # 1. Drop unnecessary columns
    columns_to_drop = ['Patient_ID', 'Year']
    df = df.drop(columns=[col for col in columns_to_drop if col in df.columns])
    
    # 2. Filter out 'Other' gender
    df = df[df['Gender'] != 'Other']
    
    # 3. Remove outliers from numerical columns
    num_features = df.select_dtypes('number').columns.tolist()
    df = remove_outliers(df, num_features)
    
    # 4. Label Encoding for binary/ordinal categorical columns
    le_cols = ['Gender', 'Cancer_Stage']
    le_dicts = {}
    for col in le_cols:
        if col in df.columns:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col])
            le_dicts[col] = le
    
    # 5. One-Hot Encoding for nominal categorical columns
    ohe_cols = ['Cancer_Type', 'Country_Region']
    ohe_cols_exist = [col for col in ohe_cols if col in df.columns]
    if ohe_cols_exist:
        df = pd.get_dummies(df, columns=ohe_cols_exist, drop_first=True).astype(np.int32)
    
    # 6. Standard Scaling for numerical columns
    scaler_cols = ['Age', 'Treatment_Cost_USD', 'Survival_Years']
    scaler_dicts = {}
    for col in scaler_cols:
        if col in df.columns:
            scaler = StandardScaler()
            df[col] = scaler.fit_transform(df[[col]])
            scaler_dicts[col] = scaler
    
    return df, le_dicts, scaler_dicts
