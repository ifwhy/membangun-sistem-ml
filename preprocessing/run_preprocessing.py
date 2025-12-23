"""
Script untuk menjalankan preprocessing data secara otomatis.
Digunakan oleh GitHub Actions untuk memproses data mentah dan menghasilkan dataset bersih.
"""

import pandas as pd
import numpy as np
from pathlib import Path
import sys

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent))

from automate_Ivan_Wahyu_Nugroho import automatic_preprocessing


def main():
    # Define paths
    project_root = Path(__file__).parent.parent
    raw_data_path = project_root / "data" / "global_cancer_patients_2015_2024.csv"
    clean_data_path = project_root / "data" / "df_clean.csv"
    
    print("=" * 60)
    print("🚀 Starting Data Preprocessing Pipeline")
    print("=" * 60)
    
    # Load raw data
    print(f"\n📂 Loading raw data from: {raw_data_path}")
    if not raw_data_path.exists():
        raise FileNotFoundError(f"Raw data file not found: {raw_data_path}")
    
    df_raw = pd.read_csv(raw_data_path)
    print(f"   ✓ Loaded {len(df_raw)} rows and {len(df_raw.columns)} columns")
    print(f"   ✓ Columns: {list(df_raw.columns)}")
    
    # Run preprocessing
    print("\n⚙️  Running preprocessing...")
    df_clean, le_dicts, scaler_dicts = automatic_preprocessing(df_raw)
    
    print(f"   ✓ Preprocessing complete!")
    print(f"   ✓ Cleaned data: {len(df_clean)} rows and {len(df_clean.columns)} columns")
    print(f"   ✓ Label Encoders applied to: {list(le_dicts.keys())}")
    print(f"   ✓ Scalers applied to: {list(scaler_dicts.keys())}")
    
    # Save cleaned data
    print(f"\n💾 Saving cleaned data to: {clean_data_path}")
    df_clean.to_csv(clean_data_path, index=False)
    print(f"   ✓ Saved successfully!")
    
    # Summary
    print("\n" + "=" * 60)
    print("✅ Preprocessing Pipeline Completed Successfully!")
    print("=" * 60)
    print(f"\n📊 Summary:")
    print(f"   - Original rows: {len(df_raw)}")
    print(f"   - Cleaned rows: {len(df_clean)}")
    print(f"   - Rows removed: {len(df_raw) - len(df_clean)}")
    print(f"   - Final columns: {len(df_clean.columns)}")
    

if __name__ == "__main__":
    main()
