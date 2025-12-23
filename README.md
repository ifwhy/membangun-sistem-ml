# Eksperimen SML - Ivan Wahyu Nugroho

## 📋 Deskripsi Proyek

Proyek ini merupakan eksperimen Machine Learning untuk analisis data pasien kanker global (2015-2024). Proyek ini mencakup preprocessing data otomatis menggunakan GitHub Actions.

## 📁 Struktur Folder

```
Eksperimen_SML_Ivan-Wahyu-Nugroho/
├── .github/
│   └── workflows/
│       └── preprocessing.yml    # GitHub Actions workflow
├── data/
│   ├── global_cancer_patients_2015_2024.csv  # Data mentah
│   └── df_clean.csv             # Data hasil preprocessing
├── preprocessing/
│   ├── automate_Ivan-Wahyu-Nugroho.py        # Modul preprocessing
│   ├── automate_Ivan_Wahyu_Nugroho.py        # Modul preprocessing (Python import)
│   ├── run_preprocessing.py                   # Script runner
│   └── Eksperimen_Ivan-Wahyu-Nugroho.ipynb   # Notebook eksperimen
├── mlflow/                      # MLflow artifacts
├── main.py                      # Main entry point
├── pyproject.toml               # Project configuration
├── requirements.txt             # Dependencies
└── README.md                    # Dokumentasi
```

## 🔄 GitHub Actions Workflow

Workflow preprocessing akan berjalan secara otomatis ketika:

1. **Push ke branch `main`** - terutama jika ada perubahan di folder `data/` atau `preprocessing/`
2. **Pull Request ke branch `main`**
3. **Manual Trigger** - melalui tab Actions di GitHub

### Cara Manual Trigger:

1. Buka repository di GitHub
2. Klik tab **Actions**
3. Pilih workflow **Data Preprocessing Pipeline**
4. Klik tombol **Run workflow**
5. Pilih branch dan klik **Run workflow**

### Output Workflow:

- Dataset yang sudah diproses (`df_clean.csv`) akan di-commit otomatis ke repository
- Artifact dapat didownload dari halaman Actions selama 30 hari

## 🛠️ Preprocessing Steps

Script preprocessing (`automate_Ivan-Wahyu-Nugroho.py`) melakukan:

1. **Drop Columns** - Menghapus kolom `Patient_ID` dan `Year`
2. **Filter Gender** - Menghapus data dengan gender 'Other'
3. **Remove Outliers** - Menghapus outlier menggunakan metode IQR
4. **Label Encoding** - Untuk kolom `Gender` dan `Cancer_Stage`
5. **One-Hot Encoding** - Untuk kolom `Cancer_Type` dan `Country_Region`
6. **Standard Scaling** - Untuk kolom `Age`, `Treatment_Cost_USD`, dan `Survival_Years`

## 🚀 Cara Penggunaan Lokal

### Prerequisites

- Python 3.12+
- pip

### Instalasi

```bash
# Clone repository
git clone https://github.com/ifwhy/Eksperimen_SML_Ivan-Wahyu-Nugroho.git
cd Eksperimen_SML_Ivan-Wahyu-Nugroho

# Install dependencies
pip install -r requirements.txt
```

### Menjalankan Preprocessing

```bash
python preprocessing/run_preprocessing.py
```

## 📊 Dataset

- **Raw Data**: `global_cancer_patients_2015_2024.csv` - Data pasien kanker global
- **Clean Data**: `df_clean.csv` - Data yang sudah diproses dan siap untuk modeling

## 👤 Author

**Ivan Wahyu Nugroho**

---

*Proyek ini dibuat sebagai bagian dari eksperimen Sistem Machine Learning*
