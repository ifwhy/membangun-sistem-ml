import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import mlflow
import optuna
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

data_path = Path(__file__).parent.parent / "data" / "df_clean.csv"
df = pd.read_csv(data_path)
X = df.drop(columns=['Target_Severity_Score'])
y = df['Target_Severity_Score']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

def objective(trial):
    fit_intercept = trial.suggest_categorical('fit_intercept', [True, False])
    positive = trial.suggest_categorical('positive', [True, False])
    copy = trial.suggest_categorical('copy_X', [True, False])
    
    model = LinearRegression(
        fit_intercept=fit_intercept,
        positive=positive,
        copy_X=copy
    )
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    
    return mean_squared_error(y_test, y_pred)

def train_model():
    mlflow.set_tracking_uri(f"http://127.0.0.1:5000")
    mlflow.set_experiment("Cancer_Severity_Score_Prediction")
    mlflow.autolog()
    
    print("Starting Model Training Pipeline (With Hyperparameter Tuning)")
    
    with mlflow.start_run(run_name='Linear_Regression_Model_Tuned'):
        # Hyperparameter tuning using Optuna
        study = optuna.create_study(direction='minimize')
        study.optimize(objective, n_trials=5, show_progress_bar=True)
        
        model = LinearRegression(
            **study.best_params
        )
        model.fit(X_train, y_train)
        
        y_pred = model.predict(X_test)
        mae = mean_absolute_error(y_test, y_pred)
        mse = mean_squared_error(y_test, y_pred)
        rmse = np.sqrt(mse)
        r2 = r2_score(y_test, y_pred)

        mlflow.log_metric("mae", mae)
        mlflow.log_metric("mse", mse)
        mlflow.log_metric("rmse", rmse)
        mlflow.log_metric("r2_score", r2)
        mlflow.sklearn.log_model(
            sk_model=model,
            artifact_path="Linear_Regression_Model",
            input_example=X_train.head()
        )

        print(f"Model trained with R2 Score: {r2} and MSE: {mse}")

if __name__=="__main__":
    train_model()
