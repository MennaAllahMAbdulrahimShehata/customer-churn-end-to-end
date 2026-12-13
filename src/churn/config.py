"""All paths and column names in one place."""
import os
from pathlib import Path

ROOT = Path(os.environ.get("CHURN_HOME", Path.cwd()))
ARTIFACTS = ROOT / "artifacts"
LOGS = ROOT / "logs"
DATA_URL = ("https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/"
            "master/data/Telco-Customer-Churn.csv")
TARGET = "Churn"
NUMERIC = ["tenure", "MonthlyCharges", "TotalCharges"]
CATEGORICAL = ["Contract", "InternetService", "PaymentMethod", "TechSupport",
               "OnlineSecurity", "PaperlessBilling"]
FEATURES = NUMERIC + CATEGORICAL
SEED = 42
