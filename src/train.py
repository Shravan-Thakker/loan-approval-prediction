from pathlib import Path
import joblib
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import RandomOverSampler
from imblearn.pipeline import Pipeline as ImbPipeline

from preprocessing import add_features, create_preprocessor


BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "train_u6lujuX_CVtuZ9i.csv"
MODEL_PATH = BASE_DIR / "models" / "loan_approval_model.pkl"


df = add_features(pd.read_csv(DATA_PATH))

X = df.drop(columns="Loan_Status")
y = df["Loan_Status"].map({"N": 0, "Y": 1})

X_train, _, y_train, _ = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

model = ImbPipeline([
    ("preprocessor", create_preprocessor()),
    ("oversampler", RandomOverSampler(random_state=42)),
    ("classifier", RandomForestClassifier(
        n_estimators=300,
        random_state=42
    ))
])

model.fit(X_train, y_train)

MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
joblib.dump(model, MODEL_PATH)

print(f"Model saved to: {MODEL_PATH}")