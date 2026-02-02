import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
import joblib

def load_data():

    df = pd.read_csv("../data/nsl_kdd.csv")

    y = df["label"]
    X = df.drop("label", axis=1)

    encoders = {}

    for col in X.select_dtypes(include="object").columns:
        le = LabelEncoder()
        X[col] = le.fit_transform(X[col])
        encoders[col] = le

    y_enc = LabelEncoder()
    y = y_enc.fit_transform(y)

    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)

    joblib.dump(encoders, "../model/encoders.pkl")
    joblib.dump(y_enc, "../model/label_encoder.pkl")

    return train_test_split(
        Xs, y,
        test_size=0.2,
        stratify=y,
        random_state=42
    ), scaler
