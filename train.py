import joblib
from xgboost import XGBClassifier
from preprocess import load_data

(X_train, X_test, y_train, y_test), scaler = load_data()

model = XGBClassifier(
    n_estimators=500,
    max_depth=7,
    learning_rate=0.06,
    subsample=0.9,
    colsample_bytree=0.9,
    objective="multi:softprob",
    eval_metric="mlogloss"
)

model.fit(X_train, y_train)

joblib.dump(model, "../model/intrusion_xgb.pkl")
joblib.dump(scaler, "../model/scaler.pkl")

print("✅ Model saved")
