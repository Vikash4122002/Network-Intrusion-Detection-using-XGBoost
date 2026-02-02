import joblib
from sklearn.metrics import classification_report, confusion_matrix
from preprocess import load_data

(X_train, X_test, y_train, y_test), _ = load_data()

model = joblib.load("../model/intrusion_xgb.pkl")

pred = model.predict(X_test)

print(classification_report(y_test, pred))
print(confusion_matrix(y_test, pred))
