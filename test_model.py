import joblib

knn = joblib.load("knn_model.pkl")
svm = joblib.load("svm_model.pkl")
scaler = joblib.load("scaler.pkl")

print("KNN OK")
print("SVM OK")
print("Scaler OK")