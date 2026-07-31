from flask import Flask, render_template, request
import pandas as pd
import joblib
import time

app = Flask(__name__)

# Load model

knn = joblib.load("knn_model.pkl")
svm = joblib.load("svm_model.pkl")
scaler = joblib.load("scaler.pkl")

# Mapping label

label_map = {
1: "Sudden Acceleration",
2: "Sudden Right Turn",
3: "Sudden Left Turn",
4: "Sudden Brake"
}

# Cover Page

# =========================
# COVER
# =========================

@app.route("/")
def cover():
    return render_template("index.html")

# =========================
# HOME
# =========================

@app.route("/home")
def home():
    return render_template("home.html")

# =========================
# DATASET
# =========================

@app.route("/dataset")
def dataset():
    return render_template("dataset.html")

# =========================
# MODEL
# =========================

@app.route("/model")
def model():
    return render_template("model.html")

# =========================
# PREDICT
# =========================

@app.route("/predict")
def predict_page():
    return render_template("predict.html")

# Prediksi

@app.route("/predict-result", methods=["POST"])
def predict():


    try:

        model_choice = request.form["model"]
        file = request.files["file"]

        if file.filename == "":
            return render_template(
                "predict.html",
                error="Silakan pilih file CSV terlebih dahulu."
            )

        nama_file = file.filename

        df = pd.read_csv(file)

        if df.shape[1] != 60:
            return render_template(
                "predict.html",
                error=f"Format CSV tidak sesuai. Ditemukan {df.shape[1]} fitur, sedangkan sistem membutuhkan 60 fitur."
            )

        jumlah_data = len(df)
        jumlah_fitur = df.shape[1]

        data_scaled = scaler.transform(df)

        start_time = time.time()

        if model_choice == "knn":
            prediction = knn.predict(data_scaled)
            model_name = "K-Nearest Neighbor (KNN)"
        else:
            prediction = svm.predict(data_scaled)
            model_name = "Support Vector Machine (SVM)"

        end_time = time.time()

        waktu_prediksi = round(end_time - start_time, 4)

        result = label_map.get(
            int(prediction[0]),
            str(prediction[0])
        )

        return render_template(
            "predict.html",
            prediction=result,
            model_name=model_name,
            jumlah_data=jumlah_data,
            jumlah_fitur=jumlah_fitur,
            nama_file=nama_file,
            waktu_prediksi=waktu_prediksi,
            validasi="Format CSV sesuai (60 fitur)"
        )

    except Exception as e:

        return render_template(
            "predict.html",
            error=f"Terjadi kesalahan: {str(e)}"
        )

if __name__ == "__main__":
    app.run(debug=True)
