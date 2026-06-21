from flask import Flask, render_template, request
import pandas as pd
import joblib
import time

app = Flask(__name__)

knn = joblib.load("knn_model.pkl")
svm = joblib.load("svm_model.pkl")
scaler = joblib.load("scaler.pkl")

label_map = {
    1: "Sudden Acceleration",
    2: "Sudden Right Turn",
    3: "Sudden Left Turn",
    4: "Sudden Brake"
}

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():

    try:

        model_choice = request.form["model"]
        file = request.files["file"]
        nama_file = file.filename

        if file.filename == "":
            return render_template(
                "index.html",
                error="Silakan pilih file CSV terlebih dahulu."
            )

        df = pd.read_csv(file)

        # Validasi jumlah fitur
        if df.shape[1] != 60:
            return render_template(
                "index.html",
                error=f"Format CSV tidak sesuai. Ditemukan {df.shape[1]} fitur, sedangkan sistem membutuhkan 60 fitur."
            )

        jumlah_data = len(df)
        jumlah_fitur = df.shape[1]

        data_scaled = scaler.transform(df)

        start_time = time.time()

        if model_choice == "knn":
            prediction = knn.predict(data_scaled)
        else:
            prediction = svm.predict(data_scaled)

        end_time = time.time()

        waktu_prediksi = round(end_time - start_time, 4)

        result = label_map.get(int(prediction[0]), prediction[0])

        model_name = (
            "K-Nearest Neighbor (KNN)"
            if model_choice == "knn"
            else "Support Vector Machine (SVM)"
        )

        return render_template(
            "index.html",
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
            "index.html",
            error=f"Terjadi kesalahan: {str(e)}"
        )

if __name__ == "__main__":
    app.run(debug=True)